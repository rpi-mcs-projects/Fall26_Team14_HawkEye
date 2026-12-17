"""Combine the main and balanced L1 runs to plot validation curves and summarize test scores"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_experiment import ROOT, write_csv

LABELS = {
    "radar": "Radar projection",
    "mean_image": "Mean training image",
    "l1": "L1 only",
    "cgan": "L1 + adversarial",
    "balanced_l1": "Balanced L1",
    "balanced_cgan": "Balanced L1 + adversarial",
}
COLORS = ["#667785", "#aebbc2", "#2b666b", "#148077", "#b96f22", "#834817"]


def aggregate(rows, seeds):
    metrics = ["iou", "fnr", "fpr"]
    output = []
    for name in LABELS:
        subset = [r for r in rows if r["method"] == name]
        trials = seeds if name not in ("radar", "mean_image") else [0]
        by_seed = {key: [] for key in metrics}
        # take the median across captures first, then average those medians across seeds
        for seed in trials:
            run = [r for r in subset if int(r["seed"]) == seed]
            assert len({r["id"] for r in run}) == len(run) and run
            for key in metrics:
                by_seed[key].append(
                    float(np.median([float(r[key]) for r in run])) * 100
                )
        row = {"method": name, "files": len(run), "runs": len(trials)}
        for key, values in by_seed.items():
            row[key] = float(np.mean(values))
            row[key + "_min"] = min(values)
            row[key + "_max"] = max(values)
        output.append(row)
    return output


def main(args):
    a, b = args.main, args.control
    cfg = json.loads((a/"config.json").read_text())
    ctrl = json.loads((b/"config.json").read_text())
    assert {k: v for k, v in cfg.items() if k != "seconds"} == {
        k: v for k, v in ctrl.items() if k != "seconds"
    }
    assert (a/"split.csv").read_bytes() == (b/"split.csv").read_bytes()
    rows = list(csv.DictReader((a/"test_metrics.csv").open()))
    rows.extend(
        r
        for r in csv.DictReader((b/"test_metrics.csv").open())
        if r["method"].startswith("balanced_l1")
    )
    seeds = cfg["seeds"]
    summary = aggregate(rows, seeds)
    write_csv(a/"method_summary.csv", summary)
    by_date = []
    for date in sorted({r["date"] for r in rows}):
        by_date.extend(
            {"date": date, **r}
            for r in aggregate([r for r in rows if r["date"] == date], seeds)
        )
    write_csv(a/"by_date.csv", by_date)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained", sharey=True)
    for ax, metric, title in zip(
        axs,
        ["iou", "fnr", "fpr"],
        ["Mask overlap (%)", "Missed foreground (%)", "False positives (%)"],
    ):
        vals = np.array([r[metric] for r in summary])
        err = [
            [r[metric] - r[metric + "_min"] for r in summary],
            [r[metric + "_max"] - r[metric] for r in summary],
        ]
        ax.barh(range(6), vals, xerr=err, color=COLORS, capsize=2)
        ax.set(title=title, xlim=(0, 100))
        ax.set_yticks(range(6), LABELS.values())
        ax.grid(axis="x", alpha=0.15)
    
    axs[0].invert_yaxis()
    fig.savefig(a/"test_rates.png", dpi=160)
    plt.close(fig)
    with np.load(a/"test_outputs.npz") as ex:
        # pick the first file on each date so the score does not influence which examples appear
        picks = [
            min(int(r["id"]) for r in rows if r["date"] == date)
            for date in sorted({r["date"] for r in rows})
        ]
        fig, axs = plt.subplots(2, 4, figsize=(12, 3.75), layout="constrained")
        for i, row in zip(picks, axs):
            k = list(ex["id"]).index(i)
            for ax, name, title in zip(
                row,
                ["radar", "target", "l1", "balanced_cgan"],
                ["Radar power", "Stereo reference", "L1 only", "Balanced cGAN"],
            ):
                arr = ex[name][k, 0]
                ax.imshow(
                    arr if name != "radar" else 60 * (arr - 1),
                    cmap="magma" if name == "radar" else "gray",
                    vmin=-40 if name == "radar" else 0,
                    vmax=0 if name == "radar" else 1,
                )
                ax.set_title(title if i == picks[0] else "", fontsize=14)
                ax.set_xticks([])
                ax.set_yticks([])
                if name == "radar":
                    ax.set_ylabel(f"File {i}", fontsize=12)
        fig.savefig(a/"test_examples.png", dpi=170)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for name, color in zip(list(LABELS)[2:], COLORS[2:]):
        folder = b if name == "balanced_l1" else a
        curves = np.array(
            [
                [
                    float(r["val_iou"]) * 100
                    for r in csv.DictReader(
                        (folder/f"{name}_{seed}_history.csv").open()
                    )
                ]
                for seed in seeds
            ]
        )
        epochs = np.arange(1, curves.shape[1] + 1)
        ax.plot(epochs, curves.mean(0), label=LABELS[name], color=color)
        ax.fill_between(epochs, curves.min(0), curves.max(0), alpha=0.10, color=color)
    ax.set(xlabel="Training epoch", ylabel="Validation mask overlap (%)", ylim=(0, 100))
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.15)
    fig.savefig(a/"validation_curves.png", dpi=170)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, default=ROOT/"results/final")
    p.add_argument("--control", type=Path, default=ROOT/"results/final_balanced_l1")
    main(p.parse_args())
