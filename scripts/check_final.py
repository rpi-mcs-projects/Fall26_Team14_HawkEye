"""Check for overlap between splits and recompute the test scores from each checkpoint"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from final_experiment import ROOT, DATA
from predict_radar import reconstruct


def main():
    torch.set_num_threads(4)
    out = ROOT/"results/final"
    groups = list(csv.DictReader((out/"split.csv").open()))
    dates = [
        {r["date"] for r in groups if r["split"] == s}
        for s in ("train", "validation", "test")
    ]
    assert not (dates[0] & dates[1] or dates[1] & dates[2] or dates[0] & dates[2])
    fingerprints = {}
    for row in groups:
        if row["split"] == "excluded":
            continue
        with Image.open(
            DATA/"stereo camera"/f"stereo_depthMap_{row['id']}.jpg"
        ) as im:
            h = hashlib.sha256(im.tobytes()).hexdigest()
        assert fingerprints.setdefault(h, row["split"]) == row["split"]
    for directory, methods in [
        (out, ["l1", "cgan", "balanced_cgan"]),
        (ROOT/"results/final_balanced_l1", ["balanced_l1"]),
    ]:
        cfg = json.loads((directory/"config.json").read_text())
        metrics = list(csv.DictReader((directory/"test_metrics.csv").open()))
        with np.load(directory/"test_outputs.npz") as saved:
            for method in methods:
                for seed in cfg["seeds"]:
                    checkpoint = directory/f"{method}_{seed}.pt"
                    rows = [
                        r
                        for r in metrics
                        if r["method"] == method and int(r["seed"]) == seed
                    ]
                    assert set(map(int, saved["id"])) == {int(r["id"]) for r in rows}
                    # start from the original radar files so this check also tests preprocessing
                    for row in rows:
                        i = int(row["id"])
                        y, cut = reconstruct(
                            DATA/"radar"/f"radar_heatmap_{i}.mat", checkpoint
                        )
                        assert (
                            y.shape == (128, 256)
                            and np.isfinite(y).all()
                            and y.min() >= 0
                            and y.max() <= 1
                        )
                        if seed == cfg["seeds"][0]:
                            np.testing.assert_allclose(
                                y,
                                saved[method][list(saved["id"]).index(i), 0],
                                atol=5e-5,
                            )
                        with Image.open(
                            DATA/"stereo camera"/f"stereo_depthMap_{i}.jpg"
                        ) as im:
                            target = np.asarray(im, dtype=np.float32)[5:] / 255
                        mask = y[5:] > cut
                        truth = target > 16 / 255
                        values = {
                            "iou": np.sum(mask & truth) / np.sum(mask | truth),
                            "fnr": np.sum(~mask & truth) / truth.sum(),
                            "fpr": np.sum(mask & ~truth) / (~truth).sum(),
                            "mae": np.abs(y[5:] - target).mean(),
                        }
                        # cpu rounding can flip a few pixels near the mask threshold
                        for k, v in values.items():
                            np.testing.assert_allclose(
                                v,
                                float(row[k]),
                                atol=2e-4,
                                err_msg=f"{method}/{seed}/{i}/{k}",
                            )
        print(
            "Verified independent checkpoint predictions and metrics for",
            methods,
            flush=True,
        )
    print(
        "PASS: disjoint dates, no identical target crossing partitions, 12 checkpoints and 636 held-out predictions."
    )


if __name__ == "__main__":
    main()
