"""Compare three training losses on the small cGAN from the initial experiment.

Each comparison starts with the same generator weights and uses the same batches.
The single-image run checks whether the generator can fit one training example.
"""

from pathlib import Path
import argparse, csv, json, time, hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train_cgan_pretest import Generator, Discriminator, load_pair, IDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results" / "2026-11-30_loss_comparison"
THRESHOLD = 16 / 255


def balanced_l1(pred, target):
    mask = (target > THRESHOLD).to(pred.dtype)
    error = (pred - target).abs()
    axes = tuple(range(1, pred.ndim))
    fg = mask.sum(axes)
    bg = (1 - mask).sum(axes)
    a = (error * mask).sum(axes) / fg.clamp_min(1)
    b = (error * (1 - mask)).sum(axes) / bg.clamp_min(1)
    # give the car and background equal weight when both appear in the image
    return (
        (a * (fg > 0) + b * (bg > 0)) / ((fg > 0).float() + (bg > 0).float())
    ).mean()


def metrics(pred, target):
    p = pred.detach().cpu().numpy()[:, 0]
    y = target.detach().cpu().numpy()[:, 0]
    per = []
    for a, b in zip(p, y):
        truth = b > THRESHOLD
        guess = a > THRESHOLD
        err = np.abs(a - b)
        tp = int(np.sum(guess & truth))
        fn = int(np.sum(~guess & truth))
        fp = int(np.sum(guess & ~truth))
        tn = int(np.sum(~guess & ~truth))
        per.append(
            dict(
                mae=float(err.mean()),
                foreground_mae=float(err[truth].mean()),
                background_mae=float(err[~truth].mean()),
                iou=tp / max(1, tp + fn + fp),
                fnr=fn / max(1, tp + fn),
                fpr=fp / max(1, fp + tn),
            )
        )
    result = {
        k: float(np.mean([v[k] for v in per]))
        for k in ("mae", "foreground_mae", "background_mae")
    }
    result.update(
        {k: float(np.median([v[k] for v in per])) for k in ("iou", "fnr", "fpr")}
    )
    return result, per


def checks():
    y = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
    p = torch.zeros_like(y, requires_grad=True)
    loss = balanced_l1(p, y)
    assert torch.allclose(loss, torch.tensor(0.5))
    loss.backward()
    assert torch.isfinite(p.grad).all() and p.grad[0, 0, 0, 0] < 0
    assert torch.allclose(
        balanced_l1(torch.ones_like(y), torch.zeros_like(y)), torch.tensor(1.0)
    )
    m, _ = metrics(y, y)
    assert m["iou"] == 1 and m["fnr"] == 0 and m["fpr"] == 0
    m, _ = metrics(torch.zeros_like(y), y)
    assert m["iou"] == 0 and m["fnr"] == 1 and m["fpr"] == 0


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    checks()
    triples = [load_pair(i) for i in IDS]
    X, Y, S = [torch.stack([v[j] for v in triples]) for j in range(3)]
    assert X.shape == (12, 1, 96, 32, 64) and Y.shape == (12, 1, 128, 256)
    config = dict(
        seed=4560,
        train_ids=IDS[:8],
        monitor_ids=IDS[8:],
        threshold=THRESHOLD,
        learning_rate=1e-4,
        batch_size=2,
        adam_betas=[0.5, 0.999],
        lambda_reconstruction=1000,
        target="normalized JPEG intensity",
        device="cpu",
        planned_comparison_steps=2000
    )
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    logs = {}
    predictions = {}
    run_info = {}
    cases = [
        ("single_image", True, False, 1000, 60),
        ("original_cgan", False, True, 2000, 110),
        ("balanced_cgan", True, True, 2000, 110),
        ("balanced_l1", True, False, 2000, 110),
    ]
    for name, balance, adversarial, steps, cap in cases:
        torch.manual_seed(4560)
        g = Generator()
        d = Discriminator()
        initial_hash = hashlib.sha256(
            b"".join(p.detach().numpy().tobytes() for p in g.parameters())
        ).hexdigest()
        og = torch.optim.Adam(g.parameters(), lr=1e-4, betas=(0.5, 0.999))
        od = torch.optim.Adam(d.parameters(), lr=1e-4, betas=(0.5, 0.999))
        bce = nn.BCEWithLogitsLoss()
        batches = torch.stack(
            [
                torch.randperm(8, generator=torch.Generator().manual_seed(4560 + k))[:2]
                for k in range(steps)
            ]
        )
        batch_hash = hashlib.sha256(batches.numpy().tobytes()).hexdigest()
        history = []
        saved = {}
        start = time.perf_counter()

        def snapshot(step, reconstruction=None, dl=None, adv=None):
            g.eval()
            with torch.no_grad():
                pred = g(X, S)
            a, _ = metrics(pred[:8], Y[:8])
            b, _ = metrics(pred[8:], Y[8:])
            single, _ = metrics(pred[:1], Y[:1])
            row = dict(
                step=step,
                reconstruction_loss=reconstruction,
                d_loss=dl,
                g_adversarial=adv,
                **{"train_" + k: v for k, v in a.items()},
                **{"monitor_" + k: v for k, v in b.items()},
                single_foreground_mae=single["foreground_mae"],
                single_iou=single["iou"],
            )
            history.append(row)
            saved[step] = pred.detach().numpy()
            g.train()
            print(name, json.dumps(row), flush=True)

        snapshot(0)
        for step in range(1, steps + 1):
            idx = torch.tensor([0]) if name == "single_image" else batches[step - 1]
            x, y, s = X[idx], Y[idx], S[idx]
            fake = g(x, s)
            rec = balanced_l1(fake, y) if balance else F.l1_loss(fake, y)
            adv = torch.tensor(0.0)
            dl = None
            if adversarial:
                for p in d.parameters():
                    p.requires_grad_(True)
                real = d(x, y)
                generated = d(x, fake.detach())
                dl = 0.5 * (
                    bce(real, torch.ones_like(real))
                    + bce(generated, torch.zeros_like(generated))
                )
                od.zero_grad()
                dl.backward()
                od.step()
                for p in d.parameters():
                    p.requires_grad_(False)
                logits = d(x, fake)
                adv = bce(logits, torch.ones_like(logits))
            loss = 1000 * rec + adv
            og.zero_grad()
            loss.backward()
            assert torch.isfinite(loss) and all(
                p.grad is None or torch.isfinite(p.grad).all() for p in g.parameters()
            )
            og.step()
            if step % 100 == 0 or step == steps:
                snapshot(
                    step,
                    float(rec.detach()),
                    float(dl.detach()) if dl is not None else None,
                    float(adv.detach()),
                )
                if time.perf_counter() - start > cap:
                    break
        elapsed = time.perf_counter() - start
        run_info[name] = dict(
            completed_steps=step,
            runtime_seconds=elapsed,
            initial_generator_sha256=initial_hash,
            batch_order_sha256=batch_hash,
        )
        logs[name] = history
        predictions[name] = saved
        with (OUT/(name + "_history.csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=history[0])
            w.writeheader()
            w.writerows(history)
        torch.save(
            dict(
                generator=g.state_dict(),
                discriminator=d.state_dict(),
                config=config,
                run=run_info[name],
            ),
            OUT/(name + "_checkpoint.pt"),
        )
        np.savez_compressed(
            OUT/(name + "_predictions.npz"),
            **{f"step_{k}": v for k, v in saved.items()},
        )
    names = ["original_cgan", "balanced_cgan", "balanced_l1"]
    common = max(set.intersection(*(set(predictions[n]) for n in names)))
    assert len({run_info[n]["initial_generator_sha256"] for n in names}) == 1
    assert len({run_info[n]["batch_order_sha256"] for n in names}) == 1
    rows = []
    per_scene = []
    for name in names + ["all_background"]:
        pred = (
            torch.from_numpy(predictions[name][common])
            if name in names
            else torch.zeros_like(Y)
        )
        m, per = metrics(pred[8:], Y[8:])
        rows.append(dict(model=name, step=common, **m))
        per_scene.extend(
            dict(model=name, scene_id=i, **v) for i, v in zip(IDS[8:], per)
        )
    for filename, data in [
        ("comparison.csv", rows),
        ("per_scene_metrics.csv", per_scene),
    ]:
        with (OUT/filename).open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    single_step = max(predictions["single_image"])
    single, _ = metrics(
        torch.from_numpy(predictions["single_image"][single_step][:1]), Y[:1]
    )
    summary = dict(
        config=config,
        runs=run_info,
        common_comparison_step=common,
        single_image=single,
        single_image_steps=single_step,
        comparison=rows,
        checks="PASS: balanced loss arithmetic, finite gradients, metric edge cases, identical initialization and batch order",
    )
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    colors = ["#555555", "#0072b2", "#d55e00"]
    labels = ["Original cGAN loss", "Balanced cGAN loss", "Balanced L1 only"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3), layout="constrained")
    for n, c, label in zip(names, colors, labels):
        h = [r for r in logs[n] if r["step"] <= common]
        x = [r["step"] for r in h]
        for ax, key, factor in zip(
            axes,
            ["monitor_foreground_mae", "monitor_iou", "monitor_fpr"],
            [1, 100, 100],
        ):
            ax.plot(x, [r[key] * factor for r in h], label=label, color=c)
    for ax, title in zip(
        axes,
        [
            "Foreground intensity MAE",
            "Median mask IoU (%)",
            "Median false-positive rate (%)",
        ],
    ):
        ax.set(xlabel="Optimizer step", title=title)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.savefig(OUT/"comparison_curves.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(10, 3.3), layout="constrained")
    for k, i in enumerate([9, 10]):
        arrays = [Y[IDS.index(i), 0].numpy()] + [
            predictions[n][common][IDS.index(i), 0] for n in names
        ]
        for ax, array, label in zip(axes[k], arrays, ["Stereo target"] + labels):
            ax.imshow(array, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"ID {i}: {label}", fontsize=9)
            ax.axis("off")
    fig.savefig(OUT/"comparison_examples.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.1), layout="constrained")
    for ax, array, label in zip(
        axes,
        [Y[0, 0].numpy(), predictions["single_image"][single_step][0, 0]],
        ["Training target ID 1", f"Balanced L1 after {single_step} steps"],
    ):
        ax.imshow(array, cmap="gray", vmin=0, vmax=1)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.savefig(OUT/"single_image.png", dpi=180)
    plt.close(fig)
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT,
        help="New output directory. Existing directories are never overwritten.",
    )
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    main()
