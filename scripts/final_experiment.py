"""Split HawkEye captures by date, train the selected models and score them on two test dates"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from train_cgan_pretest import DATA, ROOT, load_pair
from final_model import Generator, Discriminator

TARGET_CUT = 16 / 255
VALIDATION_DAYS = {"2019:01:11"}
TEST_DAYS = {"2019:02:03", "2019:11:09"}


def date_split():
    rows = []
    for target in sorted((DATA/"stereo camera").glob("*.jpg")):
        i = int(target.stem.rsplit("_", 1)[1])
        if not (DATA/"radar"/f"radar_heatmap_{i}.mat").exists():
            continue
        camera = DATA/"camera"/f"rgbCamera_{i}.jpg"
        date = None
        if camera.exists():
            with Image.open(camera) as rgb:
                date = rgb.getexif().get_ifd(34665).get(36867, "")[:10]
        split = "train" if date else "excluded"
        if date in TEST_DAYS:
            split = "test"
        elif date in VALIDATION_DAYS:
            split = "validation"
        rows.append({"id": i, "date": date, "split": split})
    return sorted(rows, key=lambda r: r["id"])


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def angular_grid(values, height, width):
    # the stereo grid starts at 75 degrees, one degree above the first radar row
    row = (torch.arange(height) / (height - 1) * 31 - 1) / 31 * 2 - 1
    col = torch.linspace(-1, 1, width)
    yy, xx = torch.meshgrid(row, col, indexing="ij")
    grid = torch.stack([xx, yy], -1).expand(len(values), -1, -1, -1)
    return F.grid_sample(values, grid, align_corners=True, padding_mode="border")


def scores(pred, target, threshold):
    # the top five stereo rows fall outside the radar's elevation range
    pred, target = pred[:, :, 5:], target[:, :, 5:]
    truth, mask = target > TARGET_CUT, pred > threshold
    axes = (1, 2, 3)
    tp = (truth & mask).sum(axes)
    fp = (~truth & mask).sum(axes)
    fn = (truth & ~mask).sum(axes)
    return {
        "iou": tp / (tp + fp + fn).clamp_min(1),
        "fnr": fn / truth.sum(axes).clamp_min(1),
        "fpr": fp / (~truth).sum(axes).clamp_min(1),
        "mae": (pred - target).abs().mean(axes),
    }


def median_iou(pred, target, cutoff):
    return float(scores(pred, target, cutoff)["iou"].quantile(0.5))


def best_cut(pred, target, choices):
    return max(choices, key=lambda t: median_iou(pred, target, t))


def balanced_loss(pred, target):
    fg = target > TARGET_CUT
    error = (pred - target).abs()
    axes = (1, 2, 3)
    return 0.5 * sum(
        ((error * m).sum(axes) / m.sum(axes).clamp_min(1)).mean() for m in [fg, ~fg]
    )


@torch.no_grad()
def predict(net, radar, skips, idx):
    net.eval()
    return torch.cat([net(radar[b], skips[b]) for b in idx.split(4)])


def train(args, out, name, seed, radar, target, skips, train_idx, val_idx):
    torch.manual_seed(seed)
    generator, discriminator = Generator(), Discriminator()
    go = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    do = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    # keep the batch order identical across methods even when dropout draws random numbers
    order = torch.Generator().manual_seed(seed + 1)
    best_score = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        generator.train()
        losses = []
        for b in train_idx[torch.randperm(len(train_idx), generator=order)].split(4):
            fake = generator(radar[b], skips[b])
            y = target[b]
            rec = (
                balanced_loss(fake[:, :, 5:], y[:, :, 5:])
                if name.startswith("balanced_")
                else F.l1_loss(fake[:, :, 5:], y[:, :, 5:])
            )
            loss = 1000 * rec
            if name.endswith("cgan"):
                discriminator.requires_grad_(True)
                real_logits = discriminator(radar[b], y)
                fake_logits = discriminator(radar[b], fake.detach())
                dl = 0.5 * (
                    F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
                )
                do.zero_grad()
                dl.backward()
                do.step()
                discriminator.requires_grad_(False)
                loss = loss + F.softplus(-discriminator(radar[b], fake)).mean()
            go.zero_grad()
            loss.backward()
            go.step()
            assert torch.isfinite(loss)
            losses.append(loss.item())
        pred = predict(generator, radar, skips, val_idx)
        cut = best_cut(pred, target[val_idx], [0.0627451, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        value = median_iou(pred, target[val_idx], cut)
        history.append(
            dict(epoch=epoch, loss=np.mean(losses), val_iou=value, cutoff=cut)
        )
        if value > best_score:
            best_score = value
            torch.save(
                dict(
                    generator=generator.state_dict(),
                    cutoff=cut,
                    epoch=epoch,
                    seed=seed,
                    model=name,
                ),
                out/f"{name}_{seed}.pt",
            )
    write_csv(out/f"{name}_{seed}_history.csv", history)
    print(name, seed, "best validation overlap", best_score, flush=True)


def main(args):
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    rows = date_split()
    write_csv(out/"split.csv", rows)
    rows = [r for r in rows if r["split"] != "excluded"]
    parts = [load_pair(r["id"]) for r in rows]
    radar, target, skips = [torch.stack(list(v)) for v in zip(*parts)]
    del parts
    train_idx, val_idx, test_idx = [
        torch.tensor([k for k, r in enumerate(rows) if r["split"] == s])
        for s in ["train", "validation", "test"]
    ]
    # use only training pairs to decide whether the radar view needs another flip
    choices = [(False, False), (True, False), (False, True), (True, True)]
    orientation_results = []
    for left, up in choices:
        volume = radar.amax(2)
        if left:
            volume = volume.flip([-1])
        if up:
            volume = volume.flip([-2])
        scores_train = angular_grid(volume[train_idx], 128, 256)
        cutoff = best_cut(scores_train, target[train_idx], np.arange(0.35, 0.96, 0.05))
        orientation_results.append(median_iou(scores_train, target[train_idx], cutoff))
    left, up = choices[np.argmax(orientation_results)]
    for flip, dim in [(left, -1), (up, -2)]:
        if flip:
            radar, skips = radar.flip([dim]), skips.flip([dim])
    projected = angular_grid(radar.amax(2), 128, 256)
    skips = angular_grid(skips, 32, 64)
    config = dict(
        epochs=args.epochs,
        seeds=args.seeds,
        lr=args.lr,
        batch_size=4,
        split_counts=[len(x) for x in (train_idx, val_idx, test_idx)],
        extra_horizontal_flip=left,
        extra_vertical_flip=up,
        train_orientation_iou=orientation_results,
    )
    print(config, flush=True)
    methods = args.models
    for seed in args.seeds:
        for method in methods:
            train(args, out, method, seed, radar, target, skips, train_idx, val_idx)
    results = []
    examples = {
        "id": [rows[i]["id"] for i in test_idx],
        "target": target[test_idx].numpy(),
        "radar": projected[test_idx].numpy(),
    }

    def record(name, seed, pred, cut):
        values = scores(pred, target[test_idx], cut)
        for k, idx in enumerate(test_idx):
            results.append(
                dict(
                    method=name,
                    seed=seed,
                    id=rows[idx]["id"],
                    date=rows[idx]["date"],
                    cutoff=cut,
                    **{key: float(v[k]) for key, v in values.items()},
                )
            )

    cut = best_cut(projected[val_idx], target[val_idx], np.arange(0.35, 0.96, 0.025))
    record("radar", 0, projected[test_idx], cut)
    prior = target[train_idx].mean(0, keepdim=True)
    priorcut = best_cut(
        prior.expand_as(target[val_idx]),
        target[val_idx],
        [0.0627451, 0.1, 0.2, 0.3, 0.4, 0.5],
    )

    record("mean_image", 0, prior.expand_as(target[test_idx]), priorcut)
    for seed in args.seeds:
        for method in methods:
            state = torch.load(out/f"{method}_{seed}.pt", weights_only=True)
            net = Generator()
            net.load_state_dict(state["generator"])
            pred = predict(net, radar, skips, test_idx)
            record(method, seed, pred, state["cutoff"])
            # shift by one file to measure how much overlap remains with the wrong target
            record(method + "_mismatched", seed, pred.roll(1, 0), state["cutoff"])
            if seed == args.seeds[0]:
                examples[method] = pred.numpy()
                examples[method + "_cutoff"] = state["cutoff"]

    write_csv(out/"test_metrics.csv", results)
    np.savez_compressed(out/"test_outputs.npz", **examples)
    config["seconds"] = time.monotonic() - start
    (out/"config.json").write_text(json.dumps(config, indent=2))
    print("Completed in", config["seconds"], "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/final")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[4560, 4561, 4562])
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["l1", "cgan", "balanced_cgan", "balanced_l1"],
        default=["l1", "cgan", "balanced_cgan"],
    )
    parser.add_argument("--lr", type=float, default=0.0005)
    main(parser.parse_args())
