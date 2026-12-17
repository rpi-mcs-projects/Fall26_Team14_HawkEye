"""Train the initial small cGAN on eight files and monitor four other files.

These files are used to check the training loop. Different file IDs can still
show the same vehicle, so keep these scores separate from the final test.
"""

from pathlib import Path
import argparse, csv, json, time
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import RegularGridInterpolator
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_utils import radar_power

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"HawkEye-Data-Code/Dataset"
OUT = ROOT/"results"
IDS = list(range(1, 9)) + [9, 10, 13, 14]


def load_radar(path):
    raw = loadmat(path)["sph_pwr"]
    if raw.shape != (96, 64, 32) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite 96 x 64 x 32 sph_pwr array")
    power = radar_power(raw)
    power = power / max(power.max(), np.finfo(float).tiny)
    logpower = (np.clip(10 * np.log10(np.maximum(power, 1e-6)), -60, 0) + 60) / 60
    # put elevation on the image rows and reverse azimuth to match the stereo view
    x = logpower.transpose(0, 2, 1)[:, :, ::-1].copy().astype("float32")
    top = (
        np.argsort(power, axis=0)[-8:][::-1].transpose(0, 2, 1)[:, :, ::-1].copy() / 95
    )
    return torch.from_numpy(x[None]), torch.from_numpy(top.astype("float32"))


def load_pair(i):
    x, skip = load_radar(DATA/"radar"/f"radar_heatmap_{i}.mat")
    with Image.open(DATA/"stereo camera"/f"stereo_depthMap_{i}.jpg") as image:
        y = np.asarray(image, dtype=np.float32) / 255
    return x, torch.from_numpy(y[None]), skip


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 4, 3, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(4, 8, 3, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(8, 16, 3, 2, 1),
            nn.LeakyReLU(0.2),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.ReLU(),
        )
        self.out = nn.Sequential(
            nn.Conv2d(16, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x, skip):
        # average over range before combining the features with the eight range maps
        z = self.encoder(x).mean(dim=2)
        z = F.interpolate(z, size=(32, 64), mode="bilinear", align_corners=False)
        z = self.fuse(torch.cat((z, skip), dim=1))
        return self.out(
            F.interpolate(z, size=(128, 256), mode="bilinear", align_corners=False)
        )


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 8, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(8, 16, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 1, 3, 1, 1),
        )

    def forward(self, x, y):
        condition = F.interpolate(
            x.amax(dim=2), size=y.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.net(torch.cat((condition, y), dim=1))


def rates(pred, truth, valid=None):
    valid = np.ones_like(truth, dtype=bool) if valid is None else valid
    tp = np.sum(pred & truth & valid)
    fn = np.sum(~pred & truth & valid)
    fp = np.sum(pred & ~truth & valid)
    tn = np.sum(~pred & ~truth & valid)
    return dict(
        fnr=float(fn / (fn + tp)) if fn + tp else float("nan"),
        fpr=float(fp / (fp + tn)) if fp + tn else float("nan"),
    )


def main(steps):
    torch.set_num_threads(4)
    torch.manual_seed(4560)
    np.random.seed(4560)
    # keep the first eight files for training and the last four for monitoring
    triples = [load_pair(i) for i in IDS]
    X, Y, S = [torch.stack([t[j] for t in triples]) for j in range(3)]
    assert X.shape == (12, 1, 96, 32, 64) and Y.shape == (12, 1, 128, 256)
    assert rates(np.array([1, 0, 1, 0], bool), np.array([1, 1, 0, 0], bool)) == dict(
        fnr=0.5, fpr=0.5
    )
    g, d = Generator(), Discriminator()
    og = torch.optim.Adam(g.parameters(), lr=1e-4, betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), lr=1e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    history = []
    start = time.perf_counter()

    def evaluate(step, gl=float("nan"), dl=float("nan"), adv=float("nan")):
        g.eval()
        with torch.no_grad():
            pred = g(X, S)
            train = float(F.l1_loss(pred[:8], Y[:8]))
            monitor = float(F.l1_loss(pred[8:], Y[8:]))
            vals = [
                rates(p[0].numpy() > 16 / 255, y[0].numpy() > 16 / 255)
                for p, y in zip(pred[8:], Y[8:])
            ]
        row = dict(
            step=step,
            g_loss=gl,
            d_loss=dl,
            g_adversarial=adv,
            train_mae=train,
            monitor_mae=monitor,
            monitor_fnr=float(np.median([v["fnr"] for v in vals])),
            monitor_fpr=float(np.median([v["fpr"] for v in vals])),
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        g.train()

    evaluate(0)
    for step in range(1, steps + 1):
        ids = torch.randperm(8)[:2]
        x, y, s = X[ids], Y[ids], S[ids]
        fake = g(x, s)
        for p in d.parameters():
            p.requires_grad_(True)
        real_logits = d(x, y)
        fake_logits = d(x, fake.detach())
        dl = 0.5 * (
            bce(real_logits, torch.ones_like(real_logits))
            + bce(fake_logits, torch.zeros_like(fake_logits))
        )
        od.zero_grad()
        dl.backward()
        od.step()
        for p in d.parameters():
            p.requires_grad_(False)
        logits = d(x, fake)
        adv = bce(logits, torch.ones_like(logits))
        l1 = F.l1_loss(fake, y)
        gl = adv + 1000 * l1
        og.zero_grad()
        gl.backward()
        og.step()
        assert torch.isfinite(gl) and torch.isfinite(dl)
        if step % 10 == 0 or step == steps:
            evaluate(step, float(gl.detach()), float(dl.detach()), float(adv.detach()))
    elapsed = time.perf_counter() - start
    with (OUT/"training_history.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=history[0])
        w.writeheader()
        w.writerows(history)
    config = dict(
        seed=4560,
        steps=steps,
        batch_size=2,
        learning_rate=1e-4,
        adam_betas=[0.5, 0.999],
        lambda_l1=1000,
        lambda_perceptual=0,
        device="cpu",
        torch_version=torch.__version__,
        train_ids=list(range(1, 9)),
        monitor_ids=[9, 10, 13, 14],
        runtime_seconds=elapsed,
        g_parameters=sum(p.numel() for p in g.parameters()),
        d_parameters=sum(p.numel() for p in d.parameters()),
        baseline_zero_monitor_mae=float(Y[8:].abs().mean()),
        initial=history[0],
        final=history[-1]
    )
    (OUT/"training_summary.json").write_text(json.dumps(config, indent=2))
    torch.save(
        {
            "generator": g.state_dict(),
            "discriminator": d.state_dict(),
            "config": config,
        },
        OUT/"pretest_checkpoint.pt",
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    st = [h["step"] for h in history]
    axes[0].plot(st, [h["train_mae"] for h in history], label="Training (8 files)")
    axes[0].plot(st, [h["monitor_mae"] for h in history], label="Monitor (4 files)")
    axes[0].axhline(
        config["baseline_zero_monitor_mae"],
        color="gray",
        ls=":",
        label="All-background monitor",
    )
    axes[0].set_ylabel("Mean absolute intensity error")
    axes[0].legend(fontsize=7)
    axes[1].plot(
        st[1:], [h["g_adversarial"] for h in history[1:]], label="Generator BCE"
    )
    axes[1].plot(st[1:], [h["d_loss"] for h in history[1:]], label="Discriminator BCE")
    axes[1].set_ylabel("Adversarial loss")
    axes[1].legend(fontsize=7)
    axes[2].plot(
        st, [100 * h["monitor_fnr"] for h in history], label="Missed foreground (FNR)"
    )
    axes[2].plot(
        st, [100 * h["monitor_fpr"] for h in history], label="False foreground (FPR)"
    )
    axes[2].set_ylabel("Median proxy mask error (%)")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("Optimizer step")
        ax.grid(alpha=0.2)
    fig.suptitle("Small cGAN training test", fontsize=11)
    fig.savefig(OUT/"training_diagnostics.png", dpi=180)
    plt.close(fig)
    g.eval()
    with torch.no_grad():
        pred = g(X[8:], S[8:]).numpy()
    fig, axes = plt.subplots(2, 3, figsize=(9, 3.5), layout="constrained")
    for k, i in enumerate([9, 10]):
        axes[k, 0].imshow(X[i - 1, 0].amax(dim=0), vmin=0, vmax=1, cmap="viridis")
        axes[k, 0].set_title(f"Scene {i} radar projection")
        axes[k, 1].imshow(Y[i - 1, 0], vmin=0, vmax=1, cmap="gray")
        axes[k, 1].set_title("Released target intensity")
        axes[k, 2].imshow(pred[k, 0], vmin=0, vmax=1, cmap="gray")
        axes[k, 2].set_title("Diagnostic prediction")
        for ax in axes[k]:
            ax.axis("off")
    fig.savefig(OUT/"pretest_predictions.png", dpi=160)
    plt.close(fig)
    # this sweep shows how the radar mask changes with the cutoff on the 12 development files
    sweep = []
    phi = np.linspace(58, 121, 64)
    theta = np.linspace(76, 107, 32)
    th, ph = np.meshgrid(
        np.linspace(75, 106, 128), np.linspace(121, 58, 256), indexing="ij"
    )
    for threshold in np.arange(-40, -4, 2):
        vals = []
        for i in IDS:
            raw = loadmat(DATA/"radar"/f"radar_heatmap_{i}.mat")["sph_pwr"]
            front = radar_power(raw).max(axis=0).T
            db = 10 * np.log10(np.maximum(front / front.max(), 1e-6))
            aligned = RegularGridInterpolator(
                (theta, phi), db, bounds_error=False, fill_value=np.nan
            )((th, ph))
            vals.append(
                rates(
                    aligned > threshold,
                    Y[IDS.index(i), 0].numpy() > 16 / 255,
                    np.isfinite(aligned),
                )
            )
        sweep.append(
            dict(
                threshold_db=int(threshold),
                median_fnr=float(np.median([v["fnr"] for v in vals])),
                median_fpr=float(np.median([v["fpr"] for v in vals])),
            )
        )
    with (OUT/"radar_threshold_sweep.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=sweep[0])
        w.writeheader()
        w.writerows(sweep)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    main(parser.parse_args().steps)
