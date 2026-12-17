from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
from matplotlib.colors import ListedColormap
from matplotlib import ticker

P = Path(__file__).parent
D = Path("results/final")
A = Path("results/final_balanced_l1")
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelsize": 8,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
    }
)
teal = "#006f70"
rust = "#b24d23"
ink = "#18343f"
blue = "#345e98"


def save(fig, name):
    fig.savefig(P / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025, dpi=370)
    fig.savefig(P / (name + ".png"), bbox_inches="tight", pad_inches=0.025, dpi=155)
    plt.close(fig)


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def curve(name, seed):
    folder = A if name == "balanced_l1" else D
    return (
        np.array(
            [float(r["val_iou"]) for r in rows(folder/f"{name}_{seed}_history.csv")]
        )
        * 100
    )


fig, axs = plt.subplots(2, 1, figsize=(3.44, 2.76), sharex=True, sharey=True)
for ax, kind, title in zip(axs, ["", "balanced_"], ["Ordinary L1", "Balanced L1"]):
    for name, co, ls, lab in [
        ("l1", blue, "-", "Generator alone"),
        ("cgan", rust, "--", "With discriminator"),
    ]:
        ys = np.array([curve(kind + name, s) for s in [4560, 4561, 4562]])
        ax.plot(range(1, 31), ys.mean(axis=0), color=co, ls=ls, lw=1.4, label=lab)
        print(
            kind + name,
            "first,last,peak",
            ys.mean(0)[0],
            ys.mean(0)[-1],
            ys.mean(0).max(),
        )
    ax.set(
        xlim=(1, 30),
        ylim=(15, 52),
        yticks=[20, 30, 40, 50],
        xticks=[1, 5, 10, 15, 20, 25, 30],
    )
    ax.set_title(title, loc="left", pad=3, fontweight="bold", color=ink)
    ax.grid(axis="y", lw=0.45, color="#cbd4d6")
    ax.tick_params(length=2, pad=2)
axs[1].set_xlabel("Epoch", labelpad=2)
fig.text(0.006, 0.53, "Validation IoU (%)", ha="center", va="center", rotation=90)
fig.subplots_adjust(left=0.127, right=0.976, bottom=0.14, top=0.85, hspace=0.40)
axs[0].legend(
    loc="lower center",
    bbox_to_anchor=(0.47, 1.13),
    ncol=2,
    frameon=False,
    fontsize=7.3,
    handlelength=2.3,
    columnspacing=1.2,
)
save(fig, "curves")
ex = np.load(D/"test_outputs.npz")
fig, axes = plt.subplots(3, 6, figsize=(7.04, 2.24))
palette = ["#f1f3f2", "#205c71", "#cc541f", "#e4b643"]
for i, n in enumerate([180, 241, 252]):
    k = list(ex["id"]).index(n)
    target = ex["target"][k, 0, 5:]
    truth = target > 16 / 255
    methods = ["l1", "balanced_cgan"]
    imgs = [60 * (ex["radar"][k, 0, 5:] - 1), target]
    for model in methods:
        pred = ex[model][k, 0, 5:]
        mask = pred > float(ex[model + "_cutoff"])
        err = np.zeros_like(target)
        err[truth & mask] = 1
        err[truth & ~mask] = 2
        err[~truth & mask] = 3
        imgs.extend([pred, err])
    for j, (ax, arr) in enumerate(zip(axes[i], imgs)):
        if j in [3, 5]:
            ax.imshow(
                arr,
                cmap=ListedColormap(palette),
                vmin=0,
                vmax=3,
                interpolation="nearest",
            )
        elif j == 0:
            ax.imshow(arr, cmap="magma", vmin=-40, vmax=0)
        else:
            ax.imshow(arr, cmap="gray", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 0:
            ax.set_title(
                ["Radar", "Stereo target", "L1", "L1 mask", "Bal. cGAN", "cGAN mask"][
                    j
                ],
                pad=4,
                fontsize=8.2,
            )
        if j == 0:
            ax.set_ylabel(str(n), rotation=0, labelpad=11, va="center", fontsize=8)
fig.subplots_adjust(
    left=0.042, right=0.999, wspace=0.045, hspace=0.08, top=0.88, bottom=0.141
)
fig.legend(
    handles=[
        Patch(color=c, label=t)
        for c, t in zip(
            palette[1:], ["Correct car pixel", "Missed car pixel", "False positive"]
        )
    ],
    loc="lower center",
    ncol=3,
    fontsize=7.6,
    frameon=False,
    handlelength=1.2,
    bbox_to_anchor=(0.5, -0.025),
)
save(fig, "examples")
fig, ax = plt.subplots(figsize=(7.05, 2.18))
ax.set_xlim(0, 510)
ax.set_ylim(0, 157)
ax.axis("off")


def box(x, y, w, h, t, detail, shade=False):
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            fc=("#e4f3f1" if shade else "#f1f4f5"),
            ec=(teal if shade else "#82979d"),
            lw=0.7,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.67,
        t,
        ha="center",
        va="center",
        fontsize=8.3,
        weight="bold",
        color=ink,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        detail,
        ha="center",
        va="center",
        fontsize=7.6,
        color=ink,
    )


def edge(points, co=ink, ls="-"):
    x, y = zip(*points)
    ax.plot(x, y, lw=1, color=co, ls=ls)
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            shrinkA=0,
            shrinkB=0,
            mutation_scale=8,
            arrowstyle="-|>",
            lw=1,
            color=co,
        )
    )


box(1, 105, 96, 35, "Radar volume", "96 × 32 × 64")
box(122, 105, 100, 35, "3D encoder", "32 features")
box(256, 105, 108, 35, "2D decoder", "8 upsampling stages", True)
box(390, 105, 119, 35, "Predicted image", "128 × 256 intensities")
edge([(97, 122.5), (122, 122.5)])
edge([(222, 122.5), (256, 122.5)])
edge([(364, 122.5), (390, 122.5)])
edge([(49, 140), (49, 153), (310, 153), (310, 140)], teal)
ax.text(
    172,
    153,
    " Eight range maps enter after stage 6 ",
    ha="center",
    va="center",
    backgroundcolor="white",
    fontsize=7.6,
    color=teal,
)
box(1, 47, 144, 36, "Radar + candidate image", "Stereo target or prediction")
box(169, 47, 121, 36, "Discriminator", "One score per pair", True)
box(350, 47, 159, 36, "Reconstruction loss", "L1 against the stereo target")
edge([(49, 105), (49, 83)])
edge([(449, 105), (449, 83)])
edge([(390, 111), (378, 111), (378, 94), (119, 94), (119, 83)])
edge([(145, 65), (169, 65)])
edge([(229, 47), (229, 29), (322, 29)])
edge([(430, 47), (430, 29), (403, 29)])
ax.text(
    362.5,
    29,
    "Generator loss",
    ha="center",
    va="center",
    fontsize=8.1,
    weight="bold",
    color=teal,
)
ax.text(2, 25, "Training only", fontsize=8.2, weight="bold", color=teal)
ax.text(
    255,
    7,
    "The generator uses radar alone at inference. Its output is thresholded to obtain a car mask.",
    ha="center",
    va="center",
    fontsize=8,
    color=ink,
)
fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
save(fig, "system")
