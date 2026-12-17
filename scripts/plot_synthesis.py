"""Plot the visible car surface and the top and front radar views from the saved simulation"""

from pathlib import Path
from scipy.io import loadmat
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
s = loadmat(root/"results/synthetic_scene.mat")
h = s["heatmap"]
pts = s["visible"]
fig = plt.figure(figsize=(10.5, 3), layout="constrained")
a = fig.add_subplot(131, projection="3d")
a.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.5)
a.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="Visible CAD surface")
a.view_init(20, 35)
a.tick_params(labelsize=8)

for panel, arr, extent, title, xlabel, ylabel in [
    (
        132,
        h.max(axis=2),
        (58, 121, 14.875, 3),
        "Synthesized top view",
        "Azimuth (degrees)",
        "Range (m)",
    ),
    (
        133,
        h.max(axis=0).T,
        (58, 121, 107, 76),
        "Synthesized front view",
        "Azimuth (degrees)",
        "Polar angle (degrees)",
    ),
]:
    a = fig.add_subplot(panel)
    im = a.imshow(
        10 * np.log10(np.maximum(arr / h.max(), 1e-6)),
        extent=extent,
        aspect="auto",
        vmin=-40,
        vmax=0,
        cmap="viridis",
    )
    a.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im, ax=a, label="Relative power (dB)", shrink=0.85)

fig.savefig(root/"results/synthesis_report.png", dpi=200)
