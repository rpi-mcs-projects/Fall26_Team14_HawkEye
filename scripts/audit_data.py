"""Match radar and stereo files by ID, check their contents and plot three examples"""

from pathlib import Path
import csv, hashlib, json
import numpy as np
from scipy.io import loadmat
from PIL import Image, ImageOps
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_utils import radar_power

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"HawkEye-Data-Code" / "Dataset"
OUT = ROOT/"results"
OUT.mkdir(exist_ok=True)
rows, fingerprints = [], {}
radar_ids = {int(p.stem.rsplit("_", 1)[1]) for p in (DATA/"radar").glob("*.mat")}
depth_ids = {
    int(p.stem.rsplit("_", 1)[1]) for p in (DATA/"stereo camera").glob("*.jpg")
}
camera_ids = {int(p.stem.rsplit("_", 1)[1]) for p in (DATA/"camera").glob("*.jpg")}

examples = []
for i in sorted(radar_ids & depth_ids):
    rf = DATA/"radar"/f"radar_heatmap_{i}.mat"
    df = DATA/"stereo camera"/f"stereo_depthMap_{i}.jpg"
    cf = DATA/"camera"/f"rgbCamera_{i}.jpg"
    x = loadmat(rf)["sph_pwr"]
    y = np.asarray(Image.open(df))
    assert x.shape == (96, 64, 32) and y.shape == (128, 256)
    assert np.isfinite(x).all()
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    fingerprints.setdefault(digest, []).append(i)
    rows.append(
        dict(
            scene_id=i,
            rgb_available=cf.exists(),
            radar_shape="96x64x32",
            depth_shape="128x256",
            complex=bool(np.iscomplexobj(x)),
            imaginary_energy_fraction=float(np.sum(x.imag**2) / np.sum(np.abs(x) ** 2)),
            foreground_fraction_gt16=float(np.mean(y > 16)),
            radar_sha256=digest,
        )
    )
    if i in (14, 15, 22):
        # reverse azimuth so left and right match the authors' front view
        power = radar_power(x)
        front = power.max(axis=0).T[:, ::-1]
        db = 10 * np.log10(np.maximum(front / front.max(), 1e-6))
        examples.append((i, np.asarray(ImageOps.exif_transpose(Image.open(cf))), y, db))

with (OUT/"dataset_audit.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

summary = dict(
    pairs=len(rows),
    all_shapes_valid=True,
    all_finite=True,
    radar_files=len(radar_ids),
    depth_files=len(depth_ids),
    rgb_files=len(camera_ids),
    missing_radar_ids=sorted(set(range(1, 287)) - radar_ids),
    missing_depth_ids=sorted(set(range(1, 287)) - depth_ids),
    paired_ids_without_rgb=sorted((radar_ids & depth_ids) - camera_ids),
    complex_arrays=sum(r["complex"] for r in rows),
    duplicate_radar_groups=[v for v in fingerprints.values() if len(v) > 1],
    cad_models=len(list((ROOT/"HawkEye-Data-Code/Synthesizer/CAD").glob("*.mat"))),
    median_foreground_fraction_gt16=float(
        np.median([r["foreground_fraction_gt16"] for r in rows])
    ),
    input_transform="Complex arrays: squared magnitude, nonnegative real arrays: as stored. Per-scene peak-normalized log power [-60,0] dB -> [0,1]",
    split_status="No scientific train/test split: scene, vehicle and weather group metadata not supplied.",
    diagnostic_train_ids=list(range(1, 9)),
    diagnostic_monitor_ids=[9, 10, 13, 14],
    evaluation_warning="Monitor IDs are disjoint files, not verified independent vehicles/scenes. No test-set claim.",
)

(OUT/"audit_summary.json").write_text(json.dumps(summary, indent=2))
fig, axes = plt.subplots(3, 3, figsize=(11, 6.5), layout="constrained")
for axrow, (i, rgb, depth, db) in zip(axes, examples):
    axrow[0].imshow(rgb)
    axrow[0].set_title(f"Scene {i}: RGB reference")
    axrow[1].imshow(depth, cmap="gray", vmin=0, vmax=255)
    axrow[1].set_title("Released stereo depth intensity")
    axrow[2].imshow(
        db, cmap="viridis", vmin=-40, vmax=0, extent=(121, 58, 107, 76), aspect="auto"
    )
    axrow[2].set_title("Radar front projection (dB)")
    for ax in axrow[:2]:
        ax.axis("off")
    axrow[2].set_xlabel("Azimuth (degrees)")
    axrow[2].set_ylabel("Polar angle (degrees)")

fig.savefig(OUT/"paired_examples.png", dpi=160)
plt.close(fig)
print(json.dumps(summary, indent=2))
