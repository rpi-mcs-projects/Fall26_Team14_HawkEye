"""Compare peak range and power coverage in one simulated scene and the training captures"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from data_utils import radar_power
from final_experiment import DATA, ROOT, date_split, write_csv


def describe(power):
    # a power ratio of 0.01 is 20 dB below this capture's peak
    power = power / power.max()
    peak = np.unravel_index(power.argmax(), power.shape)
    return {
        "peak_range_m": 3 + 0.125 * int(peak[0]),
        "voxels_above_minus20_dB_pct": 100 * float(np.mean(power >= 0.01)),
        "front_above_minus20_dB_pct": 100 * float(np.mean(power.max(0) >= 0.01)),
    }


def main():
    out = ROOT/"results/final"
    synthetic = loadmat(
        ROOT/"results/synthetic_scene.mat", variable_names=["heatmap"]
    )["heatmap"]
    values = describe(synthetic)
    rows = []
    for r in date_split():
        if r["split"] != "train":
            continue
        raw = loadmat(DATA/"radar"/f"radar_heatmap_{r['id']}.mat")["sph_pwr"]
        rows.append(
            dict(
                id=r["id"],
                format="complex" if np.iscomplexobj(raw) else "real",
                **describe(radar_power(raw)),
            )
        )
    write_csv(out/"synthesis_comparison.csv", rows)
    report = {
        "synthetic_one_scene": values,
        "measured_train_median": {
            k: float(np.median([r[k] for r in rows])) for k in values
        },
        "train_pairs": len(rows),
        "cutoff_db": -20,
        "scope": "Each volume normalized to its own peak. Grid statistics are descriptive.",
    }
    (out/"synthesis_comparison.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
