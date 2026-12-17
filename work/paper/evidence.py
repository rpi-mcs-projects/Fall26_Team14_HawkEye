from pathlib import Path
from collections import Counter
import csv, numpy as np
from PIL import Image


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


out = Path("results/final")
alt = Path("results/final_balanced_l1")
split = read(out/"split.csv")
audit = {int(v["scene_id"]): v for v in read("results/dataset_audit.csv")}
print(Counter((s["split"], audit[int(s["id"])]["complex"]) for s in split))
print(Counter(s["date"] for s in split))
data = read(out/"test_metrics.csv") + [
    x for x in read(alt/"test_metrics.csv") if x["method"].startswith("balanced_l1")
]
test = [int(r["id"]) for r in split if r["split"] == "test"]
print("test subset", test[:2], test[-18:])
for name in ["radar", "mean_image", "l1", "cgan", "balanced_l1", "balanced_cgan"]:
    trials = []
    for seed in sorted(set(int(r["seed"]) for r in data if r["method"] == name)):
        rr = [r for r in data if r["method"] == name and int(r["seed"]) == seed]
        assert [int(r["id"]) for r in rr] == test
        m = (
            np.median(
                [[float(r[k]) for k in ["iou", "fnr", "fpr"]] for r in rr], axis=0
            )
            * 100
        )
        trials.append(m)
        if not seed:
            print(name, rr[0]["cutoff"])
            continue
        z = [
            r
            for r in data
            if r["method"] == name + "_mismatched" and int(r["seed"]) == seed
        ]
        h = read((alt if name == "balanced_l1" else out)/f"{name}_{seed}_history.csv")
        b = max(h, key=lambda v: float(v["val_iou"]))
        assert float(b["cutoff"]) == float(rr[0]["cutoff"])
        print(
            name,
            seed,
            "epoch,cutoff,validation,matched IoU, shifted",
            b["epoch"],
            b["cutoff"],
            round(100 * float(b["val_iou"]), 2),
            round(m[0], 2),
            round(np.median([float(r["iou"]) for r in z]) * 100, 2),
        )
        if seed == 4560:
            print(
                [
                    (
                        r["id"],
                        *[round(float(r[k]) * 100, 1) for k in ("iou", "fnr", "fpr")],
                    )
                    for r in rr
                    if r["id"] in ("180", "241")
                ]
            )
    listed = next(x for x in read(out/"method_summary.csv") if x["method"] == name)
    assert np.allclose(
        np.mean(trials, axis=0), [float(listed[k]) for k in ["iou", "fnr", "fpr"]]
    )
for key in ["train", "validation", "test", "2019:02:03", "2019:11:09"]:
    files = [int(s["id"]) for s in split if key in (s["split"], s["date"])]
    y = np.array(
        [
            np.array(
                Image.open(
                    "HawkEye-Data-Code/Dataset/stereo camera/stereo_depthMap_%s.jpg" % i
                )
            )[5:]
            for i in files
        ]
    )
    print(key, "median percent car", np.median((y > 16).mean((1, 2))) * 100)
print(
    "prelim",
    Counter(
        r["split"]
        for r in split
        if int(r["id"]) in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14]
    ),
)
