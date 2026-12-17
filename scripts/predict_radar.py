"""Predict a grayscale image and a car mask from one HawkEye radar file"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from final_experiment import angular_grid
from final_model import Generator
from train_cgan_pretest import load_radar


@torch.inference_mode()
def reconstruct(radar_path, checkpoint):
    # use the orientation from training and the mask threshold selected on validation data
    cfg = json.loads((checkpoint.parent/"config.json").read_text())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = Generator().eval()
    net.load_state_dict(saved["generator"])
    radar, skips = load_radar(radar_path)
    radar, skips = radar[None], skips[None]
    for field, dim in [("extra_horizontal_flip", -1), ("extra_vertical_flip", -2)]:
        if cfg[field]:
            radar, skips = radar.flip([dim]), skips.flip([dim])
    intensity = net(radar, angular_grid(skips, 32, 64))[0, 0].numpy()
    return intensity, saved["cutoff"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("radar", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path, help="New output directory")
    args = p.parse_args()
    pred, cutoff = reconstruct(args.radar, args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output/"intensity.npy", pred)
    Image.fromarray((pred * 255).round().astype("uint8")).save(
        args.output/"intensity.png"
    )
    mask = pred > cutoff
    mask[:5] = False
    Image.fromarray(mask).save(args.output/"foreground.png")
