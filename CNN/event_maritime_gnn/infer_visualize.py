"""Run a trained GNN checkpoint on a handful of validation event-frames and
save side-by-side PNGs (event frame with predicted vs. ground-truth boxes
drawn) -- the GNN counterpart to ../event_maritime/infer_visualize.py.

Usage:
    python infer_visualize.py --data-dir ../event_maritime/built_dvs \
        --checkpoint checkpoints/best.pt --n 8 --out-dir preview
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from dataset import EventManifestDataset, STRIDE
from model import EventGNN
from centernet_utils import decode_boxes


def event_frame_to_rgb(grid, gamma=0.45):
    """gamma < 1 boosts dim pixels for human visibility (display only, same
    reasoning as track_sequence.py's event_frame_to_rgb)."""
    off, on = grid[0], grid[1]
    off_disp = np.power(np.clip(off, 0, 1), gamma)
    on_disp = np.power(np.clip(on, 0, 1), gamma)
    rgb = np.zeros((*off.shape, 3), dtype=np.uint8)
    rgb[..., 0] = (off_disp * 255).astype(np.uint8)  # OFF -> red
    rgb[..., 2] = (on_disp * 255).astype(np.uint8)   # ON -> blue
    return Image.fromarray(rgb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../event_maritime/built_dvs")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--out-dir", default="preview")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--score-thresh", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.45,
                         help="<1 brightens dim event pixels for visibility (display only)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    ck_args = ckpt["args"]
    model = EventGNN(in_ch=2, width=ck_args["width"], depth=ck_args["depth"],
                      k=ck_args.get("k", 9), window=ck_args.get("window", 7),
                      extra_down=ck_args.get("extra_down", 2)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_ds = EventManifestDataset(args.data_dir, split="val", augment=False)
    n = min(args.n, len(val_ds))
    idxs = np.linspace(0, len(val_ds) - 1, n).astype(int)

    with torch.no_grad():
        for k, idx in enumerate(idxs):
            sample = val_ds[idx]
            image = sample["image"].unsqueeze(0).to(device)
            heatmap, wh, offset = model(image)
            preds = decode_boxes(heatmap[0], wh[0], offset[0], STRIDE, score_thresh=args.score_thresh)

            img = event_frame_to_rgb(sample["image"].numpy(), gamma=args.gamma)
            draw = ImageDraw.Draw(img)
            for x1, y1, x2, y2 in sample["boxes"]:
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
            for x1, y1, x2, y2, score in preds:
                draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 0), width=1)

            out_path = os.path.join(args.out_dir, f"{sample['sequence']}_frame{sample['frame_id']:04d}.png")
            img.save(out_path)
            print(f"Saved {out_path} ({len(sample['boxes'])} gt, {len(preds)} pred boxes)")


if __name__ == "__main__":
    main()
