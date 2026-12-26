"""Compute size-bucketed Recall@IoU=0.5 (small <32^2, medium 32^2..96^2, large >=96^2 at 640px)
to prove directly whether architectural changes improve small-object detection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from custom_modules import register_custom_modules


def box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (N,4) and (M,4) xyxy arrays."""
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = np.clip(boxes1[:, 2] - boxes1[:, 0], 0, None) * np.clip(boxes1[:, 3] - boxes1[:, 1], 0, None)
    a2 = np.clip(boxes2[:, 2] - boxes2[:, 0], 0, None) * np.clip(boxes2[:, 3] - boxes2[:, 1], 0, None)
    union = a1[:, None] + a2[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def eval_buckets(ckpt: Path, img_dir: Path, lbl_dir: Path, imgsz: int = 640, conf: float = 0.25, iou_thr: float = 0.5, max_imgs: int = 0) -> dict:
    register_custom_modules()
    from ultralytics import YOLO

    model = YOLO(str(ckpt))
    imgs = sorted(img_dir.glob("*.jpg"))
    if max_imgs > 0:
        imgs = imgs[:max_imgs]

    counts = {"tiny_<16": [0, 0], "small_16-32": [0, 0], "medium_32-96": [0, 0], "large_>=96": [0, 0]}

    # Batch predict for speed
    preds = model.predict(
        source=[str(p) for p in imgs],
        imgsz=imgsz,
        conf=conf,
        iou=0.7,
        max_det=300,
        stream=True,
        verbose=False,
        device="0" if torch.cuda.is_available() else "cpu",
    )

    for img_path, res in zip(imgs, preds):
        w_img, h_img = Image.open(img_path).size
        scale = imgsz / max(w_img, h_img)
        lbl_path = lbl_dir / img_path.with_suffix(".txt").name
        if not lbl_path.is_file():
            continue
        gts = []
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw / 2) * w_img
            y1 = (cy - bh / 2) * h_img
            x2 = (cx + bw / 2) * w_img
            y2 = (cy + bh / 2) * h_img
            gts.append((cls, x1, y1, x2, y2, ((bw * w_img * scale) * (bh * h_img * scale)) ** 0.5))
        if not gts:
            continue

        pb = res.boxes
        p_xyxy = pb.xyxy.cpu().numpy() if pb is not None and len(pb) else np.zeros((0, 4))
        p_cls = pb.cls.cpu().numpy().astype(int) if pb is not None and len(pb) else np.zeros((0,), dtype=int)

        gt_xyxy = np.array([g[1:5] for g in gts], dtype=np.float32)
        gt_cls = np.array([g[0] for g in gts], dtype=int)

        if len(p_xyxy):
            iou = box_iou_np(gt_xyxy, p_xyxy)
            same_cls = (gt_cls[:, None] == p_cls[None, :])
            matched = (iou * same_cls).max(axis=1) >= iou_thr
        else:
            matched = np.zeros(len(gts), dtype=bool)

        for i, g in enumerate(gts):
            side = g[5]
            if side < 16:
                k = "tiny_<16"
            elif side < 32:
                k = "small_16-32"
            elif side < 96:
                k = "medium_32-96"
            else:
                k = "large_>=96"
            counts[k][1] += 1
            if matched[i]:
                counts[k][0] += 1

    return {
        k: {"hit": h, "total": t, "recall_pct": round(100.0 * h / max(t, 1), 2)}
        for k, (h, t) in counts.items()
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--img-dir", required=True)
    p.add_argument("--lbl-dir", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max-imgs", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for rn in args.runs:
        ckpt = Path(args.project) / rn / "weights" / "best.pt"
        if not ckpt.is_file():
            continue
        print(f"Size-bucket eval: {rn} ...")
        results[rn] = eval_buckets(ckpt, Path(args.img_dir), Path(args.lbl_dir), conf=args.conf, max_imgs=args.max_imgs)
        print(" ", {k: v["recall_pct"] for k, v in results[rn].items()})
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved", out)


if __name__ == "__main__":
    main()
