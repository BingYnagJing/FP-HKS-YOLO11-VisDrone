"""Size-bucketed GT-hit recall@IoU=0.5 (exact same algorithm as previous chapters) +
average predicted boxes per image (false-alarm load proxy).

Chunked batch<=4 + fp16 inference -> bounded VRAM on A10 (never OOMs like one-shot 1610 images).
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

import fp_hks  # noqa: F401 - unpickle support for best.pt
from ultralytics import YOLO


def box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = np.clip(boxes1[:, 2] - boxes1[:, 0], 0, None) * np.clip(boxes1[:, 3] - boxes1[:, 1], 0, None)
    a2 = np.clip(boxes2[:, 2] - boxes2[:, 0], 0, None) * np.clip(boxes2[:, 3] - boxes2[:, 1], 0, None)
    union = a1[:, None] + a2[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def load_meta(imgs: list[Path], lbl_dir: Path, imgsz: int) -> dict:
    meta = {}
    for ip in imgs:
        with Image.open(ip) as im:
            w, h = im.size
        sc = float(imgsz) / max(w, h)
        gts = []
        lp = lbl_dir / (ip.stem + ".txt")
        if lp.is_file():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                p = ln.split()
                if len(p) < 5:
                    continue
                c = int(p[0])
                cx, cy, bw, bh = map(float, p[1:5])
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                side = (((bw * w) * sc) * ((bh * h) * sc)) ** 0.5
                gts.append((c, x1, y1, x2, y2, side))
        meta[ip.name] = gts
    return meta


def bucket_key(side: float) -> str:
    return "tiny_<16" if side < 16 else "small_16-32" if side < 32 else "medium_32-96" if side < 96 else "large_>=96"


def eval_buckets(ckpt: Path, img_dir: Path, lbl_dir: Path, imgsz: int = 640, conf: float = 0.25, iou_thr: float = 0.5, meta: dict | None = None) -> dict:
    imgs = sorted(img_dir.glob("*.jpg"))
    if meta is None:
        meta = load_meta(imgs, lbl_dir, imgsz)
    names = ["tiny_<16", "small_16-32", "medium_32-96", "large_>=96"]
    counts = {k: [0, 0] for k in names}
    total_preds = 0
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(ckpt))
    batch_size = 4
    for ci in range(0, len(imgs), batch_size):
        sub = imgs[ci:ci + batch_size]
        preds = model.predict(
            source=[str(p) for p in sub],
            imgsz=imgsz,
            conf=conf,
            iou=0.7,
            max_det=300,
            batch=batch_size,
            half=(device != "cpu"),
            device=device,
            verbose=False,
        )
        for ip, res in zip(sub, preds):
            pb = res.boxes
            n_pred = len(pb) if pb is not None else 0
            total_preds += n_pred
            gts = meta[ip.name]
            if not gts:
                continue
            if n_pred:
                pxy = pb.xyxy.cpu().numpy()
                pcls = pb.cls.cpu().numpy().astype(int)
                gxy = np.array([g[1:5] for g in gts], dtype=np.float32)
                gcls = np.array([g[0] for g in gts], dtype=int)
                mat = box_iou_np(gxy, pxy) * (gcls[:, None] == pcls[None, :])
                hit = mat.max(axis=1) >= iou_thr
            else:
                hit = np.zeros(len(gts), dtype=bool)
            for g, h in zip(gts, hit):
                k = bucket_key(g[5])
                counts[k][1] += 1
                counts[k][0] += int(h)
        del preds
    torch.cuda.empty_cache()
    out = {k: {"hit": h, "total": t, "recall_pct": round(100.0 * h / max(t, 1), 2)} for k, (h, t) in counts.items()}
    out["_summary"] = {"images": len(imgs), "pred_boxes_total": total_preds, "preds_per_img": round(total_preds / max(len(imgs), 1), 2), "conf": conf}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--img-dir", required=True)
    p.add_argument("--lbl-dir", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img_dir, lbl_dir = Path(args.img_dir), Path(args.lbl_dir)
    imgs = sorted(img_dir.glob("*.jpg"))
    meta = load_meta(imgs, lbl_dir, args.imgsz)

    results = {}
    for rn in args.runs:
        ckpt = Path(args.project) / rn / "weights" / "best.pt"
        if not ckpt.is_file():
            print(f"[skip] missing {ckpt}", flush=True)
            continue
        print(f"Size-bucket eval: {rn} (imgsz={args.imgsz}) ...", flush=True)
        results[rn] = eval_buckets(ckpt, img_dir, lbl_dir, imgsz=args.imgsz, conf=args.conf, meta=meta)
        print(" ", {k: v["recall_pct"] for k, v in results[rn].items() if not k.startswith("_")}, flush=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
