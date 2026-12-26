"""Local size-bucket recall@IoU0.5 on VisDrone test-dev for exported best.pt (4 runs)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
IMG = ROOT / "datasets/VisDrone/images/test"
LBL = ROOT / "datasets/VisDrone/labels/test"
RUNS = {
    "baseline": ROOT / "runs/visdrone/baseline/weights/best.pt",
    "p2_naive": ROOT / "runs/visdrone/p2_naive/weights/best.pt",
    "p2_smart": ROOT / "runs/visdrone/p2_smart/weights/best.pt",
    "p2_pro": ROOT / "runs/visdrone/p2_pro/weights/best.pt",
}

def iou_np(b1, b2):
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0]); y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2]); y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = np.clip(b1[:, 2] - b1[:, 0], 0, None) * np.clip(b1[:, 3] - b1[:, 1], 0, None)
    a2 = np.clip(b2[:, 2] - b2[:, 0], 0, None) * np.clip(b2[:, 3] - b2[:, 1], 0, None)
    return inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-6)

def main():
    imgs = sorted(IMG.glob("*.jpg"))
    meta = {}
    for ip in imgs:
        w, h = Image.open(ip).size
        sc = 640.0 / max(w, h)
        gts = []
        lp = LBL / (ip.stem + ".txt")
        if lp.is_file():
            for ln in lp.read_text().splitlines():
                p = ln.split()
                if len(p) < 5: continue
                c = int(p[0]); cx, cy, bw, bh = map(float, p[1:5])
                x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
                side = (((bw * w) * sc) * ((bh * h) * sc)) ** 0.5
                k = "tiny_<16" if side < 16 else "small_16-32" if side < 32 else "medium_32-96" if side < 96 else "large_>=96"
                gts.append((c, x1, y1, x2, y2, k))
        meta[ip.name] = gts
        if ip.name == imgs[0].name:
            print("sample gt", len(gts), flush=True)
        if len(meta) % 400 == 0:
            print("read", len(meta), flush=True)

    from custom_modules import register_custom_modules
    register_custom_modules()
    from ultralytics import YOLO
    out = {}
    import torch
    for name, ckpt in RUNS.items():
        torch.cuda.empty_cache()
        y = YOLO(str(ckpt))
        counts = {k: [0, 0] for k in ["tiny_<16", "small_16-32", "medium_32-96", "large_>=96"]}
        CH = 16
        for ci in range(0, len(imgs), CH):
            chunk = imgs[ci:ci+CH]
            rs = y.predict(source=[str(p) for p in chunk], imgsz=640, conf=0.25, iou=0.7, max_det=300,
                           batch=4, half=True, device="0", verbose=False)
            for ip, res in zip(chunk, rs):
                gts = meta[ip.name]
                if not gts: continue
                pb = res.boxes
                if pb is not None and len(pb):
                    pxy = pb.xyxy.cpu().numpy(); pcls = pb.cls.cpu().numpy().astype(int)
                    gxy = np.array([g[1:5] for g in gts], dtype=np.float32)
                    gcls = np.array([g[0] for g in gts], dtype=int)
                    matchmat = iou_np(gxy, pxy) * (gcls[:, None] == pcls[None, :])
                    hit = matchmat.max(axis=1) >= 0.5
                else:
                    hit = np.zeros(len(gts), bool)
                for g, h in zip(gts, hit):
                    counts[g[5]][1] += 1; counts[g[5]][0] += int(h)
            del rs
            if ci % 320 == 0:
                print(name, ci, "/", len(imgs), flush=True)
        res_d = {k: {"hit": h, "total": t, "recall_pct": round(100 * h / max(t, 1), 2)} for k, (h, t) in counts.items()}
        out[name] = res_d
        print("BUCKET", name, json.dumps(res_d), flush=True)
    (Path(__file__).resolve().parent / "rerun_bucket_local_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", flush=True)

if __name__ == "__main__":
    main()
