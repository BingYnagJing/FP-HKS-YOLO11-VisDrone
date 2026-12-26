"""Unified evaluator + CUDA Event latency benchmark + report figure generator."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from custom_modules import register_custom_modules


def benchmark_latency_ms(model_nn: torch.nn.Module, imgsz: int = 640, warmup: int = 20, iters: int = 100) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_nn = model_nn.to(device).eval()
    x = torch.randn(1, 3, imgsz, imgsz, device=device)
    if device == "cuda":
        with torch.no_grad():
            for _ in range(warmup):
                _ = model_nn(x)
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                _ = model_nn(x)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
        arr = np.array(times)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
            "fps_p50": round(float(1000.0 / max(np.percentile(arr, 50), 1e-6)), 1),
        }
    t0 = time.time()
    with torch.no_grad():
        for _ in range(10):
            _ = model_nn(x)
    ms = (time.time() - t0) * 100.0
    return {"p50_ms": round(ms, 3), "p95_ms": round(ms, 3), "mean_ms": round(ms, 3), "fps_p50": round(1000.0 / ms, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    proj = Path(args.project)
    out = Path(args.out) if args.out else proj / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    per_class = {}

    for run_name in args.runs:
        run_dir = proj / run_name
        ckpt = run_dir / "weights" / "best.pt"
        if not ckpt.is_file():
            print(f"[skip] missing {ckpt}")
            continue

        print(f"\n===== Evaluating {run_name} on split={args.split} =====")
        # Use YOLO26 source checkout if run_meta says 8.4.x
        is_y26 = "yolo26" in run_name.lower()
        meta_path = run_dir / "run_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if str(meta.get("ultralytics_version", "")).startswith("8.4"):
                is_y26 = True

        # Clean import note: evaluate in subprocess if mixing 8.3 & 8.4; otherwise direct
        y26_repo = os.environ.get("YOLO26_REPO", str(ROOT / "third_party" / "YOLO26"))
        if is_y26 and y26_repo not in sys.path and Path(y26_repo).is_dir():
            sys.path.insert(0, y26_repo)
        else:
            register_custom_modules()

        from ultralytics import YOLO
        from ultralytics.utils.torch_utils import get_flops

        model = YOLO(str(ckpt))
        params = int(sum(p_.numel() for p_ in model.model.parameters()))
        try:
            gflops = round(float(get_flops(model.model, imgsz=args.imgsz)), 2)
        except Exception:
            gflops = -1.0

        lat = benchmark_latency_ms(model.model, imgsz=args.imgsz)
        r = model.val(
            data=args.data,
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device="0" if torch.cuda.is_available() else "cpu",
            project=str(out),
            name=run_name,
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        res = {k: round(float(v), 5) for k, v in r.results_dict.items()}
        # Per-class AP50 and AP50-95
        names = r.names
        ap50_cls = r.box.ap50.tolist() if hasattr(r.box, "ap50") else []
        ap_cls = r.box.ap.tolist() if hasattr(r.box, "ap") else []
        per_class[run_name] = {
            names[i]: {"ap50": round(ap50_cls[i], 4), "ap50_95": round(ap_cls[i], 4)}
            for i in range(min(len(ap50_cls), len(ap_cls)))
        }
        row = {
            "run": run_name,
            "precision": res.get("metrics/precision(B)", 0.0),
            "recall": res.get("metrics/recall(B)", 0.0),
            "mAP50": res.get("metrics/mAP50(B)", 0.0),
            "mAP50-95": res.get("metrics/mAP50-95(B)", 0.0),
            "params_M": round(params / 1e6, 3),
            "GFLOPs": gflops,
            "lat_p50_ms": lat["p50_ms"],
            "lat_p95_ms": lat["p95_ms"],
            "fps_p50": lat["fps_p50"],
        }
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ts = meta.get("transfer_stats") or {}
            row["transfer_pct"] = round(100 * ts.get("param_ratio", 0.0), 1) if ts else -1.0
            row["train_min"] = round(meta.get("wall_seconds", 0.0) / 60.0, 2)
        rows.append(row)
        print("  ", row)

    if not rows:
        print("No checkpoints evaluated.")
        return

    # Save CSV & JSON
    keys = list(rows[0].keys())
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps({"rows": rows, "per_class": per_class}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save clean Markdown table
    md_lines = [
        "| " + " | ".join(keys) + " |",
        "| " + " | ".join(["---"] * len(keys)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    (out / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
