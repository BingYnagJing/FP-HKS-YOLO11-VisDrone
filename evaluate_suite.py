"""Unified best.pt evaluator (plots=False -> never hits scipy/numpy crash).

Records P/R/mAP50/mAP50-95, per-class AP50 & AP50-95, params, GFLOPs, CUDA-event
latency (p50/p95/FPS, measured on the unfused eval model exactly like the project's
previous evaluate_suite.py so numbers are directly comparable to earlier tables).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import fp_hks  # noqa: F401 - required so custom C3k2HKS unpickles cleanly from best.pt
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def benchmark_latency_ms(model_nn: torch.nn.Module, imgsz: int = 640, warmup: int = 20, iters: int = 100) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_nn = model_nn.to(device).eval()
    x = torch.randn(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_nn(x)
        if device == "cuda":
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
                "fps_p50": round(float(1000.0 / max(np.percentile(arr, 50), 1e-6)), 1),
            }
        times = []
        import time
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model_nn(x)
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "fps_p50": round(1000.0 / max(float(np.percentile(arr, 50)), 1e-6), 1),
        }


def write_outputs(out: Path, rows: list[dict], per_class: dict) -> None:
    keys = list(rows[0].keys())
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps({"rows": rows, "per_class": per_class}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = [
        "| " + " | ".join(keys) + " |",
        "| " + " | ".join(["---"] * len(keys)) + " |",
    ]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    proj = Path(args.project)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_class = [], {}

    for run_name in args.runs:
        run_dir = proj / run_name
        ckpt = run_dir / "weights" / "best.pt"
        if not ckpt.is_file():
            print(f"[skip] missing {ckpt}", flush=True)
            continue
        print(f"\n===== Evaluating {run_name} on split={args.split} (imgsz={args.imgsz}) =====", flush=True)
        model = YOLO(str(ckpt))
        params = int(sum(p_.numel() for p_ in model.model.parameters()))
        try:
            gflops = round(float(get_flops(model.model, imgsz=args.imgsz)), 3)
        except Exception:
            gflops = -1.0
        lat = benchmark_latency_ms(model.model, imgsz=args.imgsz)
        r = model.val(
            data=args.data,
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=4,
            device="0" if torch.cuda.is_available() else "cpu",
            project=str(out),
            name=run_name,
            exist_ok=True,
            plots=False,
            save_json=False,
            verbose=False,
        )
        res = {k: round(float(v), 5) for k, v in r.results_dict.items()}
        names = r.names
        ap50_cls = r.box.ap50.tolist() if hasattr(r.box, "ap50") else []
        ap_cls = r.box.ap.tolist() if hasattr(r.box, "ap") else []
        per_class[run_name] = {
            names[i]: {"ap50": round(ap50_cls[i], 4), "ap50_95": round(ap_cls[i], 4)}
            for i in range(min(len(ap50_cls), len(ap_cls)))
        }
        meta = {}
        if (run_dir / "run_meta.json").is_file():
            meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        ts = meta.get("transfer") or {}
        ms_weights = [float(mod.out_conv.weight.detach().abs().mean().item()) for mod in model.model.modules() if mod.__class__.__name__ == "MSBlockLite"]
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
            "matched_pretrained_tensors": ts.get("matched_tensors", -1),
            "batch": meta.get("batch", args.batch),
            "train_min": meta.get("train_min", round(meta.get("wall_seconds", 0.0) / 60.0, 2) if meta else -1),
            "time_budget_stopped": "是" if meta.get("time_budget_stopped") else "否",
            "epochs_completed": meta.get("epochs_completed", -1),
            "ms_branch_weight_abs_mean": round(sum(ms_weights) / len(ms_weights), 6) if ms_weights else "-",
        }
        rows.append(row)
        print("  ", row, flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if rows:
        write_outputs(out, rows, per_class)
        print("\n" + (out / "summary.md").read_text(encoding="utf-8"), flush=True)
    else:
        print("No checkpoints evaluated.")


if __name__ == "__main__":
    main()
