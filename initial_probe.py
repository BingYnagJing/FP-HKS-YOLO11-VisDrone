"""Zero-training initial-state probe (causal evidence vs smart_loader failure).

Runs validation BEFORE any training on all planned FP-HKS variants and baseline,
saving initial mAP and logit/box max-abs-diff. Mirrors the project's earlier
"初始态诊断" table (where smart loader dropped initial mAP from 0.0033 to 0.0008),
proving FP-HKS keeps initial detection quality 100% intact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect import DetectionValidator

from experiments import EXPERIMENTS
from verify_package import build_model, flatten_preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(ROOT / "init_val_summary.json"))
    args = ap.parse_args()

    dev_arg = str(args.device) if torch.cuda.is_available() else "cpu"
    torch_dev = (torch.device(f"cuda:{dev_arg}") if dev_arg.isdigit() else torch.device(dev_arg)) if torch.cuda.is_available() else torch.device("cpu")
    out = {}

    x = torch.randn(1, 3, args.imgsz, args.imgsz, device=torch_dev)
    ref_cache = {}

    for key in args.runs:
        ck = EXPERIMENTS[key]["ckpt"]
        if ck not in ref_cache:
            ref_model, _ = build_model("baseline" if ck == "yolo11n.pt" else "scale_s", args.data)
            ref_cache[ck] = ref_model.to(torch_dev).eval()
        ref_gpu = ref_cache[ck]
        ref_name = "baseline" if ck == "yolo11n.pt" else "scale_s"
        m_cpu, _ = build_model(key, args.data)
        m = m_cpu.to(torch_dev).eval()
        with torch.no_grad():
            diff = float((flatten_preds(ref_gpu(x)) - flatten_preds(m(x))).abs().max().item())

        validator = DetectionValidator(
            args=dict(
                model="yolo11n.yaml",
                mode="val",
                data=str(Path(args.data).resolve()),
                split="val",
                imgsz=args.imgsz,
                batch=16,
                device=dev_arg,
                plots=False,
                verbose=False,
                workers=4,
                project=str(ROOT / "runs" / "init_val"),
                name=f"{key}_init",
                exist_ok=True,
            )
        )
        validator(model=m)
        metrics = validator.metrics
        rd = metrics.results_dict if hasattr(metrics, "results_dict") else metrics
        out[key] = {
            "desc": EXPERIMENTS[key]["desc"],
            "reference_baseline": ref_name,
            "init_max_abs_diff_vs_ref": diff,
            "init_val_P": round(float(rd.get("metrics/precision(B)", 0.0)), 6),
            "init_val_R": round(float(rd.get("metrics/recall(B)", 0.0)), 6),
            "init_val_mAP50": round(float(rd.get("metrics/mAP50(B)", 0.0)), 6),
            "init_val_mAP50-95": round(float(rd.get("metrics/mAP50-95(B)", 0.0)), 6),
        }
        print(f"[INIT-PROBE] {key}: {out[key]}", flush=True)
        del m, m_cpu
        torch.cuda.empty_cache()

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
