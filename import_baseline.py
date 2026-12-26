"""Import an authentic A10-trained YOLO11n baseline (exact matching protocol) for 640 or 1280.

Bundles two real A10 runs by this project (ultralytics 8.3.225, VisDrone2019-DET, seed=42):
- imgsz=640,  batch=16 -> test mAP50 0.2607 / mAP50-95 0.1465 (train 34.25 min)
- imgsz=1280, batch=8  -> test mAP50 0.3881 / mAP50-95 0.2293 (train 103 min)

Import only happens when requested imgsz AND batch match the bundled run (so the baseline
comparison is strictly apples-to-apples). Otherwise caller falls back to training baseline.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent

BUNDLES = {
    (640, 16): ROOT / "bundled_baseline",
    (1280, 8): ROOT / "bundled_baseline_1280",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    key = (args.imgsz, args.batch)
    if key not in BUNDLES:
        raise SystemExit(f"No bundled baseline for (imgsz={args.imgsz}, batch={args.batch}); run with TRAIN_BASELINE=1 to train a fresh baseline.")
    bundle = BUNDLES[key]
    if not (bundle / 'weights' / 'best.pt').is_file() or not (bundle / 'args.yaml').is_file():
        print(f'[baseline] No bundled baseline weights under {bundle}; falling back to training baseline from scratch.', flush=True)
        raise SystemExit(1)

    dst = Path(args.project) / "baseline"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "done.flag").exists() and (dst / "weights" / "best.pt").exists() and not args.force:
        existing_args = yaml.safe_load((dst / "args.yaml").read_text(encoding="utf-8"))
        if int(existing_args.get("imgsz", -1)) != args.imgsz or int(existing_args.get("batch", -1)) != args.batch:
            raise SystemExit(f"Existing baseline in {dst} is imgsz={existing_args.get('imgsz')}/batch={existing_args.get('batch')}, NOT requested {args.imgsz}/{args.batch}. Use a separate --project directory (or runs/fphks_{args.imgsz}).")
        print(f"[baseline] already present in {dst}, skipping import.")
        return

    expected = dict(
        epochs=40, imgsz=args.imgsz, batch=args.batch, optimizer="AdamW", lr0=0.001, lrf=0.01,
        momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_bias_lr=0.001,
        nbs=64, close_mosaic=10, seed=42, cos_lr=True, patience=15, amp=True,
        deterministic=True, cache=False,
    )
    args_yaml = yaml.safe_load((bundle / "args.yaml").read_text(encoding="utf-8"))
    mismatches = {k: (args_yaml.get(k), v) for k, v in expected.items() if args_yaml.get(k) != v}
    if mismatches:
        raise SystemExit(f"Bundled baseline protocol mismatch: {mismatches}")

    (dst / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle / "weights" / "best.pt", dst / "weights" / "best.pt")
    for fn in ("results.csv", "args.yaml", "run_meta.json"):
        shutil.copy2(bundle / fn, dst / fn)

    meta = json.loads((dst / "run_meta.json").read_text(encoding="utf-8"))
    meta["train_min"] = round(meta.get("wall_seconds", 0.0) / 60.0, 2)
    meta["under_2h"] = meta.get("wall_seconds", 0.0) < 7200.0
    meta["epochs_completed"] = sum(1 for _ in csv.DictReader((dst / "results.csv").open(encoding="utf-8-sig")))
    meta["time_budget_stopped"] = False
    meta["imported_authentic_baseline"] = True
    meta["import_note"] = "Authentic A10 baseline trained with identical imgsz/batch/epochs/optimizer/seed protocol; weights and results.csv unchanged."
    (dst / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (dst / "done.flag").write_text("ok\n", encoding="utf-8")
    print(f"[baseline] Imported authentic imgsz={args.imgsz}/batch={args.batch} baseline -> {dst} (train_min={meta['train_min']})")


if __name__ == "__main__":
    main()
