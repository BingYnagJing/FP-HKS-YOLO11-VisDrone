"""Single-run training entrypoint (same protocol across baseline and structural variants).

Key guarantees:
- Native Ultralytics `model.load()` via DetectionTrainer.get_model(cfg, weights=model.model):
  FP-HKS wraps C3k2 AFTER official weights are loaded, so layer indices, Detect head,
  PAN connectivity and anchor count (8,400 @640) never change.
- Exact same optimizer/schedule protocol as the project's proven VisDrone@640 baseline
  (40 ep, batch 16, AdamW lr0=1e-3, nbs=64, cos_lr, warmup_bias_lr=1e-3, close_mosaic=10, seed=42).
- Time limit OFF by default (`--max-hours 0`, runs all epochs to completion without stopping).
  If user explicitly passes `--max-hours > 0`, an `on_fit_epoch_end` callback stops cleanly AFTER
  saving best.pt/last.pt (never modifies `trainer.epochs` or cosine LR schedule horizon).
- Offline-safe AMP & pip checks (skips GitHub `yolo11n.pt` re-download in check_amp).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import ultralytics
import ultralytics.engine.trainer as trainer_mod
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from experiments import EXPERIMENTS, resolve_ckpt
from fp_hks import make_trainer_cls

# A10 AMP is already proven in this project's 13 prior runs; avoid GitHub download inside check_amp.
trainer_mod.check_amp = lambda model: True


def _disable_pip_check():
    try:
        import ultralytics.engine.model as eng_model
        eng_model.checks.check_pip_update_available = lambda *a, **k: False
    except Exception:
        pass


_disable_pip_check()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--data", required=True)
    p.add_argument("--project", default=str(ROOT / "runs" / "fphks"))
    p.add_argument("--name", default=None)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-hours", type=float, default=0.0, help="0 = no time limit (default); >0 sets a soft stop after current epoch")
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--lr0", type=float, default=1e-3)
    p.add_argument("--device", default="0")
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = EXPERIMENTS[args.experiment]
    run_name = args.name or args.experiment
    project_dir = Path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)
    run_dir = project_dir / run_name
    ckpt_path = resolve_ckpt(args.experiment)
    TrainerCls = make_trainer_cls(cfg["plan"])

    resume_path = run_dir / "weights" / "last.pt"
    if args.resume and resume_path.is_file():
        model = YOLO(str(resume_path))  # sets model.ckpt_path = last.pt so Ultralytics resumes from it
    else:
        model = YOLO(str(ckpt_path))

    ledger_path = run_dir / "time_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {
        "accum_wall_s": 0.0, "epoch_times_s": [], "time_budget_stopped": False,
    }
    runtime = {"transfer": {}, "ledger": ledger}
    last_tick = [time.time()]

    def save_ledger():
        run_dir.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    def on_train_start(trainer):
        # Count how many source pretrained tensors matched target model tensors in get_model
        try:
            src = model.ckpt["model"].float().state_dict() if isinstance(getattr(model, "ckpt", None), dict) else None
            if src is None:
                raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["model"].float().state_dict()
                src = raw
            dst = trainer.model.state_dict()
            matched_keys = [k for k, v in src.items() if k in dst and dst[k].shape == v.shape]
            tp = sum(dst[k].numel() for k in matched_keys)
            tot = sum(v.numel() for v in dst.values() if v.is_floating_point())
            runtime["transfer"] = {
                "matched_tensors": len(matched_keys),
                "target_tensors": len(dst),
                "source_tensors": len(src),
                "param_ratio": round(tp / max(tot, 1), 4),
            }
            print(f"[transfer] {runtime['transfer']}", flush=True)
        except Exception as e:
            runtime["transfer"] = {"error": str(e)}

    def on_fit_epoch_end(trainer):
        now = time.time()
        ledger["accum_wall_s"] += now - last_tick[0]
        last_tick[0] = now
        ledger["epoch_times_s"].append(round(float(getattr(trainer, "epoch_time", 0.0) or 0.0), 2))
        elapsed_min = ledger["accum_wall_s"] / 60.0
        save_ledger()
        max_min = args.max_hours * 60.0
        cap_str = f"{max_min:.1f}min" if max_min > 0 else "off(不限时)"
        print(f"[budget] {run_name} epoch {trainer.epoch + 1}/{trainer.epochs} epoch_time={trainer.epoch_time:.1f}s accum_wall={elapsed_min:.1f}min (cap {cap_str})", flush=True)
        if max_min > 0 and elapsed_min >= max_min and not trainer.stop:
            ledger["time_budget_stopped"] = True
            save_ledger()
            trainer.stop = True
            print(f"[budget] Reached {max_min:.1f} min cap -> stop after saving this epoch, then final val.", flush=True)

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    print(f"=== TRAIN {args.experiment} ({run_name}) ===", flush=True)
    print(f"cfg={cfg['desc']} plan={cfg['plan']}", flush=True)
    print(f"ultralytics={ultralytics.__version__} torch={torch.__version__} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    model.train(
        trainer=TrainerCls,
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=64,
        workers=args.workers,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.001,
        cos_lr=True,
        close_mosaic=10,
        amp=True,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        fraction=args.fraction,
        cache=False,
        device=args.device,
        project=str(project_dir.resolve()),
        name=run_name,
        exist_ok=True,
        resume=bool(args.resume and resume_path.is_file()),
        plots=False,
        verbose=True,
    )
    # Add remaining wall time since last completed epoch (final val, etc.)
    ledger["accum_wall_s"] += time.time() - last_tick[0]
    last_tick[0] = time.time()
    save_ledger()
    wall_seconds = float(ledger["accum_wall_s"])

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    rcsv = run_dir / "results.csv"
    if not best_pt.is_file():
        raise RuntimeError(f"Training finished without best.pt: {best_pt}")

    params_n = int(sum(p.numel() for p in model.model.parameters()))
    try:
        gflops = round(float(get_flops(model.model, imgsz=args.imgsz)), 3)
    except Exception:
        gflops = None

    meta = {
        "experiment": args.experiment,
        "run_name": run_name,
        "desc": cfg["desc"],
        "plan": cfg["plan"],
        "family": cfg["family"],
        "tag": cfg["tag"],
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params": params_n,
        "params_M": round(params_n / 1e6, 3),
        "GFLOPs_train": gflops,
        "transfer": runtime["transfer"],
        "loader": "ultralytics_native_get_model_then_inplace_wrap",
        "data": str(Path(args.data).resolve()),
        "epochs_planned": args.epochs,
        "epochs_completed": len(ledger["epoch_times_s"]),
        "epoch_times_s": ledger["epoch_times_s"],
        "time_budget_stopped": ledger["time_budget_stopped"],
        "wall_seconds": round(wall_seconds, 2),
        "train_min": round(wall_seconds / 60.0, 2),
        "under_2h": wall_seconds < 7200.0,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "seed": args.seed,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "done.flag").write_text("ok\n", encoding="utf-8")
    print(f"=== DONE {run_name}: train_min={meta['train_min']} under_2h={meta['under_2h']} ===", flush=True)


if __name__ == "__main__":
    main()
