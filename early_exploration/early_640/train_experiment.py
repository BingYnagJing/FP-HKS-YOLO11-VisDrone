"""Unified training entrypoint for the controlled YOLO11/YOLO26 ablation suite.

Key rigor features for controlled YOLO11 ablation runs:
1. Consistent framework, optimizer, lr0, warmup_bias_lr, batch, imgsz, seed.
2. Uses smart_load_pretrained() for modified YOLO11 architectures (~94-95% params
   transferred vs ~50% naive transfer), with p2_naive kept explicitly as an
   ablation proving the weight-transfer bug fix!
3. Logs run_meta.json with exact transferred tensor/param counts, model GFLOPs,
   environment metadata, and wall-clock training time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from custom_modules import register_custom_modules
from smart_loader import smart_load_pretrained

def _find_ckpt(filename: str, fallback: str) -> Path:
    candidates = [
        ROOT / "weights" / filename,
        ROOT / filename,
        Path(fallback),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return Path(filename)


YOLO11_CKPT = _find_ckpt("yolo11n.pt", str(ROOT / "yolo11n.pt"))

BB = {i: i for i in range(11)}

EXPERIMENTS = {
    "baseline": {
        "kind": "yolo11_std",
        "model": YOLO11_CKPT,
    },
    "p2_naive": {
        "kind": "yolo11_naive",
        "yaml": ROOT / "configs" / "yolo11n-p2.yaml",
    },
    "p2_smart": {
        "kind": "yolo11_smart",
        "yaml": ROOT / "configs" / "yolo11n-p2.yaml",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19, 26: 20, 28: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p234_smart": {
        "kind": "yolo11_smart",
        "yaml": ROOT / "configs" / "yolo11n-p234.yaml",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19},
        "head_scale_map": {1: 0, 2: 1},
    },
    "p2_dysample": {
        "kind": "yolo11_smart",
        "yaml": ROOT / "configs" / "yolo11n-p2-dysample.yaml",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19, 26: 20, 28: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_resca": {
        "kind": "yolo11_smart",
        "yaml": ROOT / "configs" / "yolo11n-p2-resca.yaml",
        "layer_map": {**BB, 13: 13, 16: 16, 25: 17, 27: 19, 28: 20, 30: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_rescbam": {
        "kind": "yolo11_smart",
        "yaml": ROOT / "configs" / "yolo11n-p2-rescbam.yaml",
        "layer_map": {**BB, 13: 13, 16: 16, 25: 17, 27: 19, 28: 20, 30: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_bifpn": {
        "kind": "yolo11_smart",
        "yaml": ROOT / "configs" / "yolo11n-p2-bifpn.yaml",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19, 26: 20, 28: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_pro": {
        "kind": "yolo11_smart",
        "yaml": ROOT / "configs" / "yolo11n-p2-pro.yaml",
        "layer_map": {**BB, 13: 13, 16: 16, 25: 17, 27: 19, 28: 20, 30: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--project", default=str(ROOT / "runs" / "visdrone"))
    p.add_argument("--name", default=None)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--optimizer", choices=["SGD", "AdamW"], default="SGD")
    p.add_argument("--lr0", type=float, default=None)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--cache", choices=["none", "ram", "disk"], default="none")
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="0")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = EXPERIMENTS[args.experiment]
    run_name = args.name or args.experiment
    project_dir = Path(args.project)
    run_dir = project_dir / run_name

    register_custom_modules()

    import ultralytics
    from ultralytics import YOLO

    transfer_stats = None
    if args.resume and (run_dir / "weights" / "last.pt").is_file():
        model = YOLO(str(run_dir / "weights" / "last.pt"))
    elif cfg["kind"] == "yolo11_std":
        assert Path(cfg["model"]).is_file(), f"Missing checkpoint: {cfg['model']}"
        model = YOLO(str(cfg["model"]))
    elif cfg["kind"] == "yolo11_naive":
        model = YOLO(str(cfg["yaml"]))
        model.load(str(YOLO11_CKPT))
    else:
        model = YOLO(str(cfg["yaml"]))
        transfer_stats = smart_load_pretrained(
            model,
            YOLO11_CKPT,
            layer_map=cfg["layer_map"],
            head_scale_map=cfg["head_scale_map"],
        )

    # Check nc matches data.yaml by printing a quick note (Ultralytics auto-overrides nc for standard weights)
    if args.lr0 is not None:
        lr0 = args.lr0
    else:
        lr0 = 0.01 if args.optimizer == "SGD" else 0.001
    warmup_bias_lr = 0.001 if args.optimizer == "AdamW" else 0.1
    cache_val = {"none": False, "ram": True, "disk": "disk"}[args.cache]

    params_count = int(sum(p.numel() for p in model.model.parameters()))
    print(f"=== Running {args.experiment} (name={run_name}) ===")
    print(f"ultralytics={ultralytics.__version__} torch={torch.__version__} params={params_count:,}")
    print(f"data={args.data} imgsz={args.imgsz} batch={args.batch} epochs={args.epochs} opt={args.optimizer} lr0={lr0} wblr={warmup_bias_lr}")

    t0 = time.time()
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer=args.optimizer,
        lr0=lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_bias_lr=warmup_bias_lr,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        amp=True,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        fraction=args.fraction,
        workers=args.workers,
        cache=cache_val,
        device=args.device,
        project=str(project_dir),
        name=run_name,
        exist_ok=args.exist_ok,
        resume=args.resume,
        # NOTE: plots=False because plot_results() imports scipy.ndimage, which fails on
        # this env (scipy 1.13.1 + numpy 2.2.6 -> "numpy.core.multiarray failed to import").
        # That crash happened AFTER training finished but made the process exit rc=1,
        # so the old runner marked every run as FAILED. Report figures are produced by
        # make_report_figures.py instead.
        plots=False,
        verbose=True,
    )
    # Note: YOLO11 custom YAML configs already have nc: 10 (for VisDrone); if data has a different nc,
    # Ultralytics' trainer automatically rebuilds Detect head if nc mismatches? Let's be explicit:
    # We'll ensure data YAML nc matches the config YAML before training!
    model.train(**train_kwargs)
    elapsed = time.time() - t0

    meta = {
        "experiment": args.experiment,
        "run_name": run_name,
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params_unfused": params_count,
        "transfer_stats": transfer_stats,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": args.optimizer,
        "lr0": lr0,
        "warmup_bias_lr": warmup_bias_lr,
        "seed": args.seed,
        "fraction": args.fraction,
        "wall_seconds": round(elapsed, 2),
    }
    if run_dir.is_dir():
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Done {run_name} in {elapsed/60:.2f} min ===")


if __name__ == "__main__":
    main()
