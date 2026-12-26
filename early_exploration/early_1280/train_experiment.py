"""Unified training entrypoint — VisDrone v2 (1280-resolution protocol).

Design rationale (all based on measured data, see docs/PLAN_V2_1280_2026-12-23.md):
- 640/40ep 四组消融证明：在 640 输入下模块（P2/注意力/上采样/BiFPN）无净收益；
  smart_loader 的"95% 迁移"反致 −3.9 pt（初始检测质量只有 baseline 的 1/4）。
- 同一 baseline 权重只把评测分辨率 640→1280 就 +5.6 pt mAP50-95（test）/ +6.2 pt（val）。
- 因此 v2 协议：**输入分辨率 1280 训练**（主提升来源）+ 结构只保留一个有正信号
  （640 下 P2 tiny 召回 +2.9 pt）的 P2 头，并且只用 Ultralytics 原生 `model.load()`
  的朴素加载（明确禁用 smart_loader）；BiFPN 仅作可选臂（初始严格等价 Concat）。

Experiments:
  baseline    : 原始 YOLO11n（COCO→10 类，Ultralytics 原生迁移），1280 训练
  p2_naive    : YOLO11n + P2(4 尺度) ，Ultralytics 原生 model.load 朴素加载
  p2_bifpn    : 同 p2_naive + BiFPN_Concat2 快速归一化融合（初始等价普通 Concat，仅 +12 参数）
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


YOLO11_CKPT = _find_ckpt("yolo11n.pt", str(ROOT / "weights" / "yolo11n.pt"))

EXPERIMENTS = {
    "baseline": {
        "kind": "yolo11_std",
        "model": YOLO11_CKPT,
    },
    "p2_naive": {
        "kind": "yolo11_naive",
        "yaml": ROOT / "configs" / "yolo11n-p2.yaml",
    },
    "p2_bifpn": {
        "kind": "yolo11_naive",
        "yaml": ROOT / "configs" / "yolo11n-p2-bifpn.yaml",
    },
}


def _naive_transfer_stats(yolo_model, ckpt_path: Path) -> dict:
    """Quantify what Ultralytics' own model.load() actually transferred (by name+shape)."""
    try:
        src = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["model"].float().state_dict()
        dst = yolo_model.model.state_dict()
        matched = [k for k, v in src.items() if k in dst and dst[k].shape == v.shape]
        tp = sum(dst[k].numel() for k in matched)
        tot = sum(v.numel() for v in dst.values() if v.is_floating_point())
        return {
            "transferred_tensors": len(matched),
            "total_tensors": len(dst),
            "transferred_params": int(tp),
            "total_params": int(tot),
            "param_ratio": round(tp / max(tot, 1), 4),
        }
    except Exception as e:  # never let bookkeeping kill a run
        return {"error": str(e)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--project", default=str(ROOT / "runs" / "vr1280"))
    p.add_argument("--name", default=None)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--optimizer", choices=["SGD", "AdamW"], default="AdamW")
    p.add_argument("--lr0", type=float, default=None)
    p.add_argument("--patience", type=int, default=15)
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
    else:
        # Modified architecture: Ultralytics-native naive load only (no smart_loader).
        model = YOLO(str(cfg["yaml"]))
        model.load(str(YOLO11_CKPT))
        transfer_stats = _naive_transfer_stats(model, YOLO11_CKPT)
        print(f"[naive_load] {transfer_stats}", flush=True)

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
        # plots=False: plot_results() imports scipy.ndimage which fails on numpy 2.2 + scipy 1.13
        # (would crash AFTER training with rc=1 and make the runner mark the run FAILED).
        plots=False,
        verbose=True,
    )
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
        "loader": "ultralytics_native_load" if cfg["kind"] == "yolo11_naive" else "pretrained_ckpt",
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
