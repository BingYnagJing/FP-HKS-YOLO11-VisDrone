# FP-HKS-YOLO11-VisDrone (English Summary)

> Full Chinese documentation with complete reproduction details: **[README.md](./README.md)**
>
> Trained model checkpoints (`best.pt`) and official init weights: **[Release v1.0.0](https://github.com/BingYnagJing/FP-HKS-YOLO11-VisDrone/releases/tag/v1.0.0)**

This repository contains the complete source code, experiment configurations, per-epoch training logs (`results.csv`), evaluation summaries, and analysis scripts for **FP-HKS (Function-Preserving Heterogeneous Kernel Selection)**, a lightweight structural module built on **YOLO11** for small-object detection on **VisDrone2019-DET**.

## Method Overview

Early ablations on VisDrone showed two pitfalls:
1. **Adding a P2 shallow detection head shifts layer indices and anchor counts** (8,400 → 33,600 anchors at 640/1280). Native pretrained transfer drops to ~50% of tensors, and P2 yields negative net mAP gains both at 640 (−0.18 pt mAP50-95) and 1280 (−0.79 pt).
2. **Custom prefix-remapping weight loaders (`smart_loader.py`)** claim ~94–95% parameter transfer, but misalign mismatched feature semantics, collapsing initial model quality to ~1/4 of baseline.

FP-HKS avoids topology changes entirely:
- **In-place C3k2 wrapping (`C3k2HKS`)**: keeps all original `C3k2` submodule names, layer indices `i`, and connectivity `f` unchanged. A parallel three-branch progressive multi-scale block (`MSBlockLite`, inspired by YOLO-MS) uses heterogeneous kernel sizes increasing with depth (`[3, 5, 7, 9]` at backbone layers `2, 4, 6, 8`).
- **Exact function-preserving initialization**: the MS branch ends with a **zero-initialized 1×1 convolution without BatchNorm**. At step 0, `y_new = y_C3k2 + 0 = y_C3k2` in both train and eval modes (`max_abs_diff = 0.0`, `499/499` baseline tensors bit-identical), while output-projection gradients are non-zero at the first backward pass.
- **Post-load injection**: `make_trainer_cls` subclasses Ultralytics' `DetectionTrainer.get_model` to inject wrappers **after** official weights are loaded. Native tensor transfer therefore matches baseline exactly (448/499 for YOLO11n, 493/499 for YOLO11s).

![Backbone wrap positions](./figures/fp_hks_backbone_wrap.png)

## Key Results (VisDrone2019-DET test-dev, 40 epochs, AdamW, seed=42)

| Protocol | Group | Structure | val mAP50 / mAP50-95 | test mAP50 / mAP50-95 | Δtest mAP50 / mAP50-95 (pt) | Params (M) | GFLOPs |
|---|---|---|---|---|---|---:|---:|
| 640 (batch 16) | `baseline` | YOLO11n | 0.3107 / 0.1810 | 0.2607 / 0.1465 | — | 2.59 | 6.45 |
| 640 (batch 16) | `hks_bb4` | YOLO11n + FP-HKS [3,5,7,9] | 0.3176 / 0.1849 | 0.2711 / 0.1521 | **+1.04 / +0.56** | 2.78 | 7.39 |
| 640 (batch 16) | `scale_s` | YOLO11s width scale | 0.3964 / 0.2382 | 0.3261 / 0.1908 | +6.54 / +4.44 | 9.43 | 21.56 |
| 640 (batch 16) | `s_hks_bb4` | YOLO11s + FP-HKS [3,5,7,9] | 0.4015 / 0.2417 | 0.3317 / 0.1923 | +7.10 / +4.58 | 10.13 | 25.16 |
| 1280 (batch 8) | `baseline` | YOLO11n | 0.4703 / 0.2940 | 0.3881 / 0.2293 | — | 2.59 | 25.79 |
| 1280 (batch 8) | `hks_bb4` | YOLO11n + FP-HKS [3,5,7,9] | 0.4776 / 0.2987 | 0.4001 / 0.2375 | **+1.20 / +0.82** | 2.78 | 29.57 |
| 1280 (batch 8) | `scale_s` | YOLO11s width scale | 0.5530 / 0.3493 | 0.4514 / 0.2720 | +6.33 / +4.27 | 9.43 | 86.25 |

FP-HKS exhibits positive resolution synergy (gain grows from +0.56/+0.82 pt at 640 to +1.20/+0.82 pt at 1280), increases recall across all four size buckets at 1280 (+510/+153/+82/+8 hits), and improves all 10 classes' AP50 at 640.

## Quick Start

```bash
pip install -r requirements.txt
python prepare_data.py          # locates/downloads VisDrone and writes datasets/visdrone_data.yaml

# Pure-CPU structural self-check (identity at init, topology & weights preserved)
python verify_package.py --data datasets/visdrone_data.yaml --runs baseline scale_s hks_bb4 hks_bb3

# Train a group (AdamW is fixed internally in train_experiment.py)
python train_experiment.py --experiment hks_bb4 --data datasets/visdrone_data.yaml \
  --imgsz 1280 --batch 8 --epochs 40 --project runs/my_1280 --name hks_bb4

# Regenerate all training curves from bundled results.csv files (CPU only)
python tools/plot_curves.py
```

Download `pretrained_best_weights.zip` from Release v1.0.0 and extract it into the repo root. **Always `import fp_hks` before `YOLO(...)`** so custom classes can be unpickled:

```python
import fp_hks  # required for unpickling C3k2HKS / MSBlockLite
from ultralytics import YOLO
model = YOLO("runs/fphks_1280/hks_bb4/weights/best.pt")
model.predict("your_image.jpg", imgsz=1280, save=True)
```

## Acknowledgements

Built on [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Multi-scale block design inspired by **YOLO-MS** (pure PyTorch re-implementation with lightweight channel compression and zero-init no-BN projection, no mmcv dependency). Dataset: [VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset).
