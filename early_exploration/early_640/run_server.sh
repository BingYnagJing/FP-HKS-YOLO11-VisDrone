#!/usr/bin/env bash
# VisDrone2019-DET 一键实验（推荐的一次性方案：4+1 组，40 轮，AdamW）
# 用法：bash run_server.sh
# 只跑核心 3 组：RUNS="baseline p2_smart p2_naive" EPOCHS=30 bash run_server.sh
# 跳过冒烟：SKIP_SMOKE=1 bash run_server.sh
set -euo pipefail
cd -- "$(dirname -- "$0")"

PY="${PYTHON:-python}"
EPOCHS="${EPOCHS:-40}"
BATCH="${BATCH:-32}"
IMGSZ="${IMGSZ:-640}"
OPT="${OPT:-AdamW}"
WORKERS="${WORKERS:-8}"
PATIENCE="${PATIENCE:-15}"
RUNS="${RUNS:-baseline p2_smart p2_naive p2_pro p234_smart}"

# 1. 下载并转换 VisDrone2019-DET（已存在会自动跳过；首次约 5-15 分钟）
$PY -u download_and_prepare_visdrone.py

# 2. 预训练权重已随包附带 weights/yolo11n.pt；缺失才尝试下载
mkdir -p weights
if [[ ! -s weights/yolo11n.pt ]]; then
  $PY -c "from ultralytics import YOLO; YOLO('weights/yolo11n.pt')"
fi

# 3. 验证自定义模块与权重迁移率 + 1 轮快速冒烟（5% 数据）
$PY -u verify_models.py || true
if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  $PY -u train_experiment.py --experiment baseline --data datasets/VisDrone/visdrone.yaml \
      --project runs/smoke --name smoke --epochs 1 --batch "$BATCH" --imgsz "$IMGSZ" \
      --workers 0 --optimizer "$OPT" --fraction 0.05 --exist-ok
fi

# 4. 顺序训练（按优先级：跑完一组立刻评测/分档/出图/写报告，断线也有产出）
$PY -u run_all_and_report.py \
  --runs $RUNS \
  --epochs "$EPOCHS" \
  --batch "$BATCH" \
  --imgsz "$IMGSZ" \
  --optimizer "$OPT" \
  --workers "$WORKERS" \
  --patience "$PATIENCE"
