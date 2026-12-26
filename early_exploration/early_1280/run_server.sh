#!/usr/bin/env bash
# VisDrone2019-DET v2（1280 协议）一键实验
# 用法：bash run_server.sh
#   只跑基础组：RUNS="baseline" bash run_server.sh          （A10 约 2.5-3h）
#   只跑 P2 对照：RUNS="p2_naive" bash run_server.sh
#   跳过冒烟：SKIP_SMOKE=1 bash run_server.sh
#   显存不足自动降 batch（run_all_and_report 内置 OOM 重试），也可手动 BATCH=6
set -euo pipefail
cd -- "$(dirname -- "$0")"

PY="${PYTHON:-python}"
EPOCHS="${EPOCHS:-40}"
BATCH="${BATCH:-8}"
IMGSZ="${IMGSZ:-1280}"
OPT="${OPT:-AdamW}"
WORKERS="${WORKERS:-8}"
PATIENCE="${PATIENCE:-15}"
RUNS="${RUNS:-baseline p2_naive p2_bifpn}"

# 1. 下载并转换 VisDrone2019-DET（已存在会自动跳过，并重写本机绝对路径 yaml）
$PY -u download_and_prepare_visdrone.py

# 2. 预训练权重已随包附带 weights/yolo11n.pt；缺失才尝试下载
mkdir -p weights
if [[ ! -s weights/yolo11n.pt ]]; then
  $PY -c "from ultralytics import YOLO; YOLO('weights/yolo11n.pt')"
fi

# 3. 校验自定义模块/加载/1280 前向
$PY -u verify_models.py

# 4. 1 轮 5% 数据冒烟（1280 输入，约 2 分钟；SKIP_SMOKE=1 跳过）
if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  $PY -u train_experiment.py --experiment baseline --data datasets/VisDrone/visdrone.yaml \
      --project runs/smoke_v2 --name smoke --epochs 1 --batch "$BATCH" --imgsz "$IMGSZ" \
      --workers 0 --optimizer "$OPT" --fraction 0.05 --exist-ok
fi

# 5. 顺序训练（按优先级：每组跑完立刻评测/分档/出图/写 REPORT_RESULTS.md；断线可重跑续）
$PY -u run_all_and_report.py \
  --runs $RUNS \
  --epochs "$EPOCHS" \
  --batch "$BATCH" \
  --imgsz "$IMGSZ" \
  --optimizer "$OPT" \
  --workers "$WORKERS" \
  --patience "$PATIENCE"
