#!/usr/bin/env bash
# FP-HKS VisDrone2019-DET one-click cloud launcher (A10 24G).
#
# 默认不限时（MAX_HOURS=0，跑满 epochs；如需限时再设 MAX_HOURS=小时数）。
#
# 用法：
#   bash run_server.sh                                  # 默认 640 档（自动匹配 batch=16 的基线，免重跑）
#   IMGSZ=1280 bash run_server.sh                       # 1280 档（自动匹配 batch=8 的基线，结果写入 runs/fphks_1280）
#   RUNS="baseline scale_s hks_bb4" bash run_server.sh  # 只跑指定子集（已完成的组自动跳过）
#   TRAIN_BASELINE=1 bash run_server.sh                 # 强制从头训练 baseline
#   MAX_HOURS=1.75 bash run_server.sh                   # 可选：恢复 1.75 小时限时保护
set -euo pipefail
cd -- "$(dirname -- "$0")"
ROOT_DIR="$(pwd)"

# 所有 pip / matplotlib / HF 缓存放到 NAS 持久盘，重开实例不再重复下载或重建缓存
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/mnt/workspace/.pip_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT_DIR/.cache/matplotlib}"
export HF_HOME="${HF_HOME:-/mnt/workspace/.cache/hf}"
export PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$HF_HOME"

# 优先使用 NAS 上的持久虚拟环境（若已用 setup_persistent_env.sh 建好）
PERSIST_PY="/mnt/workspace/.venv_fphks/bin/python"
if [[ -z "${PYTHON:-}" && -x "$PERSIST_PY" ]] && "$PERSIST_PY" -c "import ultralytics" 2>/dev/null; then
  PY="$PERSIST_PY"
  echo "[env] 使用 NAS 持久虚拟环境: $PY"
else
  PY="${PYTHON:-python}"
fi
EPOCHS="${EPOCHS:-40}"
IMGSZ="${IMGSZ:-640}"
if [[ -z "${BATCH:-}" ]]; then
  if [[ "$IMGSZ" == "1280" ]]; then BATCH=8; else BATCH=16; fi
fi
WORKERS="${WORKERS:-8}"
PATIENCE="${PATIENCE:-15}"
MAX_HOURS="${MAX_HOURS:-0}"
SEED="${SEED:-42}"
RUNS="${RUNS:-baseline scale_s hks_bb4 s_hks_bb4 hks_bb3}"
PROJECT="${PROJECT:-runs/fphks_${IMGSZ}}"
DATA_YAML="$ROOT_DIR/datasets/visdrone_data.yaml"

echo "=== [0/6] Environment check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if ! $PY -c "import ultralytics; assert ultralytics.__version__=='8.3.225'" 2>/dev/null; then
  echo "Installing ultralytics==8.3.225 ..."
  $PY -m pip install "ultralytics==8.3.225" || $PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "ultralytics==8.3.225"
fi
$PY -c "import ultralytics, torch; print('ultralytics=', ultralytics.__version__, 'torch=', torch.__version__, 'cuda=', torch.cuda.is_available())"
mkdir -p weights
for W in yolo11n.pt yolo11s.pt; do
  if [[ ! -s "weights/$W" ]]; then
    echo "[weights] Downloading $W into weights/ ..."
    curl -fL --retry 3 -o "weights/$W" "https://github.com/ultralytics/assets/releases/download/v8.3.0/$W" || true
  fi
done
if [[ -f weights/yolo11n.pt ]]; then cp -f weights/yolo11n.pt ./yolo11n.pt; fi
echo "当前档位: IMGSZ=$IMGSZ, BATCH=$BATCH, EPOCHS=$EPOCHS, MAX_HOURS=$MAX_HOURS (0=不限时), PROJECT=$PROJECT, RUNS=$RUNS"

echo "=== [1/6] Prepare / reuse VisDrone2019-DET ==="
$PY -u prepare_data.py
test -f "$DATA_YAML"

echo "=== [2/6] CPU structural & initialization self-check ==="
$PY -u verify_package.py --data "$DATA_YAML" --runs baseline scale_s hks_bb4 hks_bb3 hks_neck s_hks_bb4

echo "=== [3/6] Zero-training initial-state probe (GPU) ==="
INIT_RUNS="$RUNS"
if [[ " $INIT_RUNS " != *" baseline "* ]]; then
  INIT_RUNS="baseline $INIT_RUNS"
fi
$PY -u initial_probe.py --data "$DATA_YAML" --runs $INIT_RUNS --imgsz "$IMGSZ" --device 0

echo "=== [4/6] Optional smoke (SKIP_SMOKE=1 by default) ==="
if [[ "${SKIP_SMOKE:-1}" != "1" ]]; then
  $PY -u train_experiment.py --experiment baseline --data "$DATA_YAML" \
      --project runs/smoke_fphks --name smoke --epochs 1 --batch "$BATCH" --imgsz "$IMGSZ" \
      --workers 2 --fraction 0.02 --exist-ok || true
fi

echo "=== [5/6] Sequential training + immediate evaluation/reporting (unlimited by default) ==="
EXTRA_FLAGS=""
if [[ "${TRAIN_BASELINE:-0}" == "1" ]]; then
  EXTRA_FLAGS="--train-baseline"
fi
$PY -u run_all_and_report.py \
  --project "$PROJECT" \
  --data "$DATA_YAML" \
  --runs $RUNS \
  --epochs "$EPOCHS" \
  --batch "$BATCH" \
  --imgsz "$IMGSZ" \
  --workers "$WORKERS" \
  --patience "$PATIENCE" \
  --max-hours "$MAX_HOURS" \
  --seed "$SEED" \
  $EXTRA_FLAGS

echo "=== [6/6] Done! ==="
ls -lh "$PROJECT/REPORT_RESULTS.md" || true
