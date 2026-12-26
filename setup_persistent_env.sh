#!/usr/bin/env bash
# 在 NAS 持久目录 (/mnt/workspace) 建立一次持久 Python 环境。
# 之后新开的 DSW 实例只要挂载同一个 /mnt/workspace，run_server.sh 会自动使用它，无需再 pip 下载！
set -euo pipefail

NAS_ROOT="${NAS_ROOT:-/mnt/workspace}"
VENV_DIR="$NAS_ROOT/.venv_fphks"
CACHE_DIR="$NAS_ROOT/.pip_cache"
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"

export PIP_CACHE_DIR="$CACHE_DIR"
export MPLCONFIGDIR="$SCRIPT_DIR/.cache/matplotlib"
export HF_HOME="$NAS_ROOT/.cache/hf"
mkdir -p "$CACHE_DIR" "$MPLCONFIGDIR" "$HF_HOME"

BASE_PY="$(command -v python)"
BASE_VER="$($BASE_PY -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

need_build=1
if [[ -x "$VENV_DIR/bin/python" ]]; then
    VENV_VER="$("$VENV_DIR/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo broken)"
    if [[ "$VENV_VER" == "$BASE_VER" ]]; then
        need_build=0
        echo "[env] 持久环境已存在且 Python 版本匹配 ($VENV_VER)，直接复用。"
    else
        echo "[env] 基础镜像 Python 版本变为 $BASE_VER (原 venv 为 $VENV_VER)，备份旧 venv 后用本地缓存重建。"
        mv "$VENV_DIR" "${VENV_DIR}.bak.$(date +%s)"
    fi
fi

if [[ "$need_build" -eq 1 ]]; then
    echo "[env] 在 NAS 创建虚拟环境 $VENV_DIR (复用系统 PyTorch，不重新下载 torch)..."
    "$BASE_PY" -m venv --system-site-packages "$VENV_DIR"
fi

VPY="$VENV_DIR/bin/python"
if ! "$VPY" -c "import ultralytics; assert ultralytics.__version__=='8.3.225'" 2>/dev/null; then
    echo "[env] 安装 ultralytics==8.3.225（优先使用 NAS 缓存 $CACHE_DIR 中的本地 wheel）..."
    "$VPY" -m pip install --prefer-binary "ultralytics==8.3.225" || \
    "$VPY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --prefer-binary "ultralytics==8.3.225"
fi

# 确保 matplotlib 字体缓存已生成一次并持久化在 NAS（随带包内 SimHei 离线可用）
LOCAL_FONT_PATH="$SCRIPT_DIR/fonts/simhei.ttf" "$VPY" - <<'PY'
import sys, pathlib, os
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
fp = pathlib.Path(os.environ["LOCAL_FONT_PATH"])
if fp.is_file():
    font_manager.fontManager.addfont(str(fp.resolve()))
    name = font_manager.FontProperties(fname=str(fp.resolve())).get_name()
    plt.rcParams["font.family"] = [name, "DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
fig = plt.figure(figsize=(3, 1))
fig.text(0.5, 0.5, "字体测试 OK", ha="center", va="center", fontsize=12)
fig.savefig("/tmp/_font_test_ok.png", dpi=50)
print("matplotlib 字体与缓存 OK, MPLCONFIGDIR =", __import__("os").environ.get("MPLCONFIGDIR"))
PY

"$VPY" -c "import ultralytics, torch; print('环境就绪: $VPY | ultralytics =', ultralytics.__version__, '| torch =', torch.__version__)"
echo "提示：以后新开的 DSW 实例（相同镜像/Python版本）直接运行 bash run_server.sh 即可，自动使用 $VPY。"
