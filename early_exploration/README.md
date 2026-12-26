# 早期探索源码说明（early_exploration/）

本目录包含早期对照探索与失败诊断阶段的完整源码与训练配置，以及 1280 协议下的 P2 历史参照代码。核心 FP-HKS 代码位于仓库根目录。

## 1. 目录内容

### `early_640/` —— 早期 640 协议代码（v1）
- `train_experiment.py`：早期 v1 训练入口，定义了 `baseline`、`p2_naive`、`p2_smart`、`p234_smart`、`p2_pro` 等实验组（本仓库副本移除了与本项目无关的 yolo26 外部路径分支，清理了旧项目注释；核心加载与训练逻辑与当时一致）。
- `smart_loader.py`：自写的权重前缀/层号映射加载器。它通过语义 `layer_map` 与 `head_scale_map` 把原三尺度检测头的权重按通道数或尺度强行映射到四尺度（P2/P3/P4/P5）或三尺度去 P5（P2/P3/P4）新模型上，实现 ~94–95% 的参数迁移率——但实验证明高迁移率并不等于高质量初始化（特征尺度语义错配导致初始 mAP 暴跌）。这正是后来设计 FP-HKS 函数保持原位包裹的直接动机。
- `custom_modules.py`：早期自定义模块集合及注册函数，包括 `DySample`（动态点采样上采样）、`ResCoordAtt`（残差门控 Coordinate Attention）、`ResCBAM`（残差门控 CBAM）、`BiFPN_Concat2`（加权快速归一化拼接）、`SPDConv`。
- `configs/`：7 份模型结构 yaml（`yolo11n-p2.yaml`、`yolo11n-p234.yaml`、`yolo11n-p2-pro.yaml`、`yolo11n-p2-bifpn.yaml`、`yolo11n-p2-dysample.yaml`、`yolo11n-p2-resca.yaml`、`yolo11n-p2-rescbam.yaml`）。
- `run_all_and_report.py`、`run_server.sh`、`evaluate_suite.py`、`analyze_size_buckets.py`、`verify_models.py`、`make_report_figures.py`：对应的早期队列总控、自检、评测、分档与出图脚本。
- `download_and_prepare_visdrone.py`、`prepare_visdrone.py`：早期数据下载与格式转换脚本（若 HuggingFace 直连较慢，可先设环境变量 `HF_ENDPOINT=https://hf-mirror.com`）。
- `diagnostics/`：加载器与分辨率诊断探针脚本（路径已改为相对目录，可独立运行），详见其中的 README。

### `early_1280/` —— 1280 协议早期代码（v2）
- 包含 `train_experiment.py`（实验为 `baseline`、`p2_naive`、`p2_bifpn`，默认 `imgsz=1280`、`batch=8`、`epochs=40`、`optimizer=AdamW`）、`configs/`、`custom_modules.py`、`run_all_and_report.py`、`evaluate_suite.py` 等。
- 其中正式有效结果已整理在根目录 `results/early_1280/`：`baseline@1280`（batch=8，test 0.3881/0.2293）和 `p2_naive@1280`（历史 OOM 降级参照，test 0.3814/0.2214）。`p2_bifpn@1280` 可选臂仅启动后即主动止损，未用于任何结论。

## 2. 复现命令与参数提醒（重要）

早期 v1 的 `train_experiment.py` 命令行默认值是通用默认（`--epochs 60 --optimizer SGD --patience 20`），`run_server.sh` 默认 `BATCH=32`。要复现早期 640 主对照协议（40 轮、AdamW、batch=16、patience=15、seed=42），请显式指定参数：

```bash
cd early_exploration/early_640

# 1) 准备数据（若图像已下载到 datasets/VisDrone 会自动跳过下载），生成 datasets/VisDrone/visdrone.yaml
# 可选：export HF_ENDPOINT=https://hf-mirror.com
python download_and_prepare_visdrone.py

# 2) 预训练权重：将 yolo11n.pt 放入本目录 weights/yolo11n.pt（或本目录根下）
mkdir -p weights
# 若没有本地权重文件，可运行 python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" 自动下载后移动到 weights/

# 3) 训练单组（把 --experiment 换成 p2_smart / p2_pro / p234_smart 即可跑其余组）
python train_experiment.py --experiment p2_naive \
  --data datasets/VisDrone/visdrone.yaml \
  --epochs 40 --imgsz 640 --batch 16 --optimizer AdamW --patience 15 --seed 42 --workers 8 \
  --project runs/repro_early_640 --name p2_naive

# 4) 或使用一键脚本（务必显式覆盖 BATCH=16，防止第 5 组默认拿 32）
BATCH=16 EPOCHS=40 OPT=AdamW bash run_server.sh
```

复现 1280 对照：

```bash
cd early_exploration/early_1280
# 准备 datasets/VisDrone/visdrone.yaml 后：
python train_experiment.py --experiment p2_naive \
  --data datasets/VisDrone/visdrone.yaml \
  --imgsz 1280 --batch 8 --epochs 40 --optimizer AdamW --patience 15 --seed 42 \
  --project runs/repro_vr1280 --name p2_naive
```

已训练好的早期 `best.pt` 可从 [Release v1.0.0](https://github.com/BingYnagJing/FP-HKS-YOLO11-VisDrone/releases/tag/v1.0.0) 下载 `early_exploration_best_weights.zip` 并**直接解压到仓库根目录**（解压后位于 `early_640/runs/visdrone/<组>/weights/best.pt` 与 `early_1280/runs/vr1280/<组>/weights/best.pt`）。在 `early_640/` 目录下运行离线评测：

```bash
python evaluate_suite.py --project runs/visdrone --data datasets/VisDrone/visdrone.yaml --split test \
  --runs baseline p2_naive p2_smart p2_pro p234_smart --imgsz 640 --batch 16 --out runs/early_recheck_test
```

（`early_640/evaluate_suite.py` 已调用 `register_custom_modules()`，能够正常反序列化含 `DySample` / `BiFPN_Concat2` 等自定义模块的 `p2_pro` 权重。）
