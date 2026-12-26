# FP-HKS-YOLO11-VisDrone

基于 **YOLO11** 的无人机航拍小目标检测改进研究与完整实证工程：提出并实现 **FP-HKS（Function-Preserving Heterogeneous Kernel Selection，函数保持异构核选择残差模块）**，在 **VisDrone2019-DET**（10 类）上系统完成了早期失败诊断、结构设计与函数保持机制验证、640/1280 双分辨率协议对照、正交消融与多维评测。

[English README](./README_EN.md) ｜ [训练权重下载（Release v1.0.0）](https://github.com/BingYnagJing/FP-HKS-YOLO11-VisDrone/releases/tag/v1.0.0) ｜ [训练结果数据与字段口径详细说明](./results/README.md)

> 仓库内容：全部源码、训练与评测结果数据、训练好的模型权重（通过 Release 公开）以及说明文档。VisDrone 原始图片数据集可通过脚本一键下载转换。

---

## 1. 核心结论速览

- **输入分辨率是小目标检测的首要瓶颈**：同一基线权重仅从 640 提升到 1280 推理，test-dev mAP50-95 即从 **14.65% → 22.93%**（零训练）。在 93% 真值框边长不足 32 px 的数据集上，盲目叠加检测头或模块往往得不偿失。
- **外挂 P2 浅层检测头为“负协同”**：640 下 P2 四头仅带来微小边际变化（mAP50-95 −0.18 pt），到 1280 下净跌扩大到 **−0.79 pt**（mAP50 −0.67 pt，GFLOPs 增加约 61%）；它虽多捞了 16 px 以下的 tiny 目标，却在 small/medium/large 三档损失更多命中框并拉低整体精度。
- **自写权重前缀映射加载器（smart loader）损害训练起点**：虽然宣称参数迁移率达 94%–95%，但因把语义已改变的颈部特征强行对齐，模型零训练初始 mAP 跌到基线的约 1/4，训练后 5 组中有 3 组 test mAP50-95 跌至约 0.108（基线 0.1465）。
- **FP-HKS 在原生迁移、拓扑不变的前提下取得跨分辨率稳定正增益**：
  - 骨干层 2/4/6/8 原位包裹 `C3k2HKS`（核尺寸 `[3, 5, 7, 9]`），第 0 步与基线严格恒等（初始前向最大误差 **0.0**，原基线张量 **499/499** 逐位一致）；
  - 仅增加 **7.1% 参数量、14.7% GFLOPs**（640：6.45→7.39 G；1280：25.79→29.57 G）；
  - `hks_bb4` 相对同主干 `baseline` 的 test mAP50 / mAP50-95 增量：**640 下 +1.04 / +0.56 pt → 1280 下扩大到 +1.20 / +0.82 pt**（正分辨率协同）；
  - 640 下十类 AP50 **10/10 全涨**；1280 下四个尺寸档召回**四档全涨**（命中框 +510/+153/+82/+8），且 Precision 与 Recall 双升；
  - 与主干容量扩展正交：`s_hks_bb4` 相对 `scale_s` 在 640 下的 4 项 mAP 指标依然全部为正。
- **容量扩展与分辨率叠加的最终成绩**：`scale_s`（YOLO11s 宽度扩展，width_multiple 0.25→0.50，深度不变）在 1280 下取得 **test mAP50 = 0.4514、mAP50-95 = 0.2720**，相比最初的 640 基线（0.2607 / 0.1465）累计提升 **+19.07 / +12.55 pt**。在仅 40 轮 AdamW 预算下，`scale_s@1280` 已超过公开标准配方（SGD、上限 100 轮）的同族 YOLO11s 参考值 1.50 / 1.32 pt（口径差异见第 3 节）。

![FP-HKS 在 YOLO11n 骨干中的原位包裹位置](./figures/fp_hks_backbone_wrap.png)

---

## 2. FP-HKS 方法原理

### 2.1 为什么不插新检测头，而是“原位包裹”？

在颈部新增 P2 分支会改变层序号、特征连接 `from` 与检测头尺度数，使 Ultralytics 原生 `model.load` 的张量匹配率大幅下降（实测 YOLO11n-P2 原生只匹配 297/593 个张量），未匹配的 PAN/Detect 层被随机初始化；用自写脚本按前缀硬映射把参数“塞回去”，又会把通道/尺度语义不一致的特征错误拼接。FP-HKS 的思路是：**不改变任何层索引、通道维度、步长与检测头结构，直接在已有骨干 `C3k2` 模块外面套一层并联多尺度残差分支**，让网络自己在训练中学习“在基线特征上该修正什么”。

### 2.2 模块组成（对应代码 `fp_hks.py`）

- `MSBlockLite`：参考 YOLO-MS 的 XS 型三分支渐进多尺度块。输入经 `in_conv`（1×1）投影后分为三路：
  - 分支 0：`Identity` 直通（保留原始特征）；
  - 分支 1：深度卷积 `DW k×k` + 逐点卷积 `PW 1×1`；
  - 分支 2：在分支 1 输出的基础上级联 `DW k×k` + `PW 1×1`（`start_branch_id=2` 对应作者 XS 配置）；
  - 三路拼接后经输出投影 `out_conv` 回到原通道数。
- `C3k2HKS`：继承 `C3k2` 并原位替换原 Sequential 中对应位置的模块。所有原有子模块引用、`state_dict` 键名、`i` / `f`（层号与拓扑来源）完全保留，仅新增 `self.ms_block` 属性。前向为：
  `y_new = y_C3k2 + ms_block(y_C3k2)`。
- **零初始化、无 BN 输出投影（函数保持的关键）**：`out_conv` 是 `kernel_size=1` 的普通 `nn.Conv2d`，其 `weight` 和 `bias` 在构建时全部初始化为 **0**，且**故意不在其后接 BatchNorm**。因此无论 train 还是 eval 模式，第 0 步恒有 `ms_block(y) = 0`，即 `y_new = y_C3k2`（精确等价，不是近似等价）。如果投影后接 BN，初始零权重下方差统计与缩放会改变梯度行为，这正是这里刻意去掉 BN 的原因。训练第一步时，`out_conv.weight` 的梯度非零，分支即可从 0 开始学习残差修正。

![FP-HKS 支路与信号流向](./figures/fp_hks_branch_structure.png)

### 2.3 注入时机（为什么原生迁移率一点不掉）

`fp_hks.py` 中的 `make_trainer_cls(plan)` 构造了一个 `DetectionTrainer` 子类，重写其 `get_model(cfg, weights)`：**先调用父类完成官方预训练权重的加载，再执行 `inject_hks(model, plan)` 原位替换模块**。
这样保证了：
1. 骨干层号 0–23、`Detect` 索引、PAN 连接、预测 anchor 数（640 下 8,400）与基线 100% 一致；
2. 原生 `model.load` 迁移张量数与基线完全相同（YOLO11n 为 `448/499`，YOLO11s 为 `493/499`；未匹配的仅为 COCO 80 类改 VisDrone 10 类后维度不同的分类预测头）；
3. `torch.load` 反序列化 `best.pt` 时只要提前 `import fp_hks` 即可正常加载（`evaluate_suite.py` 等脚本已内置该导入）。

---

## 3. 主要实验结果（test-dev 实测）

**统一协议**：Ultralytics `8.3.225`；NVIDIA A10 24GB；训练 40 轮、AdamW（`lr0=1e-3, lrf=0.01, weight_decay=5e-4, warmup_bias_lr=1e-3, nbs=64`）、`cos_lr=True`、`close_mosaic=10`、`patience=15`、`seed=42`、`deterministic=True`、AMP 开启。精度为训练结束后用各组 `best.pt` 在本地离线复测 val / test-dev 的结果（`evaluate_suite.py`，非 VisDrone 官方服务器提交口径）。

### 3.1 FP-HKS 640 协议（全部严格 batch=16，满 40 轮，best 均出现在第 38 轮）

| 实验组 | batch | val mAP50 / mAP50-95 | test mAP50 / mAP50-95 | Δtest mAP50 / mAP50-95 (pt) | 参数量 (M) | GFLOPs | 训练耗时 (min) |
|---|---|---|---|---|---|---|---|
| `baseline` | 16 | 0.3107 / 0.1810 | 0.2607 / 0.1465 | — | 2.59 | 6.45 | 34.25 |
| `hks_bb3` | 16 | 0.3145 / 0.1829 | 0.2643 / 0.1490 | +0.35 / +0.25 | 2.77 | 7.01 | 33.17 |
| `hks_bb4` | 16 | 0.3176 / 0.1849 | 0.2711 / 0.1521 | +1.04 / +0.56 | 2.78 | 7.39 | 35.69 |
| `scale_s` | 16 | 0.3964 / 0.2382 | 0.3261 / 0.1908 | +6.54 / +4.44 | 9.43 | 21.56 | 39.53 |
| `s_hks_bb4` | 16 | 0.4015 / 0.2417 | 0.3317 / 0.1923 | +7.10 / +4.58 | 10.13 | 25.16 | 47.85 |

逐类 AP50 / AP50-95 增量、P-R 曲线等见 [`results/fphks_640/REPORT_RESULTS.md`](./results/fphks_640/REPORT_RESULTS.md) 与 [`results/fphks_640/test_summary.json`](./results/fphks_640/test_summary.json)。

![640 下分类别 AP50 增量](./figures/perclass_ap_640.png)

### 3.2 FP-HKS 1280 协议（三组正式组全部严格 batch=8、无 OOM 降级）

| 实验组 | batch | val mAP50 / mAP50-95 | test mAP50 / mAP50-95 | Δtest mAP50 / mAP50-95 (pt) | 参数量 (M) | GFLOPs | 训练耗时 (min) |
|---|---|---|---|---|---|---|---|
| `baseline` | 8 | 0.4703 / 0.2940 | 0.3881 / 0.2293 | — | 2.59 | 25.79 | 103.02 |
| `hks_bb4` | 8 | 0.4776 / 0.2987 | 0.4001 / 0.2375 | +1.20 / +0.82 | 2.78 | 29.57 | 123.92 |
| `scale_s` | 8 | 0.5530 / 0.3493 | 0.4514 / 0.2720 | +6.33 / +4.27 | 9.43 | 86.25 | 152.15 |

> 1280 表中另有早期 `p2_naive@1280` 历史参照组（test mAP50 / mAP50-95 = 0.3814 / 0.2214，曾因显存不足经历 batch 8→4→2 降级与恢复，训练总耗时 236.18 min），其指标与 `size_buckets_test.json` 均完整保存在 [`results/early_1280/`](./results/early_1280/)，仅作历史对照，不与严格 batch=8 的正式组混为同条件结论。

![跨分辨率模块净效应对比](./figures/cross_resolution_effect.png)

### 3.3 尺寸分档召回与定性预测对比

在 1280 输入、conf=0.25 / IoU=0.5 下统计 test-dev 真值框命中情况（阈值按 1280 尺度计算）：
- `p2_naive`：tiny 档 +3.86 pt（+1174 框），但 small / medium / large 分别 −1.18 / −1.58 / −0.84 pt，整体 P −1.83 pt——典型“低置信误检换浅层召回”。
- `hks_bb4`：tiny / small / medium / large **四档全部正增长**（+1.68/+0.64/+0.43/+0.47 pt，命中框 +510/+153/+82/+8）。
- `scale_s`：四档大幅提升（+7.43/+6.39/+2.63/+1.61 pt）。

下图为 1280 下 `baseline`、`hks_bb4`、`scale_s` 三组在四档上的绝对召回率对比（P2 的逐档数值见 `results/early_1280/size_buckets_test.json`）：

![1280 输入下三组模型四档目标召回率对比](./figures/size_buckets_1280.png)

下图对比同一局部放大区域在 1280 下四组模型的真实预测（标签为类别与置信度）：`(a) baseline`（区域内 16 框）、`(b) P2`（21 框，背景空地上出现低置信摩托误检）、`(c) FP-HKS`（17 框，误检更克制且细小行人覆盖更完整）、`(d) scale_s`（19 框，召回最高）。左下方大框对应一辆三轮车被跨类标为摩托/三轮重叠候选，属于数据本身密集重叠目标带来的现象，并非空框误检。

![局部区域预测对比](./figures/prediction_comparison.png)

### 3.4 早期探索组 640 结果

| 实验组 | 加载方式 | batch | val mAP50 / mAP50-95 | test mAP50 / mAP50-95 | Δtest mAP50 / mAP50-95 (pt) | 参数量 (M) | GFLOPs | 训练耗时 (min) |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 原生 load | 16 | 0.3107 / 0.1809 | 0.2607 / 0.1464 | — | 2.59 | 6.45 | 34.25 |
| `p2_naive` | 原生 load | 16 | 0.3111 / 0.1805 | 0.2628 / 0.1447 | +0.20 / -0.18 | 2.67 | 10.41 | 62.45 |
| `p2_smart` | smart_loader | 16 | 0.2478 / 0.1403 | 0.1948 / 0.1080 | -6.59 / -3.85 | 2.67 | 10.41 | 62.44 |
| `p2_pro` | smart_loader | 16 | 0.2513 / 0.1423 | 0.1942 / 0.1061 | -6.65 / -4.03 | 2.70 | 10.51 | 69.26 |
| `p234_smart` | smart_loader | 32 | 0.2497 / 0.1423 | 0.1975 / 0.1080 | -6.33 / -3.85 | 1.94 | 9.82 | 95.63 |

- 加载方式：`baseline` 与 `p2_naive` 使用 Ultralytics 原生 `model.load`；`p2_smart`、`p2_pro`、`p234_smart` 使用自写 `smart_loader.py`（对应配置见 `early_exploration/early_640/configs/`）。
- `p234_smart` 去掉了 P5 头（P2/P3/P4 三尺度），该组最终复跑段 `batch=32`（原因见下方折叠说明），其余 4 组均为 `batch=16`。
- 训练前初始探针（640）：`baseline` 初始 mAP50/mAP50-95 = `0.0033/0.0021`，`p2_naive` = `0.0/0.0`，`p2_smart` = `0.0008/0.0003`。尽管 `p2_naive` 初始 mAP 为 0，首轮 box_loss 仅 3.07，40 轮后能追回到 0.1447；而 smart 三组初始检测质量极差、首轮 box_loss 达 3.72–3.97，最终停在 0.108 左右。这说明问题不在“模块名字”，而在**权重初始化语义与特征匹配是否正确**。

### 3.5 与公开标准训练配方参考值的对比

下表对照公开基准 **DetectionBench**（1280px、SGD、上限 100 轮、早停约 63 轮、test 集、10 类）的同族模型参考指标，以及本文 40 轮 AdamW 的结果：

| 模型 / 方案 | 训练配方 | 参数量 (M) | test mAP50 (%) | test mAP50-95 (%) |
|---|---|---:|---:|---:|
| 公开参考 YOLO11n | DetectionBench，SGD，上限 100ep | 2.59 | 39.52 | 23.00 |
| 本文 baseline@1280 | AdamW，40ep，batch 8 | 2.59 | 38.81 | 22.93 |
| 本文 hks_bb4@1280 | AdamW，40ep，batch 8 | 2.78 | 40.01 | 23.75 |
| 公开参考 YOLO11s | DetectionBench，SGD，上限 100ep | 9.43 | 43.64 | 25.88 |
| 本文 scale_s@1280 | AdamW，40ep，batch 8 | 9.43 | **45.14** | **27.20** |
| 公开参考 YOLO11m | DetectionBench，SGD，上限 100ep | 20.1 | 48.03 | 28.56 |

**口径说明**：本文仅训练 40 轮（基线仅比公开参考少 23 轮预算的概念反向——即公开配方轮数约为本文 1.6 倍），优化器与日程不同，属于跨配方横向参照而非严格单变量对比。在均为**整图单次推理（未使用 SAHI 切块放大）**的前提下，本文 40 轮基线已达到公开 YOLO11n 参考值的约 99%，40 轮 `scale_s` 超过公开 YOLO11s 参考值 1.50 / 1.32 pt；与更大容量 YOLO11m 的差距主要来自模型规模与训练预算。公开整图第一梯队模型或切块+VLM 范式得分更高，不在本表轻量基线对比范围内。

---

## 4. 训练曲线与官方逐轮记录

下图由本仓库 `results/` 中的真实 `results.csv` 直接绘制（运行 `python tools/plot_curves.py` 可一键重新生成）：

![1280 三组训练曲线与学习率一致性](./figures/curves/curves_fphks_1280_lr.png)

- `scale_s@1280` 曾跨实例续训，右下角的 `lr/pg0` 曲线显示三组的余弦学习率日程完全重合，未因恢复训练改变优化日程。
- 每组的 **Ultralytics 官方原生 10 宫格曲线图** 已生成并保存在 [`results/official_curves/`](./results/official_curves/)，逐轮原始数值见各组 `results.csv`（每组均为 `epoch=1..40` 共 40 行）。
- 在线训练时 `plots=False`（为避免部分服务器 numpy 2.x 与旧版 scipy 的 `gaussian_filter1d` 兼容问题在训练结束后报错）；本仓库中的 10 宫格图是事后用各组 `results.csv` 离线绘制的真实曲线，无任何模拟数据。

---

## 5. 仓库目录结构

```text
.
├── fp_hks.py                  # 核心创新：MSBlockLite、C3k2HKS、inject_hks、make_trainer_cls
├── experiments.py             # 实验矩阵（baseline / scale_s / hks_bb4 / hks_bb3 / s_hks_bb4 / hks_neck）
├── train_experiment.py        # 单组训练入口（统一 AdamW 协议、原生 load 后包裹、计时账本、断点续跑）
├── run_all_and_report.py      # 顺序队列总控（自动 SKIP 已完成、OOM 降 batch、逐组评测/分档/出图）
├── run_server.sh              # Linux 云端一键启动脚本（自动准备权重/数据、自检、初始探针、训练）
├── setup_persistent_env.sh    # 云端持久虚拟环境搭建脚本（可选）
├── import_baseline.py         # 可选：匹配协议的真实基线导入器（未提供本地基线文件时自动回退从头训练）
├── prepare_data.py            # VisDrone2019-DET 定位/下载（镜像+CRC校验）/10类YOLO转换/生成数据yaml
├── verify_package.py          # 纯 CPU 训练前恒等与权重迁移自检
├── initial_probe.py           # 零训练初始 val mAP 探针
├── evaluate_suite.py          # best.pt 统一评测（P/R/mAP/逐类AP/GFLOPs/CUDA Event延迟）
├── analyze_size_buckets.py    # 目标尺寸分档命中召回统计（分块 fp16 防 OOM）
├── make_figures.py            # 实验汇总图表生成
├── fonts/simhei.ttf           # 离线中文字体（保证 Linux 下图表中文正常显示）
├── requirements.txt
├── early_exploration/         # 早期 P2 / 自写加载器探索源码、诊断探针与 1280 P2 对照
│   ├── early_640/             # v1 代码、smart_loader.py、custom_modules.py、7份yaml、诊断探针脚本
│   └── early_1280/            # v2 1280 协议代码（baseline / p2_naive / p2_bifpn）
├── dataset_stats.json         # VisDrone 数据集的规模与目标尺度统计（图片数、框数、<32px占比等）
├── results/                   # 全部实验结果汇总（网页可直接查看表格与 Markdown 汇总）
│   ├── fphks_640/             # REPORT_RESULTS.md、val/test 汇总、分档、各组 results.csv / args.yaml / run_meta.json
│   ├── fphks_1280/            # 同上
│   ├── early_640/             # 早期 640 五组逐轮 CSV 与评测汇总
│   ├── early_1280/            # 早期 1280 对照与 size_buckets_test.json
│   ├── official_curves/       # 各组官方原生 10 宫格训练曲线图
│   ├── verify_report.json     # 训练前 CPU 自检结果
│   ├── init_val_summary_1280.json  # 1280 零训练探针结果（640 见 fphks_640/REPORT_RESULTS.md）
│   └── README.md              # 结果文件说明与口径备注
├── figures/                   # README 配图与重绘曲线输出目录
└── tools/plot_curves.py       # 从 results/ 重绘全部训练曲线的纯 CPU 脚本
```

---

## 6. 快速开始与复现

### 6.1 环境安装

训练实测环境：Python 3.11、PyTorch `2.3.1+cu121`、Ultralytics `8.3.225`、CUDA 12.1（其余 CUDA 版本对应安装匹配的 PyTorch 即可）。

```bash
git clone https://github.com/BingYnagJing/FP-HKS-YOLO11-VisDrone.git
cd FP-HKS-YOLO11-VisDrone
pip install -r requirements.txt
```

### 6.2 准备 VisDrone2019-DET 数据集

```bash
# 方式 A：自动检测已有数据集（可设 VISDRONE_DIR 指向含 images/ 与 labels/ 的目录），找不到则自动下载转换（约数 GB）
python prepare_data.py

# 方式 B：已有数据集根目录 /path/to/VisDrone（内含 images/train、labels/train 等），一键生成配置
# Linux: export VISDRONE_DIR=/path/to/VisDrone
# Windows PowerShell: $env:VISDRONE_DIR="D:/path/to/VisDrone"
python prepare_data.py
```

脚本会自动重写 `datasets/visdrone_data.yaml` 中的 `path` 为本机真实绝对路径，无需手工修改 yaml。

### 6.3 下载训练权重（含官方预训练权重与全部已训练 `best.pt`）

所有模型权重统一公开发布在 [**GitHub Release v1.0.0**](https://github.com/BingYnagJing/FP-HKS-YOLO11-VisDrone/releases/tag/v1.0.0)，分为三个压缩包（便于按需下载）：

| Release 附件名 | 内容 | 解压方式 |
|---|---|---|
| `official_init_weights.zip` | 官方预训练初始权重 `yolo11n.pt`、`yolo11s.pt` | 直接解压到**仓库根目录**，自动落到 `weights/yolo11n.pt` 与 `weights/yolo11s.pt` |
| `pretrained_best_weights.zip` | **FP-HKS 正式组 8 组最优权重 `best.pt`**（640 五组 + 1280 三组）及对应 `results.csv`、`args.yaml`、`run_meta.json`、`done.flag` | 直接解压到**仓库根目录**，自动落到 `runs/fphks_640/<组>/weights/best.pt` 与 `runs/fphks_1280/<组>/weights/best.pt` |
| `early_exploration_best_weights.zip` | **早期对照组 7 组最优权重 `best.pt`**（早期 640 五组 + 早期 1280 两组）及元数据 | 直接解压到**仓库根目录**，自动落到 `early_exploration/early_640/runs/visdrone/...` 与 `early_exploration/early_1280/runs/vr1280/...` |

> 说明：
> - 每个 `best.pt` 都对应报告中离线复测所用模型的最优权重（`results.csv` 中验证 mAP50-95 最优轮保存的模型）。解压后无需重新训练即可直接运行第 6.5 节的评测命令，或在各目录内重跑训练总控（`done.flag` + `best.pt` 齐备会自动 `SKIP` 已完成组并刷新汇总指标）。
> - `.gitignore` 已全局忽略 `*.pt`，解压权重不会导致 git 工作区出现未跟踪的大文件。
> - 也可以不下载权重、完全从头训练：Linux 下运行 `bash run_server.sh` 会在 `weights/` 缺失官方预训练权重时自动下载。

> 关于数据集原始图片：VisDrone2019-DET 原始图片属于第三方公开数据集（总量约数 GB），不在本 git 仓库中重复分发；6.2 节的 `prepare_data.py` 提供自动下载、CRC 完整性校验与标注格式转换。仓库根目录的 `dataset_stats.json` 已给出训练集/验证集/测试集的真实图片数、标注框数与目标尺度统计供核对。

### 6.4 纯 CPU 结构自检（约 1 分钟，不做训练、不读图片内容）

建议先执行第 6.2 步 `python prepare_data.py`（Ultralytics 初始化 `DetectionTrainer` 时会检查 yaml 对应 `images/val` 目录是否存在，自检本身只用随机张量做 CPU 前向/反向，不读取任何图片；也可把 `--data` 换成任意已有检测数据集的 yaml）：

```bash
python verify_package.py --data datasets/visdrone_data.yaml --runs baseline scale_s hks_bb4 hks_bb3 hks_neck s_hks_bb4
```

预期核心断言输出：
- `state_dict_keys_exact_equal: '499/499'`、`topology_f_indices_identical: True`
- `init_forward_max_abs_diff: 0.0`
- `native_pretrained_items_matched`：`baseline` / `hks_bb4` / `hks_bb3` 为 `448`，`scale_s` 为 `493`
- `branch_grad_nonzero: True`

### 6.5 加载 `best.pt` 做预测或评测（重要：先 `import fp_hks`）

从 Release 解压 `pretrained_best_weights.zip` 到仓库根目录后，即可直接用仓库已训练好的 `best.pt` 运行。因为 `best.pt` 内包含自定义类 `C3k2HKS` / `MSBlockLite`，**反序列化前必须导入 `fp_hks` 模块**（或在仓库根目录运行 Python 并已 `import fp_hks`）：

```python
import fp_hks  # noqa: F401  必须导入，使 pickle 能找到自定义类
from ultralytics import YOLO

model = YOLO("runs/fphks_1280/hks_bb4/weights/best.pt")
model.predict(source="path/to/image.jpg", imgsz=1280, conf=0.25, save=True)
```

使用仓库自带脚本批量复测精度与效率（会自动导入 `fp_hks`）：

```bash
# 640 五组 test-dev 离线复测
python evaluate_suite.py --project runs/fphks_640 --data datasets/visdrone_data.yaml --split test \
  --runs baseline scale_s hks_bb4 s_hks_bb4 hks_bb3 --imgsz 640 --batch 16 --out runs/recheck_640_test

# 1280 三组 test-dev 复测
python evaluate_suite.py --project runs/fphks_1280 --data datasets/visdrone_data.yaml --split test \
  --runs baseline hks_bb4 scale_s --imgsz 1280 --batch 8 --out runs/recheck_1280_test
```

### 6.6 重新训练单组或跑完整队列

FP-HKS 主训练脚本 `train_experiment.py` 内部已固定 `optimizer="AdamW"`（无需也没有 `--optimizer` 参数）：

```bash
# 单组训练（640）
python train_experiment.py --experiment hks_bb4 --data datasets/visdrone_data.yaml \
  --imgsz 640 --batch 16 --epochs 40 --seed 42 --project runs/my_640 --name hks_bb4

# 单组训练（1280）
python train_experiment.py --experiment hks_bb4 --data datasets/visdrone_data.yaml \
  --imgsz 1280 --batch 8 --epochs 40 --seed 42 --project runs/my_1280 --name hks_bb4

# Linux 云端一键队列（可断线重跑续训）
bash run_server.sh
IMGSZ=1280 RUNS="baseline hks_bb4 scale_s" bash run_server.sh
```

**注意**：`run_all_and_report.py` 若检测到目标 `--project` 下某组已有 `done.flag` + `weights/best.pt` + `run_meta.json`，会自动 `SKIP` 训练并直接刷新评测报告。如需从头完整重训请换一个 `--project` 目录（如 `--project runs/retrain_640`）或加 `--train-baseline`（强制重训基线）。仓库克隆默认不含 `bundled_baseline/` 本地基线文件，此时总控会自动回退为按当前协议从头训练基线，以保证基线与改进组条件一致。

### 6.7 早期 P2 探索实验复现

见 [`early_exploration/README.md`](./early_exploration/README.md)（**务必注意早期 v1 脚本命令行默认是 60 轮 / SGD、启动脚本默认 batch=32，复现报告早期 640 主协议需显式传 `--epochs 40 --optimizer AdamW --batch 16 --patience 15`**）。

### 6.8 一键重绘训练曲线

```bash
python tools/plot_curves.py
```

纯 CPU、纯 matplotlib 运行（数秒内完成），输出到 `figures/curves/`，并生成跨全部 15 组实验的合并对照表 `results/all_test_metrics_combined.csv`。

---

## 7. 实验边界与原始字段说明（点击展开）

<details>
<summary>点击查看关于训练轮数记录、续训耗时、batch 变更等原始文件字段的如实说明</summary>

我们完整保留未经篡改的原始 `results.csv`、`args.yaml`、`run_meta.json` 与 `time_ledger.json`，以下几点供核查时参考：

1. **实际训练轮数均为 40**：各组 `results.csv` 均为 `epoch=1..40` 共 40 行，`args.yaml` 中 `epochs: 40`、`patience: 15`（未触发早停）。`summary` 中部分非导入组的 `epochs_completed` 字段显示 `41`，是因为该字段直接取了 `time_ledger.json` 回调时间戳列表的长度（多计了一条收尾回调记录），并非训练了 41 轮。
2. **`scale_s@1280` 的耗时与迁移统计**：该组曾跨实例恢复训练，`results.csv` 的 `time` 列只累计最后一段续训时长，完整累计训练耗时 **152.15 min** 保存在 `time_ledger.json` 与 `run_meta.json` 的 `train_min` 中（本文表格统一用完整 `train_min`）。其 `summary.csv` 中 `matched_pretrained_tensors` 为 `-1` 是续训时未重新触发初始迁移统计所致；静态自检 `verify_report.json` 给出的官方原生迁移数为 `493/499` 张量。右下学习率曲线已验证其 `lr/pg0` 与其他组完全重合，恢复训练未扰动余弦日程。
3. **早期 `p234_smart` 的 batch=32**：该组最初因中断未完成，在重跑 v1 `run_server.sh`（默认 `BATCH=32`）时继承了默认 batch 32（`args.yaml` 如实记录 32，耗时 95.63 min），其余四组为 batch=16。作为参照，同为 batch=16 的 `p2_smart` 与 `p234_smart` 最终 test mAP50-95 分别为 0.1080 与 0.1080（四舍五入后一致），加载器导致性能受损的结论不受该差异影响。
4. **`p2_naive@1280` 的 OOM 历史**：该历史参照组在 24GB 显存上曾因 OOM 自动尝试 batch 8→4→2 并跨进程恢复，本文仅将其作为历史参照列出，所有正式 1280 结论只基于严格 batch=8 的三组正式实验。
5. **可选组 `hks_neck` 与 `p2_bifpn`**：`experiments.py` 中还定义了颈部包裹探索组 `hks_neck` 供结构自检使用，未开展正式 40 轮训练；早期 `p2_bifpn` 可选臂未完成正式训练，未纳入任何结论。
6. **延迟与单种子边界**：表中延迟为当时云端 A10 上以 `evaluate_suite.py`（CUDA Event、未 fuse 模型、同口径 warmup/iter）实测的离线数值；换不同 GPU/驱动后绝对延迟会变化，建议在目标机器上统一重跑横向比较。所有组均为 `seed=42` 单次训练，未做多随机种子均值统计。
7. **评测口径**：本地评测使用转换为 YOLO 格式后的标签在 Ultralytics 验证器中计算 test-dev 指标（跳过忽略区域），与 VisDrone 官方服务器提交结果的计算细节可能存在细微差异，跨工作对比时已优先选择同为 test-dev 离线口径的公开基准。

</details>

---

## 8. 致谢与依赖声明

- 检测框架：[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)（版本 `8.3.225`，遵循其 AGPL-3.0 开源许可）。
- 多尺度模块思想参考：**YOLO-MS**（MS-Block 渐进级联与 HKS 异构核尺寸协议），本仓库在其三分支结构上做了面向 YOLO11n 的轻量通道缩减（`mid_channels` 取通道数的 1/4 并对齐 8 的倍数）与无 BN 零初始化输出改造，为纯 PyTorch / Ultralytics 独立实现，不依赖 mmcv / mmengine。
- 数据集：[VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset)（本仓库不直接分发原始数据集图片）。
