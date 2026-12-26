# 加载器与分辨率诊断探针（diagnostics/）

这些脚本用于解释“为什么 94% 参数迁移率的自写加载器反而训练崩坏，以及为什么分辨率比堆模块更关键”。

本目录中的诊断脚本统一使用相对上级目录 `early_640/` 的路径（`ROOT = Path(__file__).resolve().parents[1]`），默认权重路径指向 `runs/visdrone/<组>/weights/best.pt`（将 Release 的 `early_exploration_best_weights.zip` 解压到仓库根目录后即位于该位置，也可用训练生成的 `best.pt`）。

## 脚本与对应结果

| 脚本 | 用途 | 已保存的结果文件（`results/` 下） |
|---|---|---|
| `init_loader_diag.py` | 训练前对 `baseline`（构造 nc=10 后按 name+shape 交集加载）、`p2_naive`（原生 load）、`p2_smart`（smart loader）做零训练 val 推理 | `init_diag_key_lines.txt`（原始日志关键行逐字摘录） |
| `init_loader_diag2.py` | 统计 `p2_naive` 原生迁移逐层覆盖张量数，并测试“不映射 PAN 层”变体的初始 val 指标 | 控制台输出 |
| `resolution_probe.py` | 用已训练 640 权重直接测试 800/960/1024/1280 推理分辨率（验证分辨率瓶颈） | `res_probe.json` |
| `resolution_probe2.py` | 在 test 集上复测 1024/1280 推理分辨率 | 控制台输出 |
| `tta_probe.py` | 测试时增强（TTA）开关对照，排除 TTA 对分辨率增益的混淆 | `tta_probe.json` |
| `bucket_local.py` | 本地按原图像素尺度统计 GT 命中（早期本地分档探针，注意阈值按原图尺寸） | `bucket_local_result.json` |

`results/` 下的 `.json` 均为当时运行保存的原始数值，未做任何修改；`init_diag_key_lines.txt` 是从原始日志中逐字提取的 `matched` 与 `INIT_VAL` 行（未改动字符）。

## 运行前提与设备说明

1. 请先在上级目录 `early_640/` 运行 `download_and_prepare_visdrone.py` 生成 `datasets/VisDrone/visdrone.yaml`（Ultralytics 验证器需要读取数据 yaml 与图片标签路径）。
2. 推理权重路径默认为相对上级目录 `early_640/` 的 `runs/visdrone/<组>/weights/best.pt`（将早期权重 zip 解压到仓库根目录后即对应此位置）；若权重在别处，请修改脚本中的 `B` / `N` / `CK` 字典路径。
3. 原脚本推理设备写为 `device="0"`（GPU）。若在无 GPU 的机器上做小规模验证，可将脚本中的 `device="0"` 改为 `device="cpu"` 并把 `batch` 调小。
4. 正式四档召回对比使用的分档阈值按 **输入分辨率**（如 1280）缩放计算，对应结果在仓库 `results/fphks_1280/size_buckets_test.json` 与 `results/early_1280/size_buckets_test.json`；`bucket_local_result.json` 为早期按原图像素尺度的本地探针输出，两者阈值口径不同。
