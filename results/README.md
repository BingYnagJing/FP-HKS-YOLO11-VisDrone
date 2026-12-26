# 实验结果目录说明（results/）

本目录保存全部正式与早期对照实验的真实训练与评测结果数据。与这些指标一一对应的 `best.pt` 模型权重已公开发布在 [Release v1.0.0](https://github.com/BingYnagJing/FP-HKS-YOLO11-VisDrone/releases/tag/v1.0.0)。在 GitHub 网页上点击 `.md` 文件即可直接查看渲染后的表格，点击 `.csv` 可直接预览表格。

## 目录结构

| 路径 | 内容 | 对应实验组 |
|---|---|---|
| `fphks_640/` | FP-HKS 640 正式协议（batch=16，40 轮，AdamW） | `baseline`、`scale_s`、`hks_bb4`、`s_hks_bb4`、`hks_bb3` |
| `fphks_1280/` | FP-HKS 1280 正式协议（严格 batch=8，40 轮，AdamW） | `baseline`、`hks_bb4`、`scale_s` |
| `early_640/` | 早期 P2 与自写加载器探索（640） | `baseline`、`p2_naive`、`p2_smart`、`p2_pro`、`p234_smart` |
| `early_1280/` | 早期 1280 对照与历史 P2 参照 | `baseline`（batch=8）、`p2_naive`（历史 OOM 降级参照） |

每个套件目录下包含：
- `val_summary.csv` / `.json`、`test_summary.csv` / `.json`：val 与 test-dev 离线复测汇总（P、R、mAP50、mAP50-95、参数量、GFLOPs、延迟 p50/p95、FPS、训练耗时等；JSON 内 `per_class` 字段含 **10 个类别各自的 AP50 与 AP50-95**，用于逐类精度对比）。
- `size_buckets_test.json`（若存在）：1280 输入尺度下 tiny(<16px) / small(16–32) / medium(32–96) / large(≥96) 四档真值框总数、命中框数与召回率。
- `<组名>/results.csv`：训练过程逐轮原始记录（共 40 行，`epoch` 列 1–40，含 train/val box/cls/dfl loss、P、R、mAP50、mAP50-95 与学习率 `lr/pg0` 等）。**判断真实训练轮数与最优轮次请以本文件为准。**
- `<组名>/args.yaml`、`run_meta.json`、`time_ledger.json`（部分导入基线无账本文件）：完整超参数、运行环境、迁移张量数与逐轮耗时账本。

其他文件：
- `official_curves/`：各组基于 `results.csv` 离线生成的 Ultralytics 官方原生 10 宫格训练曲线图（逐组展示完整 40 轮的训练/验证损失与精度走势）。
- `verify_report.json`：训练前 CPU 结构自检结果（6 个配置全量自检：拓扑一致性、499/499 张量逐位相等、初始前向误差 0.0、分支梯度非零）。
- `init_val_summary_1280.json`：1280 协议下的零训练初始 val 探针汇总（`initial_probe.py` 最后一次运行的输出；640 协议对应的初始 mAP50/mAP50-95 见 `fphks_640/REPORT_RESULTS.md` 中的零训练探针表）。
- `all_test_metrics_combined.csv`：运行 `python tools/plot_curves.py` 后生成的跨套件合并对照表（方便一次性比较全部 15 组指标）。

## 字段口径备注

1. `epochs_completed` 在部分非导入组显示 `41`：`train_experiment.py` 将该字段设为 `len(time_ledger["epoch_times_s"])`（`on_fit_epoch_end` 回调次数），个别组多触发了一次收尾回调；真实训练轮数请直接核对 `results.csv` 行数（40 行）与 `args.yaml` 的 `epochs: 40`。
2. `scale_s@1280` 跨实例续训：`results.csv` 的 `time` 列只记录最后一段，累计完整耗时 `train_min = 152.15` min 以 `time_ledger.json` / `run_meta.json` 为准。续训后 `matched_pretrained_tensors` 未重复统计（显示 `-1`），静态原生迁移数以 `verify_report.json` 的 `493/499` 为准。
3. `early_640/p234_smart` 最终段 `batch=32`（其余组 16）：中断后重跑 v1 启动脚本默认 `BATCH=32` 所致，`args.yaml` 如实保留。同 `batch=16` 的 `p2_smart` 与其 test mAP50-95 同为约 0.108。
4. 精度为本地离线用 Ultralytics 验证器（`plots=False`）在转换后的 YOLO 标签上测得，延迟为当时云端 A10 上以未 fuse 模型做 CUDA Event 计时所得，不同硬件重测时延迟会浮动。
