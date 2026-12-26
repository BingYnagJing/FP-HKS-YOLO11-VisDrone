[2026-12-25 09:54:59] SUITE START runs=['baseline', 'hks_bb4', 'scale_s'] epochs=40 imgsz=1280 batch=8 max_hours=0.0
[2026-12-25 09:54:59] Try importing authentic bundled baseline (imgsz=1280, batch=8)
[2026-12-25 09:54:59] POST-PROCESS refresh tables/figures for ['baseline'] (import_baseline)
[2026-12-25 09:57:00] REPORT_RESULTS.md updated after import_baseline
[2026-12-25 09:57:00] TRAIN START hks_bb4 (batch=8, attempt=1)
[2026-12-25 12:01:07] TRAIN DONE hks_bb4
[2026-12-25 12:01:07]   BEST hks_bb4 @ep37: P=0.5710 R=0.4491 mAP50=0.4765 mAP50-95=0.2974
[2026-12-25 12:01:07] POST-PROCESS refresh tables/figures for ['baseline', 'hks_bb4'] (hks_bb4)
[2026-12-25 12:06:06] REPORT_RESULTS.md updated after hks_bb4
[2026-12-25 12:06:06] TRAIN START scale_s (batch=8, attempt=1)
[2026-12-25 13:43:05] SUITE START runs=['baseline', 'hks_bb4'] epochs=40 imgsz=1280 batch=8 max_hours=0.0
[2026-12-25 13:43:05] Already completed (will SKIP): ['baseline', 'hks_bb4']
[2026-12-25 13:43:05] POST-PROCESS refresh tables/figures for ['baseline', 'hks_bb4'] (import_baseline)
[2026-12-25 13:46:56] REPORT_RESULTS.md updated after import_baseline
[2026-12-25 13:46:56] SKIP hks_bb4 (already completed)
[2026-12-25 13:46:56] POST-PROCESS refresh tables/figures for ['baseline', 'hks_bb4'] (final)
[2026-12-25 13:46:59] SUITE START runs=['baseline', 'hks_bb4', 'scale_s'] epochs=40 imgsz=1280 batch=8 max_hours=0.0
[2026-12-25 13:46:59] Already completed (will SKIP): ['baseline', 'hks_bb4']
[2026-12-25 13:46:59] POST-PROCESS refresh tables/figures for ['baseline', 'hks_bb4'] (import_baseline)
[2026-12-25 13:52:23] REPORT_RESULTS.md updated after final
[2026-12-25 13:52:23] ALL QUEUE FINISHED -> /mnt/workspace/FP_HKS_YOLO11/runs/fphks_1280/REPORT_RESULTS.md
[2026-12-25 13:52:23] REPORT_RESULTS.md updated after import_baseline
[2026-12-25 13:52:23] SKIP hks_bb4 (already completed)
[2026-12-25 13:52:23] TRAIN START scale_s (batch=8, attempt=1)
[2026-12-25 13:52:23]   -> resume from existing last.pt for scale_s
[2026-12-25 15:00:25] TRAIN DONE scale_s
[2026-12-25 15:00:25]   BEST scale_s @ep39: P=0.6263 R=0.5202 mAP50=0.5517 mAP50-95=0.3477
[2026-12-25 15:00:25] POST-PROCESS refresh tables/figures for ['baseline', 'hks_bb4', 'scale_s'] (scale_s)
[2026-12-25 15:05:04] REPORT_RESULTS.md updated after scale_s
[2026-12-25 15:05:04] POST-PROCESS refresh tables/figures for ['baseline', 'hks_bb4', 'scale_s'] (final)
[2026-12-25 15:09:51] REPORT_RESULTS.md updated after final
[2026-12-25 15:09:51] ALL QUEUE FINISHED -> /mnt/workspace/FP_HKS_YOLO11/runs/fphks_1280/REPORT_RESULTS.md
