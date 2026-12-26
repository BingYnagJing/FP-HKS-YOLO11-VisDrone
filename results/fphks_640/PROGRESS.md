[2026-12-24 21:08:56] SUITE START runs=['baseline', 'scale_s', 'hks_bb4', 's_hks_bb4', 'hks_bb3'] epochs=40 imgsz=640 batch=16 max_hours=0.0
[2026-12-24 21:08:56] Try importing authentic bundled baseline (imgsz=640, batch=16)
[2026-12-24 21:08:57] POST-PROCESS refresh tables/figures for ['baseline'] (import_baseline)
[2026-12-24 21:10:38] REPORT_RESULTS.md updated after import_baseline
[2026-12-24 21:10:38] TRAIN START scale_s (batch=16, attempt=1)
[2026-12-24 21:50:39] TRAIN DONE scale_s
[2026-12-24 21:50:39]   BEST scale_s @ep38: P=0.4982 R=0.3851 mAP50=0.3952 mAP50-95=0.2372
[2026-12-24 21:50:39] POST-PROCESS refresh tables/figures for ['baseline', 'scale_s'] (scale_s)
[2026-12-24 21:52:57] REPORT_RESULTS.md updated after scale_s
[2026-12-24 21:52:57] TRAIN START hks_bb4 (batch=16, attempt=1)
[2026-12-24 22:28:58] TRAIN DONE hks_bb4
[2026-12-24 22:28:58]   BEST hks_bb4 @ep38: P=0.4255 R=0.3146 mAP50=0.3164 mAP50-95=0.1840
[2026-12-24 22:28:58] POST-PROCESS refresh tables/figures for ['baseline', 'scale_s', 'hks_bb4'] (hks_bb4)
[2026-12-24 22:32:15] REPORT_RESULTS.md updated after hks_bb4
[2026-12-24 22:32:15] TRAIN START s_hks_bb4 (batch=16, attempt=1)
[2026-12-24 23:20:16] TRAIN DONE s_hks_bb4
[2026-12-24 23:20:16]   BEST s_hks_bb4 @ep38: P=0.5147 R=0.3846 mAP50=0.4008 mAP50-95=0.2406
[2026-12-24 23:20:16] POST-PROCESS refresh tables/figures for ['baseline', 'scale_s', 'hks_bb4', 's_hks_bb4'] (s_hks_bb4)
[2026-12-24 23:24:31] REPORT_RESULTS.md updated after s_hks_bb4
[2026-12-24 23:24:31] TRAIN START hks_bb3 (batch=16, attempt=1)
[2026-12-24 23:58:33] TRAIN DONE hks_bb3
[2026-12-24 23:58:33]   BEST hks_bb3 @ep38: P=0.4198 R=0.3174 mAP50=0.3141 mAP50-95=0.1825
[2026-12-24 23:58:33] POST-PROCESS refresh tables/figures for ['baseline', 'scale_s', 'hks_bb4', 's_hks_bb4', 'hks_bb3'] (hks_bb3)
[2026-12-25 00:03:46] REPORT_RESULTS.md updated after hks_bb3
[2026-12-25 00:03:46] POST-PROCESS refresh tables/figures for ['baseline', 'scale_s', 'hks_bb4', 's_hks_bb4', 'hks_bb3'] (final)
[2026-12-25 00:08:59] REPORT_RESULTS.md updated after final
[2026-12-25 00:08:59] ALL QUEUE FINISHED -> /mnt/workspace/FP_HKS_YOLO11/runs/fphks_640/REPORT_RESULTS.md
