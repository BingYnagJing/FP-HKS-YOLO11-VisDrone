[2026-12-22 19:02:14] START suite: runs=['baseline', 'p2_smart', 'p2_naive', 'p2_pro', 'p234_smart'], epochs=40, batch=16, imgsz=640, opt=AdamW
[2026-12-22 19:02:14] TRAIN START baseline
[2026-12-22 19:36:32] TRAIN DONE baseline
[2026-12-22 19:36:32]   BEST baseline @ep38: P=0.4174 R=0.3138 mAP50=0.3102 mAP50-95=0.1806
[2026-12-22 19:36:32] EVAL val on ['baseline']
[2026-12-22 19:36:45] EVAL test-dev on ['baseline']
[2026-12-22 19:37:13] SIZE BUCKET recall analysis on test-dev
[2026-12-22 19:37:51] GENERATING report figures
[2026-12-22 19:37:52] REPORT UPDATED after baseline (1 run(s))
[2026-12-22 19:37:52] TRAIN START p2_smart
[2026-12-22 20:40:22] TRAIN DONE p2_smart
[2026-12-22 20:40:22]   BEST p2_smart @ep35: P=0.3321 R=0.2623 mAP50=0.2470 mAP50-95=0.1398
[2026-12-22 20:40:22] EVAL val on ['baseline', 'p2_smart']
[2026-12-22 20:40:45] EVAL test-dev on ['baseline', 'p2_smart']
[2026-12-22 20:41:26] SIZE BUCKET recall analysis on test-dev
[2026-12-22 20:42:03] GENERATING report figures
[2026-12-22 20:42:05] REPORT UPDATED after p2_smart (2 run(s))
[2026-12-22 20:42:05] TRAIN START p2_naive
[2026-12-22 21:44:34] TRAIN DONE p2_naive
[2026-12-22 21:44:34]   BEST p2_naive @ep39: P=0.3951 R=0.3242 mAP50=0.3105 mAP50-95=0.1798
[2026-12-22 21:44:34] EVAL val on ['baseline', 'p2_smart', 'p2_naive']
[2026-12-22 21:45:08] EVAL test-dev on ['baseline', 'p2_smart', 'p2_naive']
[2026-12-22 21:46:08] SIZE BUCKET recall analysis on test-dev
[2026-12-22 21:46:45] GENERATING report figures
[2026-12-22 21:46:47] REPORT UPDATED after p2_naive (3 run(s))
[2026-12-22 21:46:47] TRAIN START p2_pro
[2026-12-22 22:56:05] TRAIN DONE p2_pro
[2026-12-22 22:56:05]   BEST p2_pro @ep39: P=0.3323 R=0.2660 mAP50=0.2509 mAP50-95=0.1422
[2026-12-22 22:56:05] EVAL val on ['baseline', 'p2_smart', 'p2_naive', 'p2_pro']
[2026-12-22 22:56:49] EVAL test-dev on ['baseline', 'p2_smart', 'p2_naive', 'p2_pro']
[2026-12-22 22:58:04] SIZE BUCKET recall analysis on test-dev
[2026-12-22 22:58:42] GENERATING report figures
[2026-12-22 22:58:43] REPORT UPDATED after p2_pro (4 run(s))
[2026-12-22 22:58:43] TRAIN START p234_smart
[2026-12-23 19:55:28] START suite: runs=['baseline', 'p2_smart', 'p2_naive', 'p2_pro', 'p234_smart'], epochs=40, batch=32, imgsz=640, opt=AdamW
[2026-12-23 19:55:28] SKIP baseline (already completed)
[2026-12-23 19:55:28] SKIP p2_smart (already completed)
[2026-12-23 19:55:28] SKIP p2_naive (already completed)
[2026-12-23 19:55:28] SKIP p2_pro (already completed)
[2026-12-23 19:55:29] TRAIN START p234_smart
[2026-12-23 21:31:10] TRAIN DONE p234_smart
[2026-12-23 21:31:10]   BEST p234_smart @ep36: P=0.3292 R=0.2682 mAP50=0.2491 mAP50-95=0.1421
[2026-12-23 21:31:10] EVAL val on ['baseline', 'p2_smart', 'p2_naive', 'p2_pro', 'p234_smart']
[2026-12-23 21:32:22] EVAL test-dev on ['baseline', 'p2_smart', 'p2_naive', 'p2_pro', 'p234_smart']
[2026-12-23 21:34:00] SIZE BUCKET recall analysis on test-dev
[2026-12-23 21:34:41] GENERATING report figures
[2026-12-23 21:34:43] REPORT UPDATED after p234_smart (5 run(s))
[2026-12-23 21:34:43] ALL DONE! See /mnt/workspace/VisDrone_YOLO11/REPORT_RESULTS.md and /mnt/workspace/VisDrone_YOLO11/figures
