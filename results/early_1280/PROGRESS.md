[2026-12-23 22:06:10] START suite: runs=['baseline', 'p2_naive', 'p2_bifpn'], epochs=40, batch=8, imgsz=1280, opt=AdamW
[2026-12-23 22:06:10] TRAIN START baseline (batch=8, attempt=1)
[2026-12-23 23:49:14] TRAIN DONE baseline
[2026-12-23 23:49:14]   BEST baseline @ep37: P=0.5523 R=0.4444 mAP50=0.4695 mAP50-95=0.2925
[2026-12-23 23:49:14] EVAL val on ['baseline']
[2026-12-23 23:49:29] EVAL test-dev on ['baseline']
[2026-12-23 23:49:58] SIZE BUCKET recall analysis on test-dev
[2026-12-23 23:51:13] GENERATING report figures
[2026-12-23 23:51:15] REPORT UPDATED after baseline (1 run(s))
[2026-12-23 23:51:15] TRAIN START p2_naive (batch=8, attempt=1)
[2026-12-23 23:52:13] OOM on p2_naive (batch=8) -> retry with batch=4
[2026-12-23 23:52:14] TRAIN START p2_naive (batch=4, attempt=2)
[2026-12-24 00:15:54] OOM on p2_naive (batch=4) -> retry with batch=2
[2026-12-24 00:15:54] TRAIN START p2_naive (batch=2, attempt=3)
[2026-12-24 09:38:32] START suite: runs=['baseline', 'p2_naive', 'p2_bifpn'], epochs=40, batch=8, imgsz=1280, opt=AdamW
[2026-12-24 09:38:32] SKIP baseline (already completed)
[2026-12-24 09:38:32] TRAIN START p2_naive (batch=8, attempt=1)
[2026-12-24 13:34:46] TRAIN DONE p2_naive
[2026-12-24 13:34:46]   BEST p2_naive @ep39: P=0.5141 R=0.4442 mAP50=0.4480 mAP50-95=0.2758
[2026-12-24 13:34:46] EVAL val on ['baseline', 'p2_naive']
[2026-12-24 13:35:14] EVAL test-dev on ['baseline', 'p2_naive']
[2026-12-24 13:36:08] SIZE BUCKET recall analysis on test-dev
[2026-12-24 13:38:30] GENERATING report figures
[2026-12-24 13:38:31] REPORT UPDATED after p2_naive (2 run(s))
[2026-12-24 13:38:31] TRAIN START p2_bifpn (batch=8, attempt=1)
[2026-12-24 13:52:02] START suite: runs=['baseline', 'p2_naive', 'p2_bifpn'], epochs=40, batch=8, imgsz=1280, opt=AdamW
[2026-12-24 13:52:02] SKIP baseline (already completed)
[2026-12-24 13:52:02] SKIP p2_naive (already completed)
[2026-12-24 13:52:02] TRAIN START p2_bifpn (batch=8, attempt=1)
