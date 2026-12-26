| run | precision | recall | mAP50 | mAP50-95 | params_M | GFLOPs | lat_p50_ms | lat_p95_ms | fps_p50 | matched_pretrained_tensors | batch | train_min | time_budget_stopped | epochs_completed | ms_branch_weight_abs_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.55159 | 0.44568 | 0.47026 | 0.29399 | 2.592 | 25.792 | 7.617 | 9.154 | 131.3 | -1 | 8 | 103.02 | 否 | 40 | - |
| hks_bb4 | 0.57304 | 0.44914 | 0.47756 | 0.29869 | 2.776 | 29.569 | 9.84 | 9.988 | 101.6 | 448 | 8 | 123.92 | 否 | 41 | 0.021046 |
| scale_s | 0.62729 | 0.52046 | 0.55296 | 0.34933 | 9.432 | 86.253 | 12.499 | 13.164 | 80.0 | -1 | 8 | 152.15 | 否 | 41 | - |
