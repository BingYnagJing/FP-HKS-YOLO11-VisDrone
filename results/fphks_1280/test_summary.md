| run | precision | recall | mAP50 | mAP50-95 | params_M | GFLOPs | lat_p50_ms | lat_p95_ms | fps_p50 | matched_pretrained_tensors | batch | train_min | time_budget_stopped | epochs_completed | ms_branch_weight_abs_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.49165 | 0.40417 | 0.38808 | 0.2293 | 2.592 | 25.792 | 7.639 | 7.847 | 130.9 | -1 | 8 | 103.02 | 否 | 40 | - |
| hks_bb4 | 0.49938 | 0.40877 | 0.40007 | 0.23749 | 2.776 | 29.569 | 9.577 | 12.956 | 104.4 | 448 | 8 | 123.92 | 否 | 41 | 0.021046 |
| scale_s | 0.54953 | 0.45687 | 0.45141 | 0.27197 | 9.432 | 86.253 | 12.507 | 13.107 | 80.0 | -1 | 8 | 152.15 | 否 | 41 | - |
