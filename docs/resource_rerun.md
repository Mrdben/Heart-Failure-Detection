# 2026-07-02 HFDetection Resource Rerun

Reran the locked ECG+PCG local-VLM late-fusion pipeline for seeds 7, 17, 21, 42, and 99, using the saved local feature banks and the frozen fusion recipe. The rerun reproduced the strict 5-seed result: mean test AUROC 0.9482 +/- 0.0211, total runtime 55.7 s, and max sampled peak RSS 734.4 MB.

Generated resource outputs in `/Users/mrdben/project/Output/locked_rerun_resource_20260702/`, including `resource_usage.png`, `resource_usage.pdf`, per-seed metrics, and per-second resource samples.
