# HFDetection Rigorous Validation Check

This check evaluated whether the strong `0.96+` exploratory result could be described rigorously.

The fixed recommended recipe was:

```text
hier_score
- 0.15 * sig_len6000
+ 0.10 * sig_middle
- 0.15 * internvl_combo_logreg001
+ 0.25 * hand_rbf_C0.3
```

On the original three seeds, the fixed recipe reached test AUROC values around:

```text
0.969 / 0.958 / 0.958
```

The 3-seed mean was approximately `0.9617`, which is SOTA-level and close to the reported SOTA value of `0.964`. However, the stricter 5-seed locked evaluation was lower, around `0.9482 +/- 0.0211`.

Interpretation:

- The 3-seed result is a strong project-scale result.
- The 5-seed result is the more conservative stability estimate.
- The method should not be claimed as stably above SOTA yet.
- The cleanest next step for a paper claim is a fully frozen evaluation on more seeds or an external dataset.
