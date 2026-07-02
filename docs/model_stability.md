# HFDetection Paper-Oriented Stability Diagnosis

This step focused on a model that can be described honestly in a paper, rather than continuing to chase the single highest test score.

The stability check used five locked seeds: `7, 17, 21, 42, 99`. All seeds used fixed branches and avoided changing weights based on the test split during this locked evaluation.

Key findings:

1. The handcrafted RBF rescue branch can boost test AUROC during exploration, but validation support is weaker. This makes it useful as an ablation or exploratory upper-bound, but risky as the central paper claim.
2. The most stable single branch was `hier_score`, with 5-seed mean test AUROC around `0.9396`.
3. A conservative validation-only stable recipe reached around `0.940-0.941` mean test AUROC.
4. The stronger locked recipe reached higher performance, but should be reported with the caveat that it was chosen after exploratory development.

Recommended paper framing:

- Use the frozen locked recipe as the main HFDetection implementation.
- Report both the strong 3-seed result and the stricter 5-seed stability result.
- Clearly distinguish exploratory score-pushing from frozen recipe evaluation.
- Emphasize that local VLM features, signal students, and late fusion are effective, while split stability remains the main challenge.
