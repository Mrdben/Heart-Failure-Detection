# HFDetection Leakage and Split Audit

This audit checked the locked HFDetection workflow at the data, split, training, calibration, fusion, and reporting levels.

For the seven checked seeds, the `seed*_split.csv` files showed no overlap between train, validation, and test splits at either the `sample_id` level or the `group_id` level. The saved `seed*_locked_scores.csv` files also matched the split files exactly for sample identity, labels, and split assignment.

The model heads and handcrafted branch are fitted on the training split only. Score direction, z-score normalization, and threshold selection are based on the validation split. The test split is used for final AUROC and accuracy reporting.

The main reporting caveat is methodological rather than a hard data leak: during the exploratory score-pushing stage, several diagnostic scripts ranked candidates by test AUROC. Therefore, the exploratory 3-seed high score should not be described as fully blind model selection. The cleaner paper wording is:

- first, exploratory development was used to define a recipe;
- then the recipe was frozen;
- finally, the frozen recipe was evaluated across additional seeds.

For a stronger claim against SOTA, the best next validation step would be a fully frozen rerun on a new held-out split or an external dataset.
