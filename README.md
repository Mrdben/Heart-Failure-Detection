# HFDetection

ECG+PCG heart failure / cardiovascular abnormality detection with local vision-language model features, signal students, and late fusion.

## Project Idea

This repository keeps the clean, reproducible version of the HFDetection workflow:

1. Convert paired ECG and PCG recordings into diagnostic visual panels.
2. Extract local model features from downloaded models such as BiomedCLIP, InternVL, or Qwen-VL.
3. Train small ECG+PCG signal students on the training split only.
4. Calibrate score direction, z-score normalization, and thresholds on validation only.
5. Evaluate the locked late-fusion recipe on held-out test splits across multiple seeds.

The original data files, downloaded model weights, generated images, feature banks, and large outputs are intentionally not included.

## Expected Local Folders

Place these folders next to the repository root when running locally:

```text
Data/
Models/
Output/
```

The code was developed with the original project layout:

```text
Data/data/Reference_aug.csv
Data/data/ECG_2000hz_aug/
Data/data/PCG_1000hz_aug/
Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/
```

## Main Scripts

- `src/locked_seed_eval.py`: evaluates the locked HFDetection recipe on a seed.
- `src/split_safe_signal_fusion.py`: trains split-safe ECG+PCG signal student branches.
- `src/biomedclip_multiview_probe.py`: extracts BiomedCLIP multiview feature banks.
- `src/internvl_embedding_probe.py`: extracts InternVL embedding branch scores.
- `src/handcrafted_rescue_features.py`: builds handcrafted ECG/PCG rescue features.
- `src/stability_diagnostics.py`: validation-based stability diagnostics.
- `src/rigorous_validation_report.py`: confidence intervals and validation-selection checks.
- `src/rerun_with_resource_graph.py`: frozen rerun and resource profiling helper.

Some older exploratory scripts from the original development folder are intentionally excluded. This repository contains the final locked workflow plus the minimum support scripts needed to reproduce or audit it.

## Current Reported Result Files

The `results/` folder only contains small summary CSVs:

- `locked_recipe_5seed_summary.csv`
- `locked_recipe_7seed_plus_random_summary.csv`
- `locked_recipe_group_summary.csv`

Per-sample predictions, embeddings, generated panels, datasets, and model checkpoints are excluded.

## Notes For Paper Reporting

The locked 5-seed result is stricter than the exploratory 3-seed result. The exploratory stage used test AUROC diagnostically during method development, so the clean paper wording should distinguish:

- exploratory recipe discovery;
- frozen recipe evaluation;
- validation-only calibration and threshold selection;
- held-out test reporting.

See `docs/leakage_audit.md` for the current leakage/split audit.
