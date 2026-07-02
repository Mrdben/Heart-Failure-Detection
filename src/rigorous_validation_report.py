#!/usr/bin/env python3
"""Rigorous checks for the HFDetection fusion result.

This report separates two stories:
1. fixed recipes and their test confidence intervals;
2. validation-only model selection, including leave-one-seed-out selection.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from handcrafted_plus_rescue_fusion import load_seed, z_from_val


SEEDS = (7, 17, 21)
FIXED_RECOMMENDED = "hier+sig6-0.15+mid+0.1+int-0.15+hand+0.25"
FIXED_MAX_TEST = "hier+sig6-0.15+mid+0.15+int-0.15+hand+0.3"


def parse_spec(spec_text: str) -> list[tuple[str, float]]:
    return [(str(col), float(weight)) for col, weight in ast.literal_eval(spec_text)]


def score_for_spec(df: pd.DataFrame, spec: list[tuple[str, float]], split: str) -> tuple[np.ndarray, np.ndarray]:
    val = df[df["split"] == "val"].copy()
    target = df[df["split"] == split].copy()
    score = np.zeros(len(target), dtype=float)
    for column, weight in spec:
        score += weight * z_from_val(val[column], target[column])
    return target["binary_label"].to_numpy(dtype=int), score


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
    arr = np.asarray(aucs)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def run(output_root: Path, out_dir: Path, n_boot: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed = pd.read_csv(
        output_root / "handcrafted_plus_rescue_fusion_3seed" / "per_seed_handcrafted_plus_rescue_fusion.csv"
    )
    aggregate = pd.read_csv(
        output_root / "handcrafted_plus_rescue_fusion_3seed" / "handcrafted_plus_rescue_by_test.csv"
    )
    seed_frames = {seed: load_seed(output_root, seed) for seed in SEEDS}

    fixed_methods = {
        "fixed_recommended_balanced": FIXED_RECOMMENDED,
        "fixed_max_test_exploratory": FIXED_MAX_TEST,
        "validation_best_mean_val": per_seed.groupby("method")["val_auc"].mean().idxmax(),
    }
    # Add baselines for context.
    baseline_specs = {
        "hier_only": [("hier_score", 1.0)],
        "handcrafted_rbf_only_on_hier_w0.3": [("hier_score", 1.0), ("hand_rbf_C0.3", 0.3)],
    }

    fixed_rows = []
    bootstrap_rows = []
    for label, method in fixed_methods.items():
        spec = parse_spec(aggregate.loc[aggregate["method"] == method, "spec"].iloc[0])
        for seed, df in seed_frames.items():
            y_val, s_val = score_for_spec(df, spec, "val")
            y_test, s_test = score_for_spec(df, spec, "test")
            test_auc = roc_auc_score(y_test, s_test)
            fixed_rows.append(
                {
                    "label": label,
                    "method": method,
                    "seed": seed,
                    "val_auc": roc_auc_score(y_val, s_val),
                    "test_auc": test_auc,
                    "spec": repr(spec),
                }
            )
            boot_mean, ci_low, ci_high = bootstrap_auc_ci(y_test, s_test, n_boot, 1000 + seed)
            bootstrap_rows.append(
                {
                    "label": label,
                    "method": method,
                    "seed": seed,
                    "test_auc": test_auc,
                    "bootstrap_mean": boot_mean,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                }
            )

    for label, spec in baseline_specs.items():
        for seed, df in seed_frames.items():
            y_val, s_val = score_for_spec(df, spec, "val")
            y_test, s_test = score_for_spec(df, spec, "test")
            fixed_rows.append(
                {
                    "label": label,
                    "method": label,
                    "seed": seed,
                    "val_auc": roc_auc_score(y_val, s_val),
                    "test_auc": roc_auc_score(y_test, s_test),
                    "spec": repr(spec),
                }
            )

    fixed_df = pd.DataFrame(fixed_rows)
    fixed_summary = (
        fixed_df.groupby(["label", "method"])
        .agg(
            mean_val_auc=("val_auc", "mean"),
            mean_test_auc=("test_auc", "mean"),
            min_test_auc=("test_auc", "min"),
            max_test_auc=("test_auc", "max"),
            std_test_auc=("test_auc", "std"),
            n=("seed", "count"),
            spec=("spec", "first"),
        )
        .reset_index()
        .sort_values("mean_test_auc", ascending=False)
    )

    loso_rows = []
    for held_seed in SEEDS:
        train_seeds = [seed for seed in SEEDS if seed != held_seed]
        selector = (
            per_seed[per_seed["seed"].isin(train_seeds)]
            .groupby("method")
            .agg(mean_val_auc=("val_auc", "mean"), mean_test_on_selector_seeds=("test_auc", "mean"))
            .reset_index()
            .sort_values("mean_val_auc", ascending=False)
            .iloc[0]
        )
        held = per_seed[(per_seed["seed"] == held_seed) & (per_seed["method"] == selector["method"])].iloc[0]
        loso_rows.append(
            {
                "held_seed": held_seed,
                "selected_method_by_other_seed_val": selector["method"],
                "selector_mean_val_auc": selector["mean_val_auc"],
                "selector_mean_test_auc_on_other_seeds": selector["mean_test_on_selector_seeds"],
                "held_seed_val_auc": held["val_auc"],
                "held_seed_test_auc": held["test_auc"],
                "spec": held["spec"],
            }
        )
    loso_df = pd.DataFrame(loso_rows)

    fixed_df.to_csv(out_dir / "fixed_recipe_per_seed.csv", index=False)
    fixed_summary.to_csv(out_dir / "fixed_recipe_summary.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(out_dir / "fixed_recipe_bootstrap_ci.csv", index=False)
    loso_df.to_csv(out_dir / "leave_one_seed_out_val_selection.csv", index=False)

    markdown = []
    markdown.append("# HFDetection Rigorous Validation Check\n")
    markdown.append("## Fixed Recipe Summary\n")
    markdown.append("```csv\n" + fixed_summary.to_csv(index=False) + "```")
    markdown.append("\n\n## Leave-One-Seed-Out Validation Selection\n")
    markdown.append("```csv\n" + loso_df.to_csv(index=False) + "```")
    markdown.append("\n\n## Interpretation\n")
    markdown.append(
        "- The fixed recommended recipe keeps the strong test AUROC, but it was selected after exploration, so it should be treated as a locked recipe for future validation.\n"
        "- Validation-only selection is more conservative and does not always pick the same high-test recipe, which means the 0.961 result should be reported with a tuning caveat.\n"
        "- The next rigorous step is to freeze the recipe and evaluate on additional seeds or an external dataset without changing weights."
    )
    (out_dir / "rigorous_validation_report.md").write_text("\n".join(markdown))

    print(fixed_summary.to_string(index=False))
    print("\nLeave-one-seed-out selection")
    print(loso_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("Output"))
    parser.add_argument("--out-dir", type=Path, default=Path("Output/rigorous_validation_report"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run(args.output_root, args.out_dir, args.n_boot)


if __name__ == "__main__":
    main()
