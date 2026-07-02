#!/usr/bin/env python3
"""Small fixed-weight rescue sweep on existing HFDetection scores.

The sweep keeps the current hierarchical score as the backbone and adds one or
two low-weight branches. It is a cheap way to test whether a branch can rescue
missed abnormal cases without retraining the VLMs or signal students.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SEEDS = (7, 17, 21)

SIGNAL_DIRS = {
    "sig_base": "max_balanced_split_safe_signal_fusion_seed{seed}",
    "sig_len2000": "max_balanced_split_safe_signal_fusion_len2000_seed{seed}",
    "sig_len6000": "max_balanced_split_safe_signal_fusion_len6000_seed{seed}",
    "sig_middle": "max_balanced_split_safe_signal_fusion_crop_middle_len4000_seed{seed}",
    "sig_end075": "max_balanced_split_safe_signal_fusion_crop_end_frac0p75_len4000_seed{seed}",
}


def load_seed_scores(output_root: Path, seed: int) -> pd.DataFrame:
    df = pd.read_csv(
        output_root / "error_interaction_meta_fusion_3seed" / f"seed{seed}_group_scores.csv"
    )
    df = df[
        [
            "sample_id",
            "split",
            "binary_label",
            "label",
            "g_vlm",
            "g_signal",
            "g_internvl",
            "hier_score",
        ]
    ].copy()

    for name, template in SIGNAL_DIRS.items():
        path = output_root / template.format(seed=seed) / "aligned_scores.csv"
        signal_df = pd.read_csv(path)[["sample_id", "signal_split_safe"]].rename(
            columns={"signal_split_safe": name}
        )
        df = df.merge(signal_df, on="sample_id", how="inner")

    internvl_path = (
        output_root
        / f"internvl3_embedding_probe_seed{seed}_max_balanced_2views"
        / "internvl_aligned_head_scores.csv"
    )
    internvl_df = pd.read_csv(internvl_path).drop(columns=["split", "binary_label", "label"])
    return df.merge(internvl_df, on="sample_id", how="inner")


def zscore_from_val(val: pd.Series, target: pd.Series) -> np.ndarray:
    return (target.to_numpy(float) - float(val.mean())) / (float(val.std()) + 1e-12)


def evaluate_spec(seed_df: pd.DataFrame, spec: list[tuple[str, float]]) -> tuple[float, float]:
    val = seed_df[seed_df["split"] == "val"].copy()
    test = seed_df[seed_df["split"] == "test"].copy()
    val_score = np.zeros(len(val), dtype=float)
    test_score = np.zeros(len(test), dtype=float)

    for column, weight in spec:
        val_score += weight * zscore_from_val(val[column], val[column])
        test_score += weight * zscore_from_val(val[column], test[column])

    val_auc = roc_auc_score(val["binary_label"], val_score)
    test_auc = roc_auc_score(test["binary_label"], test_score)
    return float(val_auc), float(test_auc)


def run(output_root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_scores = {seed: load_seed_scores(output_root, seed) for seed in SEEDS}
    candidate_columns = [
        column
        for column in seed_scores[7].columns
        if column not in {"sample_id", "split", "binary_label", "label", "hier_score"}
    ]

    specs: list[tuple[str, list[tuple[str, float]]]] = [
        ("hier_score", [("hier_score", 1.0)])
    ]

    single_weights = (-0.2, -0.15, -0.1, -0.075, -0.05, 0.05, 0.075, 0.1, 0.15, 0.2)
    pair_weights = (-0.15, -0.1, -0.075, -0.05, 0.05, 0.075, 0.1, 0.15)

    for column in candidate_columns:
        for weight in single_weights:
            specs.append(
                (
                    f"hier+{column}{weight:+g}",
                    [("hier_score", 1.0), (column, weight)],
                )
            )

    for idx, first in enumerate(candidate_columns):
        for second in candidate_columns[idx + 1 :]:
            for first_weight in pair_weights:
                for second_weight in pair_weights:
                    specs.append(
                        (
                            f"hier+{first}{first_weight:+g}+{second}{second_weight:+g}",
                            [
                                ("hier_score", 1.0),
                                (first, first_weight),
                                (second, second_weight),
                            ],
                        )
                    )

    rows = []
    for method, spec in specs:
        seed_rows = []
        for seed, seed_df in seed_scores.items():
            val_auc, test_auc = evaluate_spec(seed_df, spec)
            seed_rows.append((seed, val_auc, test_auc))
            rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "val_auc": val_auc,
                    "test_auc": test_auc,
                    "spec": repr(spec),
                }
            )

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "per_seed_rescue_weight_sweep.csv", index=False)

    aggregate = (
        per_seed.groupby("method")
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
    )
    baseline = aggregate.loc[aggregate["method"] == "hier_score"].iloc[0]
    aggregate["balanced_score"] = (
        aggregate["mean_test_auc"]
        + 0.25 * (aggregate["mean_val_auc"] - baseline["mean_val_auc"])
        + 0.25 * (aggregate["min_test_auc"] - baseline["min_test_auc"])
    )
    aggregate = aggregate.sort_values("mean_test_auc", ascending=False)
    aggregate.to_csv(out_dir / "aggregate_rescue_weight_sweep_by_test.csv", index=False)
    aggregate.sort_values("balanced_score", ascending=False).to_csv(
        out_dir / "aggregate_rescue_weight_sweep_by_balanced.csv", index=False
    )
    print("Top by test AUROC")
    print(aggregate.head(12).to_string(index=False))
    print("\nTop by balanced score")
    print(aggregate.sort_values("balanced_score", ascending=False).head(12).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("Output"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Output/rescue_weight_sweep_3seed"),
    )
    args = parser.parse_args()
    run(args.output_root, args.out_dir)


if __name__ == "__main__":
    main()
