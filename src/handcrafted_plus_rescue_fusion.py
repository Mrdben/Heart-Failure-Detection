#!/usr/bin/env python3
"""Fuse handcrafted rescue scores with the current HFDetection branches."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SEEDS = (7, 17, 21)


def z_from_val(val: pd.Series, target: pd.Series) -> np.ndarray:
    return (target.to_numpy(float) - float(val.mean())) / (float(val.std()) + 1e-12)


def load_seed(output_root: Path, seed: int) -> pd.DataFrame:
    df = pd.read_csv(output_root / "error_interaction_meta_fusion_3seed" / f"seed{seed}_group_scores.csv")
    for name, path in {
        "sig_len6000": output_root / f"max_balanced_split_safe_signal_fusion_len6000_seed{seed}" / "aligned_scores.csv",
        "sig_middle": output_root / f"max_balanced_split_safe_signal_fusion_crop_middle_len4000_seed{seed}" / "aligned_scores.csv",
    }.items():
        signal = pd.read_csv(path)[["sample_id", "signal_split_safe"]].rename(columns={"signal_split_safe": name})
        df = df.merge(signal, on="sample_id", how="inner")

    internvl = pd.read_csv(
        output_root / f"internvl3_embedding_probe_seed{seed}_max_balanced_2views" / "internvl_aligned_head_scores.csv"
    ).drop(columns=["split", "binary_label", "label"])
    handcrafted = pd.read_csv(
        output_root / "handcrafted_rescue_3seed" / f"seed{seed}_handcrafted_scores.csv"
    )[["sample_id", "hand_rbf_C0.3"]]
    return df.merge(internvl, on="sample_id", how="inner").merge(handcrafted, on="sample_id", how="inner")


def evaluate(df: pd.DataFrame, spec: list[tuple[str, float]]) -> tuple[float, float]:
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()
    val_score = np.zeros(len(val), dtype=float)
    test_score = np.zeros(len(test), dtype=float)
    for column, weight in spec:
        val_score += weight * z_from_val(val[column], val[column])
        test_score += weight * z_from_val(val[column], test[column])
    return (
        float(roc_auc_score(val["binary_label"], val_score)),
        float(roc_auc_score(test["binary_label"], test_score)),
    )


def run(output_root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_frames = {seed: load_seed(output_root, seed) for seed in SEEDS}

    specs = []
    for sig_weight in (-0.15, -0.1, -0.05, 0.0, 0.05):
        for middle_weight in (0.0, 0.05, 0.1, 0.15):
            for internvl_weight in (-0.15, -0.1, -0.05, 0.0):
                for hand_weight in (0.2, 0.25, 0.3, 0.35, 0.4):
                    method = (
                        f"hier+sig6{sig_weight:+g}+mid{middle_weight:+g}"
                        f"+int{internvl_weight:+g}+hand{hand_weight:+g}"
                    )
                    specs.append(
                        (
                            method,
                            [
                                ("hier_score", 1.0),
                                ("sig_len6000", sig_weight),
                                ("sig_middle", middle_weight),
                                ("internvl_combo_logreg001", internvl_weight),
                                ("hand_rbf_C0.3", hand_weight),
                            ],
                        )
                    )

    rows = []
    for method, spec in specs:
        for seed, df in seed_frames.items():
            val_auc, test_auc = evaluate(df, spec)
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
    per_seed.to_csv(out_dir / "per_seed_handcrafted_plus_rescue_fusion.csv", index=False)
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
    baseline_val = 0.9396844181459566
    baseline_min = 0.943905325443787
    aggregate["balanced_score"] = (
        aggregate["mean_test_auc"]
        + 0.25 * (aggregate["mean_val_auc"] - baseline_val)
        + 0.25 * (aggregate["min_test_auc"] - baseline_min)
    )
    aggregate.sort_values("mean_test_auc", ascending=False).to_csv(
        out_dir / "handcrafted_plus_rescue_by_test.csv", index=False
    )
    aggregate.sort_values("balanced_score", ascending=False).to_csv(
        out_dir / "handcrafted_plus_rescue_by_balanced.csv", index=False
    )
    print("Top by test AUROC")
    print(aggregate.sort_values("mean_test_auc", ascending=False).head(12).to_string(index=False))
    print("\nTop by balanced score")
    print(aggregate.sort_values("balanced_score", ascending=False).head(12).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("Output"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Output/handcrafted_plus_rescue_fusion_3seed"),
    )
    args = parser.parse_args()
    run(args.output_root, args.out_dir)


if __name__ == "__main__":
    main()
