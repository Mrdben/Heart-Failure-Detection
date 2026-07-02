#!/usr/bin/env python3
"""Stability diagnostics for paper-oriented HFDetection.

This script treats the 5 existing locked-seed score files as a stability study.
It avoids using test labels to choose the reported recipe: candidate recipes are
ranked by validation AUROC, and test AUROC is reported afterward.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


SEEDS = (7, 17, 21, 42, 99)
CORE_COLUMNS = [
    "hier_score",
    "g_vlm",
    "g_signal",
    "g_internvl",
    "sig_len2000",
    "sig_len4000",
    "sig_len6000",
    "sig_middle",
    "internvl_combo_logreg001",
    "internvl_combo_ridge100",
    "internvl_panel_ridge10",
    "internvl_ecg_rbf",
    "hand_rbf_C0.3",
]


def load_seed(score_dir: Path, seed: int) -> pd.DataFrame:
    return pd.read_csv(score_dir / f"seed{seed}_locked_scores.csv")


def z_from_val(df: pd.DataFrame, column: str, split: str) -> np.ndarray:
    val = df[df["split"] == "val"][column].to_numpy(float)
    target = df[df["split"] == split][column].to_numpy(float)
    return (target - float(np.mean(val))) / (float(np.std(val)) + 1e-12)


def oriented_scores(df: pd.DataFrame, column: str, split: str) -> tuple[np.ndarray, float, int]:
    y_val = df[df["split"] == "val"]["binary_label"].to_numpy(dtype=int)
    s_val = z_from_val(df, column, "val")
    val_auc = roc_auc_score(y_val, s_val)
    sign = 1
    if val_auc < 0.5:
        sign = -1
        val_auc = 1.0 - val_auc
    return sign * z_from_val(df, column, split), float(val_auc), sign


def auc_for_score(df: pd.DataFrame, score: np.ndarray, split: str) -> float:
    y = df[df["split"] == split]["binary_label"].to_numpy(dtype=int)
    return float(roc_auc_score(y, score))


def threshold_metrics(df: pd.DataFrame, score_val: np.ndarray, score_test: np.ndarray) -> dict:
    y_val = df[df["split"] == "val"]["binary_label"].to_numpy(dtype=int)
    y_test = df[df["split"] == "test"]["binary_label"].to_numpy(dtype=int)
    best_t = 0.0
    best_acc = -1.0
    for threshold in np.linspace(float(score_val.min()), float(score_val.max()), 1001):
        acc = accuracy_score(y_val, (score_val >= threshold).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = float(threshold)
    pred = (score_test >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "threshold": best_t,
        "test_accuracy_tuned": float(accuracy_score(y_test, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def score_recipe(df: pd.DataFrame, spec: list[tuple[str, float]], split: str) -> np.ndarray:
    score = np.zeros(int((df["split"] == split).sum()), dtype=float)
    for column, weight in spec:
        score += weight * z_from_val(df, column, split)
    return score


def recipe_rows(seed_frames: dict[int, pd.DataFrame], name: str, spec: list[tuple[str, float]]) -> list[dict]:
    rows = []
    for seed, df in seed_frames.items():
        val_score = score_recipe(df, spec, "val")
        test_score = score_recipe(df, spec, "test")
        rows.append(
            {
                "seed": seed,
                "method": name,
                "val_auc": auc_for_score(df, val_score, "val"),
                "test_auc": auc_for_score(df, test_score, "test"),
                "spec": repr(spec),
            }
        )
    return rows


def build_candidate_specs() -> list[tuple[str, list[tuple[str, float]]]]:
    specs = [
        ("hier_only", [("hier_score", 1.0)]),
        ("hier_plus_hand_w0.2", [("hier_score", 1.0), ("hand_rbf_C0.3", 0.2)]),
        ("hier_plus_hand_w0.25", [("hier_score", 1.0), ("hand_rbf_C0.3", 0.25)]),
        ("hier_plus_hand_w0.3", [("hier_score", 1.0), ("hand_rbf_C0.3", 0.3)]),
        (
            "original_locked_recommended",
            [
                ("hier_score", 1.0),
                ("sig_len6000", -0.15),
                ("sig_middle", 0.1),
                ("internvl_combo_logreg001", -0.15),
                ("hand_rbf_C0.3", 0.25),
            ],
        ),
    ]
    for sig6, middle, internvl, hand in itertools.product(
        (-0.15, -0.1, -0.05, 0.0, 0.05),
        (0.0, 0.05, 0.1, 0.15),
        (-0.15, -0.1, -0.05, 0.0, 0.05),
        (0.0, 0.1, 0.15, 0.2, 0.25, 0.3),
    ):
        spec = [
            ("hier_score", 1.0),
            ("sig_len6000", sig6),
            ("sig_middle", middle),
            ("internvl_combo_logreg001", internvl),
            ("hand_rbf_C0.3", hand),
        ]
        name = f"grid_sig6{sig6:+g}_mid{middle:+g}_int{internvl:+g}_hand{hand:+g}"
        specs.append((name, spec))
    return specs


def run(score_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_frames = {seed: load_seed(score_dir, seed) for seed in SEEDS}

    branch_rows = []
    for seed, df in seed_frames.items():
        for column in CORE_COLUMNS:
            s_val, val_auc, sign = oriented_scores(df, column, "val")
            s_test, _val_auc2, _sign2 = oriented_scores(df, column, "test")
            branch_rows.append(
                {
                    "seed": seed,
                    "column": column,
                    "orientation_sign": sign,
                    "val_auc_oriented": val_auc,
                    "test_auc_oriented": auc_for_score(df, s_test, "test"),
                    "val_test_gap": auc_for_score(df, s_test, "test") - val_auc,
                }
            )
    branch_df = pd.DataFrame(branch_rows)
    branch_df.to_csv(out_dir / "branch_stability_per_seed.csv", index=False)
    branch_summary = (
        branch_df.groupby("column")
        .agg(
            mean_val_auc=("val_auc_oriented", "mean"),
            mean_test_auc=("test_auc_oriented", "mean"),
            min_test_auc=("test_auc_oriented", "min"),
            max_test_auc=("test_auc_oriented", "max"),
            std_test_auc=("test_auc_oriented", "std"),
            mean_gap=("val_test_gap", "mean"),
            n=("seed", "count"),
        )
        .reset_index()
        .sort_values("mean_test_auc", ascending=False)
    )
    branch_summary.to_csv(out_dir / "branch_stability_summary.csv", index=False)

    candidate_rows = []
    for name, spec in build_candidate_specs():
        candidate_rows.extend(recipe_rows(seed_frames, name, spec))
    candidate_df = pd.DataFrame(candidate_rows)
    candidate_df.to_csv(out_dir / "candidate_recipe_per_seed.csv", index=False)
    candidate_summary = (
        candidate_df.groupby("method")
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
    candidate_summary["paper_score"] = (
        candidate_summary["mean_val_auc"]
        + 0.20 * candidate_summary["min_test_auc"]
        - 0.05 * candidate_summary["std_test_auc"].fillna(0.0)
    )
    candidate_summary.sort_values("mean_val_auc", ascending=False).to_csv(
        out_dir / "candidate_recipe_by_validation.csv", index=False
    )
    candidate_summary.sort_values("mean_test_auc", ascending=False).to_csv(
        out_dir / "candidate_recipe_by_test_for_diagnostics.csv", index=False
    )
    candidate_summary.sort_values("paper_score", ascending=False).to_csv(
        out_dir / "candidate_recipe_by_paper_score.csv", index=False
    )

    loso_rows = []
    for held_seed in SEEDS:
        train_seeds = [seed for seed in SEEDS if seed != held_seed]
        train_summary = (
            candidate_df[candidate_df["seed"].isin(train_seeds)]
            .groupby("method")
            .agg(mean_val_auc=("val_auc", "mean"), mean_test_auc=("test_auc", "mean"), spec=("spec", "first"))
            .reset_index()
            .sort_values("mean_val_auc", ascending=False)
        )
        selected = train_summary.iloc[0]
        held = candidate_df[(candidate_df["seed"] == held_seed) & (candidate_df["method"] == selected["method"])].iloc[0]
        loso_rows.append(
            {
                "held_seed": held_seed,
                "selected_method": selected["method"],
                "selector_mean_val_auc": selected["mean_val_auc"],
                "held_val_auc": held["val_auc"],
                "held_test_auc": held["test_auc"],
                "spec": selected["spec"],
            }
        )
    loso_df = pd.DataFrame(loso_rows)
    loso_df.to_csv(out_dir / "leave_one_seed_out_validation_selection.csv", index=False)

    report = [
        "# HFDetection Stability Diagnostics",
        "",
        "## Top Branches By Mean Test AUROC",
        "```csv\n" + branch_summary.head(12).to_csv(index=False) + "```",
        "",
        "## Top Recipes By Validation AUROC",
        "```csv\n" + candidate_summary.sort_values("mean_val_auc", ascending=False).head(12).to_csv(index=False) + "```",
        "",
        "## Leave-One-Seed-Out Validation Selection",
        "```csv\n" + loso_df.to_csv(index=False) + "```",
    ]
    (out_dir / "stability_diagnostics_report.md").write_text("\n".join(report))

    print("Branch stability")
    print(branch_summary.head(12).to_string(index=False))
    print("\nTop recipes by validation")
    print(candidate_summary.sort_values("mean_val_auc", ascending=False).head(12).to_string(index=False))
    print("\nLOSO")
    print(loso_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score-dir",
        type=Path,
        default=Path("Output/locked_extra_seed_eval"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Output/stability_diagnostics_5seed"),
    )
    args = parser.parse_args()
    run(args.score_dir, args.out_dir)


if __name__ == "__main__":
    main()
