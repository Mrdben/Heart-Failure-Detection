#!/usr/bin/env python3
"""Evaluate the frozen HFDetection recipe on extra seeds.

This script reuses already-computed image embeddings as a feature bank. It does
not tune weights. It prepares split-specific feature files and evaluates the
frozen fusion recipe once the required signal-student outputs exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from biomedclip_feature_probe import balanced_take, load_usable_reference
from gated_late_fusion_torch import choose_group_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "Output"
SEED_BANKS = (7, 17, 21)
VIEWS_6 = ["combined_panel", "ecg_only", "pcg_waveform", "pcg_spectrogram", "ecg_spectrogram", "pcg_logmel"]
VIEWS_2 = ["combined_panel", "ecg_only"]

FIXED_RECIPE = [
    ("hier_score", 1.0),
    ("sig_len6000", -0.15),
    ("sig_middle", 0.10),
    ("internvl_combo_logreg001", -0.15),
    ("hand_rbf_C0.3", 0.25),
]


def build_split(seed: int, train_per_class: int, val_per_class: int, test_per_class: int) -> pd.DataFrame:
    df = load_usable_reference()
    y = df["binary_label"].to_numpy()
    groups = df["group_id"].to_numpy()
    train_idx, val_idx, test_idx, split_seed = choose_group_split(y, groups, seed)
    frames = [
        ("train", balanced_take(df, train_idx, train_per_class, seed)),
        ("val", balanced_take(df, val_idx, val_per_class, seed)),
        ("test", balanced_take(df, test_idx, test_per_class, seed)),
    ]
    out = []
    for split, part in frames:
        tmp = part.copy()
        tmp["split"] = split
        tmp["split_seed"] = int(split_seed)
        out.append(tmp)
    return pd.concat(out, ignore_index=True)


def load_feature_bank(kind: str, views: list[str]) -> dict[tuple[str, str], np.ndarray]:
    bank: dict[tuple[str, str], np.ndarray] = {}
    if kind == "biomed":
        dirs = [OUTPUT_ROOT / f"max_balanced_biomedclip_6views_seed{seed}" for seed in SEED_BANKS]
    elif kind == "internvl":
        dirs = [OUTPUT_ROOT / f"internvl3_embedding_probe_seed{seed}_max_balanced_2views" for seed in SEED_BANKS]
    else:
        raise ValueError(kind)

    for directory in dirs:
        meta = pd.read_csv(directory / "features_by_view.csv")
        feats = np.load(directory / "features_by_view.npz")["features"]
        for row, feat in zip(meta.itertuples(index=False), feats):
            if row.view in views:
                bank.setdefault((row.sample_id, row.view), feat.astype("float32"))
    return bank


def write_seed_feature_dir(
    seed_df: pd.DataFrame,
    bank: dict[tuple[str, str], np.ndarray],
    views: list[str],
    out_dir: Path,
) -> None:
    rows = []
    feats = []
    for row in seed_df.itertuples(index=False):
        for view in views:
            key = (row.sample_id, view)
            if key not in bank:
                raise ValueError(f"Missing feature bank item: {key}")
            rows.append(
                {
                    "split": row.split,
                    "split_seed": int(row.split_seed),
                    "sample_id": row.sample_id,
                    "group_id": row.group_id,
                    "raw_label": int(row.raw_label),
                    "binary_label": int(row.binary_label),
                    "label": row.label,
                    "view": view,
                    "image_path": "",
                }
            )
            feats.append(bank[key])
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "features_by_view.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "manifest_multiview.csv", index=False)
    np.savez_compressed(out_dir / "features_by_view.npz", features=np.vstack(feats).astype("float32"))


def make_wide(meta: pd.DataFrame, feats: np.ndarray, views: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    sample_meta = meta[["sample_id", "split", "binary_label", "label"]].drop_duplicates("sample_id").reset_index(drop=True)
    blocks = []
    for view in views:
        mask = meta["view"].to_numpy() == view
        view_meta = meta[mask].reset_index(drop=True)
        view_feats = feats[mask]
        idx = sample_meta[["sample_id"]].merge(
            view_meta[["sample_id"]].assign(_row=np.arange(len(view_meta))),
            on="sample_id",
            how="left",
        )["_row"]
        if idx.isna().any():
            raise ValueError(f"Missing view {view}")
        blocks.append(view_feats[idx.to_numpy(dtype=int)])
    return sample_meta, np.concatenate(blocks, axis=1)


def score_model(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def orient_z_by_val(df: pd.DataFrame, score: np.ndarray) -> tuple[np.ndarray, float]:
    val = df["split"].to_numpy() == "val"
    y_val = df.loc[val, "binary_label"].to_numpy(dtype=int)
    s_val = score[val]
    auc = roc_auc_score(y_val, s_val)
    if auc < 0.5:
        score = -score
        s_val = -s_val
        auc = 1.0 - auc
    return (score - float(np.mean(s_val))) / (float(np.std(s_val)) + 1e-12), float(auc)


def val_auc_weighted_group(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    parts = []
    weights = []
    for col in cols:
        z, auc = orient_z_by_val(df, df[col].to_numpy(float))
        parts.append(z)
        weights.append(max(auc - 0.5, 1e-3))
    return np.average(np.column_stack(parts), axis=1, weights=np.asarray(weights))


def train_biomed_scores(feature_dir: Path, seed: int) -> pd.DataFrame:
    meta = pd.read_csv(feature_dir / "features_by_view.csv")
    feats = np.load(feature_dir / "features_by_view.npz")["features"]
    specs = {
        "vlm_rbf001_c01__combined_panel__ecg_only": ("rbf", ["combined_panel", "ecg_only"]),
        "vlm_rbf001_c01__ecg_only__ecg_spectrogram": ("rbf", ["ecg_only", "ecg_spectrogram"]),
        "vlm_ridge100__combined_panel__ecg_spectrogram__pcg_logmel": (
            "ridge",
            ["combined_panel", "ecg_spectrogram", "pcg_logmel"],
        ),
        "vlm_ridge100__combined_panel__ecg_spectrogram": ("ridge", ["combined_panel", "ecg_spectrogram"]),
    }
    out = None
    for name, (model_kind, views) in specs.items():
        sample_meta, x = make_wide(meta, feats, views)
        train = sample_meta["split"].to_numpy() == "train"
        y = sample_meta["binary_label"].to_numpy(dtype=int)
        if model_kind == "rbf":
            model = make_pipeline(StandardScaler(), SVC(C=0.1, gamma=0.01, class_weight="balanced"))
        else:
            model = make_pipeline(StandardScaler(), RidgeClassifier(alpha=100.0, class_weight="balanced"))
        model.fit(x[train], y[train])
        if out is None:
            out = sample_meta.copy()
        out[name] = score_model(model, x)
    return out


def train_internvl_scores(feature_dir: Path, seed: int) -> pd.DataFrame:
    meta = pd.read_csv(feature_dir / "features_by_view.csv")
    feats = np.load(feature_dir / "features_by_view.npz")["features"]
    sample_meta_combo, x_combo = make_wide(meta, feats, ["combined_panel", "ecg_only"])
    sample_meta_panel, x_panel = make_wide(meta, feats, ["combined_panel"])
    sample_meta_ecg, x_ecg = make_wide(meta, feats, ["ecg_only"])
    train = sample_meta_combo["split"].to_numpy() == "train"
    y = sample_meta_combo["binary_label"].to_numpy(dtype=int)
    out = sample_meta_combo.copy()

    models = {
        "internvl_combo_logreg001": (
            sample_meta_combo,
            x_combo,
            make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000, random_state=seed)),
        ),
        "internvl_combo_ridge100": (
            sample_meta_combo,
            x_combo,
            make_pipeline(StandardScaler(), RidgeClassifier(alpha=100.0, class_weight="balanced")),
        ),
        "internvl_panel_ridge10": (
            sample_meta_panel,
            x_panel,
            make_pipeline(StandardScaler(), RidgeClassifier(alpha=10.0, class_weight="balanced")),
        ),
        "internvl_ecg_rbf": (
            sample_meta_ecg,
            x_ecg,
            make_pipeline(StandardScaler(), SVC(C=0.1, gamma=0.01, class_weight="balanced")),
        ),
    }
    for name, (_meta, x, model) in models.items():
        model.fit(x[train], y[train])
        out[name] = score_model(model, x)
    return out


def load_signal_score(output_root: Path, seed: int, directory: str, out_col: str) -> pd.DataFrame:
    path = output_root / directory.format(seed=seed) / "aligned_scores.csv"
    if not path.exists() and out_col == "sig_len2000":
        path = output_root / f"max_balanced_split_safe_signal_fusion_len2000_seed{seed}" / "aligned_scores.csv"
    if not path.exists() and out_col == "sig_len4000":
        path = output_root / f"max_balanced_split_safe_signal_fusion_seed{seed}" / "aligned_scores.csv"
    if not path.exists() and out_col == "sig_len6000":
        path = output_root / f"max_balanced_split_safe_signal_fusion_len6000_seed{seed}" / "aligned_scores.csv"
    if not path.exists() and out_col == "sig_middle":
        path = output_root / f"max_balanced_split_safe_signal_fusion_crop_middle_len4000_seed{seed}" / "aligned_scores.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)[["sample_id", "signal_split_safe"]].rename(columns={"signal_split_safe": out_col})


def z_with_val(df: pd.DataFrame, col: str, split: str) -> np.ndarray:
    val = df[df["split"] == "val"][col].to_numpy(float)
    target = df[df["split"] == split][col].to_numpy(float)
    return (target - float(np.mean(val))) / (float(np.std(val)) + 1e-12)


def evaluate_locked(df: pd.DataFrame) -> dict:
    val = df["split"].to_numpy() == "val"
    test = df["split"].to_numpy() == "test"
    # group hierarchy
    vlm_cols = [
        "vlm_rbf001_c01__combined_panel__ecg_only",
        "vlm_rbf001_c01__ecg_only__ecg_spectrogram",
        "vlm_ridge100__combined_panel__ecg_spectrogram__pcg_logmel",
        "vlm_ridge100__combined_panel__ecg_spectrogram",
    ]
    signal_cols = ["sig_len2000", "sig_len4000", "sig_len6000", "sig_middle"]
    internvl_cols = ["internvl_combo_ridge100", "internvl_panel_ridge10", "internvl_ecg_rbf"]
    df = df.copy()
    df["g_vlm"] = val_auc_weighted_group(df, vlm_cols)
    df["g_signal"] = val_auc_weighted_group(df, signal_cols)
    df["g_internvl"] = val_auc_weighted_group(df, internvl_cols)
    for col in ["g_vlm", "g_signal", "g_internvl"]:
        z, _ = orient_z_by_val(df, df[col].to_numpy(float))
        df[col + "_z"] = z
    df["hier_score"] = 0.75 * df["g_vlm_z"] + 1.0 * df["g_signal_z"] + 0.75 * df["g_internvl_z"]

    final_score = np.zeros(int(test.sum()), dtype=float)
    val_score = np.zeros(int(val.sum()), dtype=float)
    for col, weight in FIXED_RECIPE:
        val_values = df.loc[val, col].to_numpy(float)
        val_score += weight * ((val_values - val_values.mean()) / (val_values.std() + 1e-12))
        test_values = df.loc[test, col].to_numpy(float)
        final_score += weight * ((test_values - val_values.mean()) / (val_values.std() + 1e-12))
    y_val = df.loc[val, "binary_label"].to_numpy(dtype=int)
    y_test = df.loc[test, "binary_label"].to_numpy(dtype=int)
    return {
        "val_auc": float(roc_auc_score(y_val, val_score)),
        "test_auc": float(roc_auc_score(y_test, final_score)),
        "n_train": int((df["split"] == "train").sum()),
        "n_val": int(val.sum()),
        "n_test": int(test.sum()),
    }, df


def run(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_df = build_split(args.seed, args.train_per_class, args.val_per_class, args.test_per_class)
    (args.out_dir / f"seed{args.seed}_split.csv").write_text(seed_df.to_csv(index=False))

    biomed_dir = args.output_root / f"locked_biomed_featurebank_seed{args.seed}"
    internvl_dir = args.output_root / f"locked_internvl_featurebank_seed{args.seed}"
    if args.prepare_features or not (biomed_dir / "features_by_view.npz").exists():
        write_seed_feature_dir(seed_df, load_feature_bank("biomed", VIEWS_6), VIEWS_6, biomed_dir)
    if args.prepare_features or not (internvl_dir / "features_by_view.npz").exists():
        write_seed_feature_dir(seed_df, load_feature_bank("internvl", VIEWS_2), VIEWS_2, internvl_dir)

    if args.prepare_only:
        print(f"Prepared feature dirs for seed {args.seed}: {biomed_dir}, {internvl_dir}")
        return

    biomed = train_biomed_scores(biomed_dir, args.seed)
    internvl = train_internvl_scores(internvl_dir, args.seed)
    data = biomed.merge(internvl.drop(columns=["split", "binary_label", "label"]), on="sample_id", how="inner")
    signal_dirs = {
        "sig_len2000": "locked_signal_len2000_seed{seed}",
        "sig_len4000": "locked_signal_len4000_seed{seed}",
        "sig_len6000": "locked_signal_len6000_seed{seed}",
        "sig_middle": "locked_signal_middle_seed{seed}",
    }
    for col, directory in signal_dirs.items():
        data = data.merge(load_signal_score(args.output_root, args.seed, directory, col), on="sample_id", how="inner")
    hand = pd.read_csv(args.output_root / "handcrafted_rescue_3seed" / "handcrafted_feature_cache.csv")
    # train the frozen handcrafted RBF on this seed's train split.
    feature_cols = [c for c in hand.columns if c != "sample_id"]
    hand_df = data[["sample_id", "split", "binary_label", "label"]].merge(hand, on="sample_id", how="inner")
    train = hand_df["split"].to_numpy() == "train"
    x = hand_df[feature_cols].to_numpy(float)
    y = hand_df["binary_label"].to_numpy(dtype=int)
    hand_model = make_pipeline(StandardScaler(), SVC(C=0.3, gamma="scale", probability=True, class_weight="balanced", random_state=args.seed))
    hand_model.fit(x[train], y[train])
    hand_scores = hand_df[["sample_id"]].copy()
    hand_scores["hand_rbf_C0.3"] = hand_model.predict_proba(x)[:, 1]
    data = data.merge(hand_scores, on="sample_id", how="inner")

    metrics, scored = evaluate_locked(data)
    metrics["seed"] = args.seed
    metrics["recipe"] = repr(FIXED_RECIPE)
    scored.to_csv(args.out_dir / f"seed{args.seed}_locked_scores.csv", index=False)
    pd.DataFrame([metrics]).to_csv(args.out_dir / f"seed{args.seed}_locked_metrics.csv", index=False)
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-per-class", type=int, default=706)
    parser.add_argument("--val-per-class", type=int, default=130)
    parser.add_argument("--test-per-class", type=int, default=130)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT / "locked_extra_seed_eval")
    parser.add_argument("--prepare-features", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
