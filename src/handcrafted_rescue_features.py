#!/usr/bin/env python3
"""Handcrafted ECG/PCG rescue features for HFDetection.

This branch is deliberately different from the VLM and neural signal student:
it extracts simple time/frequency statistics from raw ECG and PCG signals, fits
small classical classifiers on train, and tests whether their scores help late
fusion through validation-only calibration.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gated_late_fusion_torch import ECG_DIR, PCG_DIR
from rescue_weight_sweep import load_seed_scores


SEEDS = (7, 17, 21)


def safe_array(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.zeros(8, dtype=np.float32)
    return x


def basic_stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    x = safe_array(x)
    centered = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(centered * centered)))
    std = float(np.std(x) + 1e-12)
    zcr = float(np.mean(np.diff(np.signbit(centered)) != 0)) if len(x) > 1 else 0.0
    q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(std),
        f"{prefix}_rms": rms,
        f"{prefix}_mad": float(np.mean(np.abs(x - np.mean(x)))),
        f"{prefix}_ptp": float(np.ptp(x)),
        f"{prefix}_zcr": zcr,
        f"{prefix}_skew": float(np.nan_to_num(skew(x), nan=0.0)),
        f"{prefix}_kurt": float(np.nan_to_num(kurtosis(x), nan=0.0)),
        f"{prefix}_q01": float(q[0]),
        f"{prefix}_q05": float(q[1]),
        f"{prefix}_q25": float(q[2]),
        f"{prefix}_q50": float(q[3]),
        f"{prefix}_q75": float(q[4]),
        f"{prefix}_q95": float(q[5]),
        f"{prefix}_q99": float(q[6]),
    }


def bandpower_stats(x: np.ndarray, fs: float, bands: list[tuple[float, float]], prefix: str) -> dict[str, float]:
    x = safe_array(x)
    nperseg = min(len(x), 1024)
    if nperseg < 16:
        return {f"{prefix}_bp_{lo:g}_{hi:g}": 0.0 for lo, hi in bands}
    freqs, psd = welch(x - np.mean(x), fs=fs, nperseg=nperseg)
    total = float(np.trapezoid(psd, freqs) + 1e-12)
    out = {}
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        power = float(np.trapezoid(psd[mask], freqs[mask])) if mask.any() else 0.0
        out[f"{prefix}_bp_{lo:g}_{hi:g}"] = power
        out[f"{prefix}_relbp_{lo:g}_{hi:g}"] = power / total
    centroid = float(np.sum(freqs * psd) / (np.sum(psd) + 1e-12))
    out[f"{prefix}_spectral_centroid"] = centroid
    out[f"{prefix}_total_power"] = total
    return out


def window(x: np.ndarray, position: str) -> np.ndarray:
    x = np.asarray(x)
    if position == "full":
        return x
    n = len(x)
    crop_n = max(8, int(round(n * 0.75)))
    if position == "start":
        start = 0
    elif position == "middle":
        start = (n - crop_n) // 2
    elif position == "end":
        start = n - crop_n
    else:
        raise ValueError(position)
    return x[start : start + crop_n]


def extract_sample_features(sample_id: str) -> dict[str, float]:
    ecg = scipy.io.loadmat(ECG_DIR / f"{sample_id}.mat")["val"].astype("float32").reshape(-1)
    pcg_raw = scipy.io.loadmat(PCG_DIR / f"{sample_id}.mat")["val"].astype("float32")
    if pcg_raw.ndim == 1:
        pcg_raw = pcg_raw.reshape(-1, 1)

    row: dict[str, float] = {"sample_id": sample_id}
    for pos in ("full", "middle", "end"):
        e = window(ecg, pos)
        row.update(basic_stats(e, f"ecg_{pos}"))
        row.update(bandpower_stats(e, 2000.0, [(0.5, 5), (5, 15), (15, 40), (40, 100)], f"ecg_{pos}"))

        channel_features = []
        for channel in range(pcg_raw.shape[1]):
            p = window(pcg_raw[:, channel], pos)
            feats = {}
            feats.update(basic_stats(p, "pcg"))
            feats.update(bandpower_stats(p, 1000.0, [(20, 60), (60, 120), (120, 250), (250, 400)], "pcg"))
            channel_features.append(feats)
        keys = sorted(channel_features[0])
        values = np.asarray([[feats[k] for k in keys] for feats in channel_features], dtype=float)
        for idx, key in enumerate(keys):
            clean = key.replace("pcg_", f"pcg_{pos}_")
            row[f"{clean}_mean_ch"] = float(np.mean(values[:, idx]))
            row[f"{clean}_max_ch"] = float(np.max(values[:, idx]))
            row[f"{clean}_std_ch"] = float(np.std(values[:, idx]))
    return row


def build_feature_table(sample_ids: list[str], cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if set(sample_ids).issubset(set(cached["sample_id"])):
            return cached[cached["sample_id"].isin(sample_ids)].copy()
    rows = []
    start = time.perf_counter()
    for idx, sample_id in enumerate(sample_ids, 1):
        rows.append(extract_sample_features(sample_id))
        if idx % 200 == 0:
            print(f"extracted handcrafted features: {idx}/{len(sample_ids)}")
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"feature extraction seconds: {time.perf_counter() - start:.1f}")
    return df


def score_model(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def z_from_val(val: pd.Series | np.ndarray, target: pd.Series | np.ndarray) -> np.ndarray:
    val_arr = np.asarray(val, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    return (target_arr - float(np.mean(val_arr))) / (float(np.std(val_arr)) + 1e-12)


def evaluate_seed(seed_df: pd.DataFrame, features: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = seed_df.merge(features, on="sample_id", how="inner")
    feature_cols = [c for c in features.columns if c != "sample_id"]
    train = df["split"].to_numpy() == "train"
    val = df["split"].to_numpy() == "val"
    test = df["split"].to_numpy() == "test"
    y = df["binary_label"].to_numpy(dtype=int)
    x = df[feature_cols].to_numpy(dtype=float)

    models = {
        "hand_logreg_C0.03": make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=10000)),
        "hand_logreg_C0.1": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=10000)),
        "hand_ridge_a10": make_pipeline(StandardScaler(), RidgeClassifier(alpha=10.0)),
        "hand_rbf_C0.3": make_pipeline(StandardScaler(), SVC(C=0.3, gamma="scale", probability=True, random_state=seed)),
        "hand_extra_trees": ExtraTreesClassifier(
            n_estimators=400, max_depth=5, min_samples_leaf=8, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "hand_rf": RandomForestClassifier(
            n_estimators=400, max_depth=6, min_samples_leaf=8, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "hand_histgb": HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.03, max_leaf_nodes=8, l2_regularization=1.0, random_state=seed
        ),
    }
    score_df = df[["sample_id", "split", "binary_label", "label", "hier_score"]].copy()
    metric_rows = []
    for name, model in models.items():
        model.fit(x[train], y[train])
        score = score_model(model, x)
        score_df[name] = score
        metric_rows.append(
            {
                "seed": seed,
                "method": name,
                "val_auc": roc_auc_score(y[val], score[val]),
                "test_auc": roc_auc_score(y[test], score[test]),
            }
        )

    # Conservative val-calibrated fusions with the current hierarchical score.
    hand_cols = [c for c in score_df.columns if c.startswith("hand_")]
    for hand_col in hand_cols:
        h_val = z_from_val(score_df.loc[val, "hier_score"], score_df.loc[val, "hier_score"])
        h_test = z_from_val(score_df.loc[val, "hier_score"], score_df.loc[test, "hier_score"])
        s_val = z_from_val(score_df.loc[val, hand_col], score_df.loc[val, hand_col])
        s_test = z_from_val(score_df.loc[val, hand_col], score_df.loc[test, hand_col])
        for weight in (-0.3, -0.2, -0.1, 0.1, 0.2, 0.3):
            metric_rows.append(
                {
                    "seed": seed,
                    "method": f"hier_plus_{hand_col}_w{weight:+g}",
                    "val_auc": roc_auc_score(y[val], h_val + weight * s_val),
                    "test_auc": roc_auc_score(y[test], h_test + weight * s_test),
                }
            )
    return score_df, pd.DataFrame(metric_rows)


def run(output_root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_scores = {seed: load_seed_scores(output_root, seed) for seed in SEEDS}
    all_sample_ids = sorted(set().union(*[set(df["sample_id"]) for df in seed_scores.values()]))
    features = build_feature_table(all_sample_ids, out_dir / "handcrafted_feature_cache.csv")

    metric_tables = []
    for seed, seed_df in seed_scores.items():
        score_df, metrics = evaluate_seed(seed_df, features, seed)
        score_df.to_csv(out_dir / f"seed{seed}_handcrafted_scores.csv", index=False)
        metric_tables.append(metrics)

    per_seed = pd.concat(metric_tables, ignore_index=True)
    per_seed.to_csv(out_dir / "per_seed_handcrafted_rescue_results.csv", index=False)
    aggregate = (
        per_seed.groupby("method")
        .agg(
            mean_val_auc=("val_auc", "mean"),
            mean_test_auc=("test_auc", "mean"),
            min_test_auc=("test_auc", "min"),
            max_test_auc=("test_auc", "max"),
            std_test_auc=("test_auc", "std"),
            n=("seed", "count"),
        )
        .reset_index()
        .sort_values("mean_test_auc", ascending=False)
    )
    aggregate.to_csv(out_dir / "aggregate_handcrafted_rescue_results.csv", index=False)
    (out_dir / "settings.json").write_text(json.dumps({"n_features": len(features.columns) - 1}, indent=2))
    print(aggregate.head(25).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("Output"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Output/handcrafted_rescue_3seed"),
    )
    args = parser.parse_args()
    run(args.output_root, args.out_dir)


if __name__ == "__main__":
    main()
