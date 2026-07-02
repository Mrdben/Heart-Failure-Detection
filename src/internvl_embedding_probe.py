#!/usr/bin/env python3
"""HFDetection: use local InternVL as an image embedding extractor.

This is intentionally different from prompt scoring. InternVL only produces
vision embeddings; split-safe sklearn heads learn the abnormal/normal boundary.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from transformers import AutoModel, AutoTokenizer

from internvl_score_prompt import load_pixel_values, mps_allocated_bytes


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "Models" / "InternVL3-1B"
DEFAULT_MULTIVIEW_DIR = PROJECT_ROOT / "Output" / "max_balanced_biomedclip_6views_seed17"
DEFAULT_OUT_DIR = PROJECT_ROOT / "Output" / "internvl3_embedding_probe_seed17"
DEFAULT_VIEWS = ["combined_panel", "ecg_only"]


def peak_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return float(value) / (1024**2)
    return float(value) / 1024


def mps_mb() -> float | None:
    value = mps_allocated_bytes()
    return None if value is None else float(value) / (1024**2)


def balanced_limit(df: pd.DataFrame, split: str, per_class: int | None, seed: int) -> pd.DataFrame:
    sub = df[df["split"] == split].drop_duplicates("sample_id").copy()
    if per_class is None:
        return sub
    parts = []
    for label in [0, 1]:
        label_df = sub[sub["binary_label"] == label]
        parts.append(label_df.sample(n=min(per_class, len(label_df)), random_state=seed + label))
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_manifest(args: argparse.Namespace) -> pd.DataFrame:
    manifest = pd.read_csv(args.multiview_dir / "manifest_multiview.csv")
    if args.views:
        manifest = manifest[manifest["view"].isin(args.views)].copy()
    sample_frames = [
        balanced_limit(manifest, "train", args.train_per_class, args.seed),
        balanced_limit(manifest, "val", args.val_per_class, args.seed),
        balanced_limit(manifest, "test", args.test_per_class, args.seed),
    ]
    sample_order = pd.concat(sample_frames, ignore_index=True)
    keep_ids = set(sample_order["sample_id"])
    manifest = manifest[manifest["sample_id"].isin(keep_ids)].copy()
    manifest["image_path"] = manifest["image_path"].map(
        lambda p: str((PROJECT_ROOT / p).resolve()) if not str(p).startswith("/") else str(p)
    )
    manifest = manifest.merge(
        sample_order[["sample_id"]].assign(_order=np.arange(len(sample_order))),
        on="sample_id",
        how="left",
    ).sort_values(["_order", "view"])
    manifest = manifest.drop(columns=["_order"]).reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out_dir / "manifest_multiview.csv", index=False)
    return manifest


def encode_manifest(manifest: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, dict]:
    feature_csv = args.out_dir / "features_by_view.csv"
    feature_npz = args.out_dir / "features_by_view.npz"
    resource_json = args.out_dir / "resource_usage.json"
    if feature_csv.exists() and feature_npz.exists() and not args.force_recompute:
        return pd.read_csv(feature_csv), np.load(feature_npz)["features"], json.loads(resource_json.read_text())

    _ = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.float16 if args.device == "mps" else torch.float32,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
    ).eval()
    model.to(args.device)

    features = []
    rows = []
    start = time.perf_counter()
    peak_mps = mps_mb() or 0.0
    with torch.inference_mode():
        for i, row in enumerate(manifest.itertuples(index=False), start=1):
            pixels = load_pixel_values(row.image_path).to(args.device)
            if args.device == "mps":
                pixels = pixels.to(torch.float16)
            embeds = model.extract_feature(pixels)
            if args.pool == "mean":
                feat = embeds.mean(dim=1)
            elif args.pool == "mean_max":
                feat = torch.cat([embeds.mean(dim=1), embeds.amax(dim=1)], dim=1)
            else:
                raise ValueError(f"Unknown pool: {args.pool}")
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            features.append(feat.cpu().numpy()[0].astype("float32"))
            rows.append(
                {
                    "sample_id": row.sample_id,
                    "split": row.split,
                    "binary_label": int(row.binary_label),
                    "label": row.label,
                    "view": row.view,
                    "image_path": row.image_path,
                }
            )
            peak_mps = max(peak_mps, mps_mb() or 0.0)
            if i % 50 == 0 or i == len(manifest):
                print(f"Encoded {i}/{len(manifest)} view-images")

    meta = pd.DataFrame(rows)
    feats = np.asarray(features, dtype="float32")
    meta.to_csv(feature_csv, index=False)
    np.savez_compressed(feature_npz, features=feats)
    usage = {
        "seconds": time.perf_counter() - start,
        "seconds_per_view_image": (time.perf_counter() - start) / max(1, len(manifest)),
        "peak_rss_mb": peak_rss_mb(),
        "peak_mps_mb": peak_mps,
        "device": args.device,
        "pool": args.pool,
        "n_view_images": int(len(manifest)),
    }
    resource_json.write_text(json.dumps(usage, indent=2))
    return meta, feats, usage


def make_wide(meta: pd.DataFrame, feats: np.ndarray, views: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    sample_meta = meta[["sample_id", "split", "binary_label", "label"]].drop_duplicates("sample_id").reset_index(drop=True)
    blocks = []
    for view in views:
        mask = meta["view"].to_numpy() == view
        view_meta = meta[mask].reset_index(drop=True)
        view_feats = feats[mask]
        rows = view_meta[["sample_id"]].assign(_row=np.arange(len(view_meta)))
        aligned = sample_meta[["sample_id"]].merge(rows, on="sample_id", how="left")
        if aligned["_row"].isna().any():
            raise ValueError(f"Missing view {view}")
        blocks.append(view_feats[aligned["_row"].to_numpy(dtype=int)])
    return sample_meta, np.concatenate(blocks, axis=1)


def score_model(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def threshold_metrics(y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray, p_test: np.ndarray) -> dict:
    best_t, best_acc = 0.0, -1.0
    for t in np.quantile(p_val, np.linspace(0.02, 0.98, 193)):
        pred = (p_val >= t).astype(int)
        acc = accuracy_score(y_val, pred)
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    pred_test = (p_test >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred_test, labels=[0, 1]).ravel()
    return {
        "val_auc": float(roc_auc_score(y_val, p_val)),
        "test_auc": float(roc_auc_score(y_test, p_test)),
        "test_accuracy_tuned": float(accuracy_score(y_test, pred_test)),
        "threshold": best_t,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fit_heads(sample_meta: pd.DataFrame, x: np.ndarray, views: list[str], seed: int) -> list[dict]:
    split = sample_meta["split"].to_numpy()
    y = sample_meta["binary_label"].to_numpy(dtype=int)
    train, val, test = split == "train", split == "val", split == "test"
    heads = {
        "ridge10": make_pipeline(StandardScaler(), RidgeClassifier(alpha=10.0, class_weight="balanced")),
        "ridge100": make_pipeline(StandardScaler(), RidgeClassifier(alpha=100.0, class_weight="balanced")),
        "logregC001": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000, random_state=seed)
        ),
        "logregC003": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000, random_state=seed)
        ),
        "rbf001_c01": make_pipeline(StandardScaler(), SVC(C=0.1, gamma=0.01, class_weight="balanced")),
    }
    rows = []
    for name, model in heads.items():
        model.fit(x[train], y[train])
        p_val = score_model(model, x[val])
        p_test = score_model(model, x[test])
        rows.append(
            {
                "head": name,
                "views": "+".join(views),
                "n_views": len(views),
                "feature_dim": int(x.shape[1]),
                **threshold_metrics(y[val], p_val, y[test], p_test),
            }
        )
    return rows


def view_combinations(views: list[str]) -> list[list[str]]:
    combos = []
    for size in range(1, min(3, len(views)) + 1):
        combos.extend([list(c) for c in itertools.combinations(views, size)])
    if len(views) > 3:
        combos.append(list(views))
    return combos


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multiview-dir", type=Path, default=DEFAULT_MULTIVIEW_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-per-class", type=int, default=100)
    parser.add_argument("--val-per-class", type=int, default=50)
    parser.add_argument("--test-per-class", type=int, default=50)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--pool", choices=["mean", "mean_max"], default="mean")
    parser.add_argument("--force-recompute", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args)
    print(manifest.drop_duplicates("sample_id").groupby(["split", "label"]).size().to_string())
    meta, feats, usage = encode_manifest(manifest, args)
    rows = []
    for views in view_combinations(args.views):
        sample_meta, x = make_wide(meta, feats, views)
        rows.extend(fit_heads(sample_meta, x, views, args.seed))
    results = pd.DataFrame(rows).sort_values(["test_auc", "val_auc"], ascending=False)
    results.to_csv(args.out_dir / "internvl_embedding_head_results.csv", index=False)
    print(results.to_string(index=False))
    print(json.dumps(usage, indent=2))
    print(f"Saved outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
