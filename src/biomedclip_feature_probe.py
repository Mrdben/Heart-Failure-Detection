#!/usr/bin/env python3
"""Frozen BiomedCLIP feature transfer probe for ECG/PCG diagnostic panels."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from gated_late_fusion_torch import REF_CSV, choose_group_split, group_id
from prepare_vlm_subset import ECG_DIR, PCG_DIR, label_name, plot_sample


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "Models" / "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
OUTPUT_DIR = PROJECT_ROOT / "Output" / "biomedclip_feature_probe"


def rss_to_mb(value: int | float) -> float:
    if platform.system() == "Darwin":
        return float(value) / (1024**2)
    return float(value) / 1024


def peak_rss_mb() -> float:
    return rss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def mps_memory_mb() -> dict:
    if not torch.backends.mps.is_available():
        return {}
    stats = {}
    for name in ["current_allocated_memory", "driver_allocated_memory"]:
        fn = getattr(torch.mps, name, None)
        if fn is not None:
            try:
                stats[f"mps_{name}_mb"] = float(fn()) / (1024**2)
            except RuntimeError:
                pass
    return stats


class ResourceMonitor:
    def __init__(self, interval_seconds: float = 1.0):
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict] = []

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        peak_sample = max((s["peak_rss_mb"] for s in self.samples), default=peak_rss_mb())
        return {
            "sample_count": len(self.samples),
            "peak_rss_mb": max(peak_sample, peak_rss_mb()),
            **mps_memory_mb(),
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append({"time": time.time(), "peak_rss_mb": peak_rss_mb(), **mps_memory_mb()})
            self._stop.wait(self.interval_seconds)


def sample_power_best_effort() -> dict:
    if platform.system() != "Darwin":
        return {"power_measurement": "not_available", "reason": "powermetrics is macOS-only"}
    try:
        completed = subprocess.run(
            ["powermetrics", "--samplers", "cpu_power,gpu_power", "-n", "1", "-i", "1000"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"power_measurement": "not_available", "reason": str(exc)}
    if completed.returncode != 0:
        return {
            "power_measurement": "not_available",
            "reason": completed.stderr.strip()[:500] or f"powermetrics exited {completed.returncode}",
        }
    lines = [line.strip() for line in completed.stdout.splitlines()]
    useful = [line for line in lines if "Power" in line or "energy" in line.lower()]
    return {"power_measurement": "powermetrics_snapshot", "lines": useful[:30]}


def load_usable_reference() -> pd.DataFrame:
    df = pd.read_csv(REF_CSV, header=None, names=["sample_id", "raw_label"])
    df["binary_label"] = (df["raw_label"] == 1).astype(int)
    df["label"] = df["raw_label"].map(label_name)
    df["group_id"] = df["sample_id"].map(group_id)
    usable = df[
        df["sample_id"].map(lambda s: (ECG_DIR / f"{s}.mat").exists() and (PCG_DIR / f"{s}.mat").exists())
    ].copy()
    return usable.reset_index(drop=True)


def balanced_take(df: pd.DataFrame, idx: np.ndarray, per_class: int, seed: int) -> pd.DataFrame:
    split_df = df.iloc[idx].copy()
    parts = []
    for label in [0, 1]:
        class_df = split_df[split_df["binary_label"] == label]
        n = min(per_class, len(class_df))
        parts.append(class_df.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_manifest(args: argparse.Namespace) -> pd.DataFrame:
    df = load_usable_reference()
    y = df["binary_label"].to_numpy()
    groups = df["group_id"].to_numpy()
    train_idx, val_idx, test_idx, split_seed = choose_group_split(y, groups, args.seed)

    splits = [
        ("train", balanced_take(df, train_idx, args.train_per_class, args.seed)),
        ("val", balanced_take(df, val_idx, args.val_per_class, args.seed)),
        ("test", balanced_take(df, test_idx, args.test_per_class, args.seed)),
    ]

    rows = []
    image_dir = args.output_dir / "images"
    for split, split_df in splits:
        for row in split_df.itertuples(index=False):
            image_path = image_dir / split / f"{row.sample_id}.png"
            if not image_path.exists():
                plot_sample(row.sample_id, int(row.raw_label), image_path)
            rows.append(
                {
                    "split": split,
                    "split_seed": int(split_seed),
                    "sample_id": row.sample_id,
                    "group_id": row.group_id,
                    "raw_label": int(row.raw_label),
                    "binary_label": int(row.binary_label),
                    "label": row.label,
                    "image_path": str(image_path),
                }
            )

    manifest = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    return manifest


def load_biomedclip(device: str, output_dir: Path):
    cfg = json.loads((MODEL_DIR / "open_clip_config.json").read_text())
    cfg["model_cfg"]["text_cfg"]["hf_model_name"] = str(MODEL_DIR)
    cfg["model_cfg"]["text_cfg"]["hf_tokenizer_name"] = str(MODEL_DIR)
    local_cfg = output_dir / "biomedclip_local.json"
    local_cfg.write_text(json.dumps(cfg["model_cfg"], indent=2))
    open_clip.add_model_config(str(output_dir))
    model, _, preprocess = open_clip.create_model_and_transforms(
        "biomedclip_local",
        pretrained=str(MODEL_DIR / "open_clip_pytorch_model.bin"),
        device=device,
        pretrained_text=False,
        image_mean=tuple(cfg["preprocess_cfg"]["mean"]),
        image_std=tuple(cfg["preprocess_cfg"]["std"]),
    )
    model.eval()
    return model, preprocess


def encode_images(manifest: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features_path = args.output_dir / "biomedclip_features.npz"
    if features_path.exists() and not args.force_recompute:
        cached = np.load(features_path, allow_pickle=True)
        return cached["features"], cached["labels"], cached["splits"]

    device = args.device
    model, preprocess = load_biomedclip(device, args.output_dir)
    features = []
    labels = []
    splits = []
    start = time.perf_counter()
    with torch.inference_mode():
        for i, row in enumerate(manifest.itertuples(index=False), start=1):
            image = preprocess(Image.open(row.image_path).convert("RGB")).unsqueeze(0).to(device)
            feat = model.encode_image(image)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            features.append(feat.cpu().numpy()[0].astype("float32"))
            labels.append(int(row.binary_label))
            splits.append(row.split)
            if i % 25 == 0 or i == len(manifest):
                print(f"Encoded {i}/{len(manifest)} images")
    features_arr = np.asarray(features, dtype="float32")
    labels_arr = np.asarray(labels, dtype="int64")
    splits_arr = np.asarray(splits)
    np.savez(features_path, features=features_arr, labels=labels_arr, splits=splits_arr)
    print(f"Feature extraction seconds: {time.perf_counter() - start:.1f}")
    return features_arr, labels_arr, splits_arr


def metrics_at_best_val_threshold(y_val, p_val, y_test, p_test) -> dict:
    best_t, best_acc = 0.5, -1.0
    for t in np.arange(0.05, 0.951, 0.005):
        acc = accuracy_score(y_val, (p_val >= t).astype(int))
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    pred = (p_test >= best_t).astype(int)
    return {
        "val_auc": float(roc_auc_score(y_val, p_val)),
        "test_auc": float(roc_auc_score(y_test, p_test)),
        "test_accuracy_0_50": float(accuracy_score(y_test, (p_test >= 0.5).astype(int))),
        "test_accuracy_tuned": float(accuracy_score(y_test, pred)),
        "best_val_threshold": best_t,
        "confusion_matrix_tuned": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def run_linear_probe(features: np.ndarray, labels: np.ndarray, splits: np.ndarray, args: argparse.Namespace) -> pd.DataFrame:
    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_mask])
    x_val = scaler.transform(features[val_mask])
    x_test = scaler.transform(features[test_mask])
    y_train, y_val, y_test = labels[train_mask], labels[val_mask], labels[test_mask]

    rows = []
    for c in args.c_values:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=args.seed)
        clf.fit(x_train, y_train)
        p_val = clf.predict_proba(x_val)[:, 1]
        p_test = clf.predict_proba(x_test)[:, 1]
        rows.append({"C": c, **metrics_at_best_val_threshold(y_val, p_val, y_test, p_test)})

    results = pd.DataFrame(rows).sort_values(["val_auc", "test_auc"], ascending=False).reset_index(drop=True)
    results.to_csv(args.output_dir / "linear_probe_results.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-per-class", type=int, default=80)
    parser.add_argument("--val-per-class", type=int, default=25)
    parser.add_argument("--test-per-class", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--measure-power", action="store_true")
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    monitor = ResourceMonitor()
    monitor.start()
    start = time.perf_counter()
    power_before = sample_power_best_effort() if args.measure_power else {"power_measurement": "not_requested"}
    manifest = build_manifest(args)
    print(manifest.groupby(["split", "label"]).size().to_string())
    features, labels, splits = encode_images(manifest, args)
    results = run_linear_probe(features, labels, splits, args)
    power_after = sample_power_best_effort() if args.measure_power else {"power_measurement": "not_requested"}
    resource_summary = {
        "settings": vars(args) | {"output_dir": str(args.output_dir)},
        "wall_seconds": float(time.perf_counter() - start),
        "n_images": int(len(manifest)),
        "feature_dim": int(features.shape[1]),
        "resources": monitor.stop(),
        "power_before": power_before,
        "power_after": power_after,
    }
    (args.output_dir / "resource_usage.json").write_text(json.dumps(resource_summary, indent=2))
    print(results.to_string(index=False))
    print(f"Saved outputs to {args.output_dir}")
    print(f"Saved resource usage to {args.output_dir / 'resource_usage.json'}")


if __name__ == "__main__":
    main()
