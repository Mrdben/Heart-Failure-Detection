#!/usr/bin/env python3
"""HFDetection: BiomedCLIP multiview embedding probe with late fusion."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import resource
import threading
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
import librosa
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import spectrogram
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from biomedclip_feature_probe import balanced_take, load_usable_reference, mps_memory_mb
from gated_late_fusion_torch import choose_group_split
from prepare_multiview import (
    plot_ecg_only,
    plot_pcg_spectrogram,
    plot_pcg_waveform,
)
from prepare_vlm_subset import ECG_DIR, ECG_FS, PCG_DIR, PCG_FS, load_pcg_mono, load_signal, plot_sample, zscore_clip


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "Models" / "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
OUTPUT_DIR = PROJECT_ROOT / "Output" / "100_biomedclip_multiview_probe"
VIEWS = ["combined_panel", "ecg_only", "pcg_waveform", "pcg_spectrogram"]
EXPERIMENTAL_VIEWS = ["ecg_spectrogram", "pcg_logmel"]


def peak_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return float(value) / (1024**2)
    return float(value) / 1024


class ResourceMonitor:
    def __init__(self, interval_seconds: float = 0.5):
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self.samples: list[dict] = []
        self._thread: threading.Thread | None = None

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
            "peak_rss_mb": max(float(peak_sample), peak_rss_mb()),
            **mps_memory_mb(),
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append({"time": time.time(), "peak_rss_mb": peak_rss_mb(), **mps_memory_mb()})
            self._stop.wait(self.interval_seconds)


def render_view(sample_id: str, raw_label: int, view: str, out_path: Path) -> None:
    if out_path.exists():
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if view == "combined_panel":
        plot_sample(sample_id, raw_label, out_path)
    elif view == "ecg_only":
        plot_ecg_only(sample_id, out_path)
    elif view == "pcg_waveform":
        plot_pcg_waveform(sample_id, out_path)
    elif view == "pcg_spectrogram":
        plot_pcg_spectrogram(sample_id, out_path)
    elif view == "ecg_spectrogram":
        plot_ecg_spectrogram(sample_id, out_path)
    elif view == "pcg_logmel":
        plot_pcg_logmel(sample_id, out_path)
    else:
        raise ValueError(f"Unknown view: {view}")


def plot_ecg_spectrogram(sample_id: str, out_path: Path) -> None:
    ecg = zscore_clip(load_signal(ECG_DIR / f"{sample_id}.mat"), clip=5.0).reshape(-1)
    seconds = min(8.0, ecg.size / ECG_FS)
    ecg = ecg[: int(seconds * ECG_FS)]
    freqs, times, spec = spectrogram(ecg, fs=ECG_FS, nperseg=512, noverlap=384)
    spec_db = 10 * np.log10(spec + 1e-10)
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    pcm = ax.pcolormesh(times, freqs, spec_db, shading="auto", cmap="viridis")
    ax.set_title("ECG time-frequency spectrogram", fontsize=13)
    ax.set_xlim(0, seconds)
    ax.set_ylim(0, 80)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Hz")
    fig.colorbar(pcm, ax=ax, label="dB", pad=0.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pcg_logmel(sample_id: str, out_path: Path) -> None:
    pcg = zscore_clip(load_pcg_mono(PCG_DIR / f"{sample_id}.mat"), clip=3.0).reshape(-1)
    seconds = min(8.0, pcg.size / PCG_FS)
    pcg = pcg[: int(seconds * PCG_FS)]
    mel = librosa.feature.melspectrogram(
        y=pcg.astype(np.float32),
        sr=PCG_FS,
        n_fft=512,
        hop_length=64,
        n_mels=96,
        fmin=20,
        fmax=400,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    img = librosa.display.specshow(
        mel_db,
        sr=PCG_FS,
        hop_length=64,
        x_axis="time",
        y_axis="mel",
        fmin=20,
        fmax=400,
        cmap="magma",
        ax=ax,
    )
    ax.set_title("PCG log-mel spectrogram", fontsize=13)
    ax.set_xlim(0, seconds)
    fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def build_manifest(args: argparse.Namespace) -> pd.DataFrame:
    df = load_usable_reference()
    y = df["binary_label"].to_numpy()
    groups = df["group_id"].to_numpy()
    train_idx, val_idx, test_idx, split_seed = choose_group_split(y, groups, args.seed)
    split_frames = [
        ("train", balanced_take(df, train_idx, args.train_per_class, args.seed)),
        ("val", balanced_take(df, val_idx, args.val_per_class, args.seed)),
        ("test", balanced_take(df, test_idx, args.test_per_class, args.seed)),
    ]

    rows = []
    for split, split_df in split_frames:
        for row in split_df.itertuples(index=False):
            base = {
                "split": split,
                "split_seed": int(split_seed),
                "sample_id": row.sample_id,
                "group_id": row.group_id,
                "raw_label": int(row.raw_label),
                "binary_label": int(row.binary_label),
                "label": row.label,
            }
            for view in args.views:
                image_path = args.output_dir / "images" / view / split / f"{row.sample_id}.png"
                render_view(row.sample_id, int(row.raw_label), view, image_path)
                rows.append(base | {"view": view, "image_path": str(image_path)})

    manifest = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output_dir / "manifest_multiview.csv", index=False)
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


def encode_views(manifest: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    feature_csv = args.output_dir / "features_by_view.csv"
    feature_npz = args.output_dir / "features_by_view.npz"
    if feature_csv.exists() and feature_npz.exists() and not args.force_recompute:
        return pd.read_csv(feature_csv)

    model, preprocess = load_biomedclip(args.device, args.output_dir)
    meta_rows = []
    features = []
    start = time.perf_counter()
    with torch.inference_mode():
        for i, row in enumerate(manifest.itertuples(index=False), start=1):
            image = preprocess(Image.open(row.image_path).convert("RGB")).unsqueeze(0).to(args.device)
            feat = model.encode_image(image)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            features.append(feat.cpu().numpy()[0].astype("float32"))
            meta_rows.append(
                {
                    "sample_id": row.sample_id,
                    "split": row.split,
                    "binary_label": int(row.binary_label),
                    "label": row.label,
                    "view": row.view,
                    "image_path": row.image_path,
                }
            )
            if i % 50 == 0 or i == len(manifest):
                print(f"Encoded {i}/{len(manifest)} view-images")
    feats = np.asarray(features, dtype="float32")
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(feature_csv, index=False)
    np.savez(feature_npz, features=feats)
    print(f"Feature extraction seconds: {time.perf_counter() - start:.1f}")
    return meta


def load_feature_matrix(args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(args.output_dir / "features_by_view.csv")
    feats = np.load(args.output_dir / "features_by_view.npz")["features"]
    return meta, feats


def make_wide_features(meta: pd.DataFrame, feats: np.ndarray, views: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    keep = meta["view"].isin(views).to_numpy()
    sub_meta = meta[keep].reset_index(drop=True)
    sub_feats = feats[keep]
    sample_order = (
        sub_meta[["sample_id", "split", "binary_label", "label"]]
        .drop_duplicates("sample_id")
        .reset_index(drop=True)
    )
    blocks = []
    for view in views:
        view_meta = sub_meta[sub_meta["view"] == view].reset_index(drop=True)
        view_feats = sub_feats[sub_meta["view"].to_numpy() == view]
        frame = view_meta[["sample_id"]].copy()
        frame["_row"] = np.arange(len(frame))
        aligned = sample_order[["sample_id"]].merge(frame, on="sample_id", how="left")
        if aligned["_row"].isna().any():
            raise ValueError(f"Missing view {view} for some samples")
        blocks.append(view_feats[aligned["_row"].to_numpy(dtype=int)])
    return sample_order, np.concatenate(blocks, axis=1)


def best_threshold_metrics(y_val, p_val, y_test, p_test) -> dict:
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.02, 0.98, 193):
        acc = accuracy_score(y_val, (p_val >= t).astype(int))
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    pred = (p_test >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "val_auc": float(roc_auc_score(y_val, p_val)),
        "test_auc": float(roc_auc_score(y_test, p_test)),
        "test_accuracy_0_50": float(accuracy_score(y_test, (p_test >= 0.5).astype(int))),
        "test_accuracy_tuned": float(accuracy_score(y_test, pred)),
        "best_val_threshold": best_t,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_probe(meta: pd.DataFrame, x: np.ndarray, views: list[str], args: argparse.Namespace) -> list[dict]:
    train = meta["split"].to_numpy() == "train"
    val = meta["split"].to_numpy() == "val"
    test = meta["split"].to_numpy() == "test"
    y = meta["binary_label"].to_numpy(dtype=int)
    rows = []
    for c in args.c_values:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=args.seed),
        )
        clf.fit(x[train], y[train])
        p_val = clf.predict_proba(x[val])[:, 1]
        p_test = clf.predict_proba(x[test])[:, 1]
        rows.append(
            {
                "views": "+".join(views),
                "n_views": len(views),
                "feature_dim": int(x.shape[1]),
                "C": c,
                **best_threshold_metrics(y[val], p_val, y[test], p_test),
            }
        )
    return rows


def view_combinations(views: list[str]) -> list[list[str]]:
    combos = []
    max_combo = min(3, len(views))
    for size in range(1, max_combo + 1):
        combos.extend([list(c) for c in itertools.combinations(views, size)])
    if len(views) > max_combo:
        combos.append(list(views))
    deduped = []
    seen = set()
    for combo in combos:
        combo = [v for v in combo if v in views]
        key = tuple(combo)
        if combo and key not in seen:
            seen.add(key)
            deduped.append(combo)
    return deduped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-per-class", type=int, default=30)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--test-per-class", type=int, default=10)
    parser.add_argument("--views", nargs="+", default=VIEWS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    monitor = ResourceMonitor()
    monitor.start()
    start = time.perf_counter()
    manifest = build_manifest(args)
    print(manifest.drop_duplicates("sample_id").groupby(["split", "label"]).size().to_string())
    encode_views(manifest, args)
    meta_long, feats_long = load_feature_matrix(args)

    rows = []
    for combo in view_combinations(args.views):
        sample_meta, x = make_wide_features(meta_long, feats_long, combo)
        rows.extend(train_probe(sample_meta, x, combo, args))
    results = pd.DataFrame(rows).sort_values(["test_auc", "val_auc"], ascending=False).reset_index(drop=True)
    results.to_csv(args.output_dir / "multiview_probe_results.csv", index=False)
    resource_summary = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "wall_seconds": float(time.perf_counter() - start),
        "n_samples": int(manifest["sample_id"].nunique()),
        "n_view_images": int(len(manifest)),
        "resources": monitor.stop(),
    }
    (args.output_dir / "resource_usage.json").write_text(json.dumps(resource_summary, indent=2))
    print(results.head(20).to_string(index=False))
    print(f"Saved outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
