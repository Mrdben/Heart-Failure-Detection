#!/usr/bin/env python3
"""Create a balanced ECG/PCG image subset for VLM benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import spectrogram


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Data" / "data"
REF_CSV = DATA_ROOT / "Reference_aug.csv"
ECG_DIR = DATA_ROOT / "ECG_2000hz_aug"
PCG_DIR = DATA_ROOT / "PCG_1000hz_aug"
OUTPUT_ROOT = PROJECT_ROOT / "Output" / "vlm_benchmark_subset"

ECG_FS = 2000
PCG_FS = 1000


def load_signal(path: Path) -> np.ndarray:
    data = loadmat(path)
    if "val" not in data:
        raise KeyError(f"{path} does not contain expected 'val' key")
    x = np.asarray(data["val"], dtype=np.float32)
    return np.squeeze(x)


def zscore_clip(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - np.nanmean(x)
    std = float(np.nanstd(x))
    if std > 1e-8:
        x = x / std
    return np.clip(x, -clip, clip)


def load_pcg_mono(path: Path) -> np.ndarray:
    pcg = load_signal(path)
    if pcg.ndim == 2:
        pcg = pcg[:, 0]
    return pcg


def label_name(raw_label: int) -> str:
    return "normal" if int(raw_label) == -1 else "abnormal"


def select_balanced_subset(per_class: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(REF_CSV, header=None, names=["sample_id", "raw_label"])
    df["label"] = df["raw_label"].map(label_name)
    df["binary_label"] = (df["raw_label"] == 1).astype(int)
    df["group_id"] = df["sample_id"].str.replace(r"_\d+$", "", regex=True)

    usable = []
    for row in df.itertuples(index=False):
        if (ECG_DIR / f"{row.sample_id}.mat").exists() and (PCG_DIR / f"{row.sample_id}.mat").exists():
            usable.append(row)
    usable_df = pd.DataFrame(usable)

    parts = []
    for label in ["normal", "abnormal"]:
        class_df = usable_df[usable_df["label"] == label]
        if len(class_df) < per_class:
            raise ValueError(f"Only {len(class_df)} usable {label} samples, requested {per_class}")
        parts.append(class_df.sample(n=per_class, random_state=seed))

    subset = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return subset


def plot_sample(sample_id: str, raw_label: int, out_path: Path) -> None:
    ecg = zscore_clip(load_signal(ECG_DIR / f"{sample_id}.mat"), clip=5.0)
    if ecg.ndim != 1:
        ecg = ecg.reshape(-1)

    pcg = zscore_clip(load_pcg_mono(PCG_DIR / f"{sample_id}.mat"), clip=3.0)
    t_ecg = np.arange(ecg.size) / ECG_FS
    t_pcg = np.arange(pcg.size) / PCG_FS
    freqs, times, spec = spectrogram(pcg, fs=PCG_FS, nperseg=256, noverlap=192)
    spec_db = 10 * np.log10(spec + 1e-10)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 7.2),
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.25]},
        constrained_layout=True,
    )
    fig.patch.set_facecolor("white")

    axes[0].plot(t_ecg, ecg, color="#1f5fbf", linewidth=0.8)
    axes[0].set_title("ECG waveform", fontsize=12)
    axes[0].set_xlim(0, min(8, t_ecg[-1]))
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, color="#d8dde6", linewidth=0.5)

    axes[1].plot(t_pcg, pcg, color="#1b7f5a", linewidth=0.8)
    axes[1].set_title("PCG waveform", fontsize=12)
    axes[1].set_xlim(0, min(8, t_pcg[-1]))
    axes[1].set_ylabel("z-score")
    axes[1].grid(True, color="#d8dde6", linewidth=0.5)

    pcm = axes[2].pcolormesh(times, freqs, spec_db, shading="auto", cmap="magma")
    axes[2].set_title("PCG spectrogram", fontsize=12)
    axes[2].set_xlim(0, min(8, times[-1]))
    axes[2].set_ylim(0, 250)
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Hz")
    fig.colorbar(pcm, ax=axes[2], label="dB", pad=0.01)

    fig.suptitle(f"MITHSDB ECG+PCG sample {sample_id}", fontsize=14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    subset = select_balanced_subset(args.per_class, args.seed)
    images_dir = args.out_dir / "images"
    rows = []

    for row in subset.itertuples(index=False):
        image_path = images_dir / f"{row.sample_id}.png"
        plot_sample(row.sample_id, int(row.raw_label), image_path)
        rows.append(
            {
                "sample_id": row.sample_id,
                "group_id": row.group_id,
                "raw_label": int(row.raw_label),
                "binary_label": int(row.binary_label),
                "label": row.label,
                "image_path": str(image_path),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    print(f"Wrote {len(rows)} images")
    print(f"Manifest: {manifest_path}")
    print(pd.DataFrame(rows)["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
