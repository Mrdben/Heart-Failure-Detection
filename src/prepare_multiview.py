#!/usr/bin/env python3
"""Prepare ECG/PCG multiview images for HFDetection VLM late fusion."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import spectrogram

from prepare_vlm_subset import ECG_DIR, ECG_FS, PCG_DIR, PCG_FS, load_pcg_mono, load_signal, zscore_clip


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MANIFEST = PROJECT_ROOT / "Output" / "vlm_benchmark_subset" / "manifest.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "Output" / "step4_multiview"

VIEWS = ["ecg_only", "pcg_waveform", "pcg_spectrogram", "combined_panel"]


def plot_ecg_only(sample_id: str, out_path: Path) -> None:
    ecg = zscore_clip(load_signal(ECG_DIR / f"{sample_id}.mat"), clip=5.0).reshape(-1)
    seconds = min(8.0, ecg.size / ECG_FS)
    n = int(seconds * ECG_FS)
    t = np.arange(n) / ECG_FS
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.plot(t, ecg[:n], color="#1f5fbf", linewidth=0.85)
    ax.set_title("ECG waveform", fontsize=13)
    ax.set_xlim(0, seconds)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("z-score")
    ax.grid(True, color="#d8dde6", linewidth=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pcg_waveform(sample_id: str, out_path: Path) -> None:
    pcg = zscore_clip(load_pcg_mono(PCG_DIR / f"{sample_id}.mat"), clip=3.0).reshape(-1)
    seconds = min(8.0, pcg.size / PCG_FS)
    n = int(seconds * PCG_FS)
    t = np.arange(n) / PCG_FS
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.plot(t, pcg[:n], color="#1b7f5a", linewidth=0.85)
    ax.set_title("PCG waveform", fontsize=13)
    ax.set_xlim(0, seconds)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("z-score")
    ax.grid(True, color="#d8dde6", linewidth=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pcg_spectrogram(sample_id: str, out_path: Path) -> None:
    pcg = zscore_clip(load_pcg_mono(PCG_DIR / f"{sample_id}.mat"), clip=3.0).reshape(-1)
    seconds = min(8.0, pcg.size / PCG_FS)
    n = int(seconds * PCG_FS)
    pcg = pcg[:n]
    freqs, times, spec = spectrogram(pcg, fs=PCG_FS, nperseg=256, noverlap=192)
    spec_db = 10 * np.log10(spec + 1e-10)
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    pcm = ax.pcolormesh(times, freqs, spec_db, shading="auto", cmap="magma")
    ax.set_title("PCG spectrogram", fontsize=13)
    ax.set_xlim(0, seconds)
    ax.set_ylim(0, 350)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Hz")
    fig.colorbar(pcm, ax=ax, label="dB", pad=0.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def copy_combined_panel(row: pd.Series, out_path: Path) -> None:
    src = Path(row["image_path"])
    if not src.exists():
        raise FileNotFoundError(src)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        out_path.write_bytes(src.read_bytes())


def render_view(view: str, row: pd.Series, out_path: Path) -> None:
    if out_path.exists():
        return
    sample_id = row["sample_id"]
    if view == "ecg_only":
        plot_ecg_only(sample_id, out_path)
    elif view == "pcg_waveform":
        plot_pcg_waveform(sample_id, out_path)
    elif view == "pcg_spectrogram":
        plot_pcg_spectrogram(sample_id, out_path)
    elif view == "combined_panel":
        copy_combined_panel(row, out_path)
    else:
        raise ValueError(f"Unknown view: {view}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--views", nargs="*", default=VIEWS)
    args = parser.parse_args()

    base = pd.read_csv(args.base_manifest)
    all_rows = []
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for view in args.views:
        view_rows = []
        for i, row in base.iterrows():
            out_path = args.out_dir / "images" / view / f"{row['sample_id']}.png"
            render_view(view, row, out_path)
            result = row.to_dict()
            result["view"] = view
            result["image_path"] = str(out_path)
            view_rows.append(result)
            all_rows.append(result)
            if (i + 1) % 20 == 0 or (i + 1) == len(base):
                print(f"Prepared {view}: {i + 1}/{len(base)}")
        pd.DataFrame(view_rows).to_csv(args.out_dir / f"manifest_{view}.csv", index=False)

    pd.DataFrame(all_rows).to_csv(args.out_dir / "manifest_multiview_long.csv", index=False)
    print(f"Wrote manifests and images to {args.out_dir}")


if __name__ == "__main__":
    main()
