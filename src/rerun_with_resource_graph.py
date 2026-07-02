#!/usr/bin/env python3
"""Rerun the locked HFDetection model and plot resource usage.

This wrapper keeps the modeling script unchanged. It launches each seed as a
subprocess, samples CPU/RSS with psutil, then builds a compact Matplotlib report
from the new metrics and resource traces.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = PROJECT_ROOT / "src" / "locked_seed_eval.py"
DEFAULT_OUT = PROJECT_ROOT / "Output" / "locked_rerun_resource_20260702"
SEEDS = [7, 17, 21, 42, 99]


def child_processes(proc: psutil.Process) -> list[psutil.Process]:
    try:
        return [proc, *proc.children(recursive=True)]
    except psutil.Error:
        return [proc]


def sample_tree(proc: psutil.Process) -> dict[str, float]:
    rss = 0
    cpu = 0.0
    for item in child_processes(proc):
        try:
            info = item.memory_info()
            rss += info.rss
            cpu += item.cpu_percent(interval=None)
        except psutil.Error:
            continue
    return {"rss_mb": rss / (1024**2), "cpu_percent": cpu}


def run_seed(seed: int, out_dir: Path, interval: float, prepare_features: bool) -> tuple[dict, pd.DataFrame]:
    cmd = [
        sys.executable,
        str(MODEL_SCRIPT),
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir),
    ]
    if prepare_features:
        cmd.append("--prepare-features")

    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    ps_proc = psutil.Process(proc.pid)
    ps_proc.cpu_percent(interval=None)
    rows = []
    stdout_lines: list[str] = []

    while proc.poll() is None:
        snap = sample_tree(ps_proc)
        rows.append({"seed": seed, "elapsed_seconds": time.perf_counter() - start, **snap})
        time.sleep(interval)

    if proc.stdout is not None:
        stdout_lines = proc.stdout.read().splitlines()
    returncode = proc.wait()
    wall_seconds = time.perf_counter() - start

    if returncode != 0:
        raise RuntimeError(f"Seed {seed} failed with code {returncode}\n" + "\n".join(stdout_lines[-80:]))

    metrics_path = out_dir / f"seed{seed}_locked_metrics.csv"
    metrics = pd.read_csv(metrics_path).iloc[0].to_dict()
    metrics.update(
        {
            "seed": seed,
            "wall_seconds": wall_seconds,
            "peak_rss_mb": max((r["rss_mb"] for r in rows), default=0.0),
            "mean_cpu_percent": sum((r["cpu_percent"] for r in rows), 0.0) / max(1, len(rows)),
            "n_resource_samples": len(rows),
            "returncode": returncode,
            "stdout_tail": "\n".join(stdout_lines[-20:]),
        }
    )
    return metrics, pd.DataFrame(rows)


def make_summaries(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    metrics_df.to_csv(out_dir / "rerun_5seed_metrics_with_resources.csv", index=False)
    group = {
        "n": int(len(metrics_df)),
        "mean_test_auc": float(metrics_df["test_auc"].mean()),
        "std_test_auc": float(metrics_df["test_auc"].std(ddof=1)),
        "mean_val_auc": float(metrics_df["val_auc"].mean()),
        "std_val_auc": float(metrics_df["val_auc"].std(ddof=1)),
        "total_wall_seconds": float(metrics_df["wall_seconds"].sum()),
        "mean_wall_seconds": float(metrics_df["wall_seconds"].mean()),
        "max_peak_rss_mb": float(metrics_df["peak_rss_mb"].max()),
        "mean_peak_rss_mb": float(metrics_df["peak_rss_mb"].mean()),
        "mean_cpu_percent": float(metrics_df["mean_cpu_percent"].mean()),
    }
    (out_dir / "rerun_5seed_group_summary.json").write_text(json.dumps(group, indent=2))


def plot_resources(metrics_df: pd.DataFrame, samples_df: pd.DataFrame, out_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)
    seed_labels = [str(s) for s in metrics_df["seed"]]
    colors = ["#0f766e", "#2563eb", "#9333ea", "#ea580c", "#334155"]

    ax = axes[0, 0]
    ax.bar(seed_labels, metrics_df["peak_rss_mb"], color=colors[: len(metrics_df)])
    ax.set_title("Peak RAM During Locked Model Rerun")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Peak RSS (MB)")
    for i, value in enumerate(metrics_df["peak_rss_mb"]):
        ax.text(i, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9)

    ax = axes[0, 1]
    ax.bar(seed_labels, metrics_df["wall_seconds"], color=colors[: len(metrics_df)])
    ax.set_title("Wall Time Per Seed")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Seconds")
    for i, value in enumerate(metrics_df["wall_seconds"]):
        ax.text(i, value, f"{value:.1f}s", ha="center", va="bottom", fontsize=9)

    ax = axes[1, 0]
    for seed, part in samples_df.groupby("seed"):
        ax.plot(part["elapsed_seconds"], part["rss_mb"], label=f"seed {seed}", linewidth=2)
    ax.set_title("RAM Trace During Each Seed")
    ax.set_xlabel("Elapsed seconds")
    ax.set_ylabel("RSS (MB)")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1, 1]
    ax.plot(seed_labels, metrics_df["val_auc"], marker="o", label="Validation AUROC", color="#2563eb")
    ax.plot(seed_labels, metrics_df["test_auc"], marker="o", label="Test AUROC", color="#dc2626")
    ax.axhline(0.96, color="#111827", linestyle="--", linewidth=1, label="0.96 reference")
    ax.set_ylim(0.88, 0.98)
    ax.set_title("AUROC From Same Rerun")
    ax.set_xlabel("Seed")
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=8)

    fig.suptitle("HFDetection Locked ECG+PCG Fusion: Resource Usage and AUROC", fontsize=15, fontweight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(out_dir / f"resource_usage.{ext}", dpi=220)
    plt.close(fig)


def write_summary(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    summary = json.loads((out_dir / "rerun_5seed_group_summary.json").read_text())
    lines = [
        "# HFDetection Rerun With Resource Usage",
        "",
        "Reran the locked ECG+PCG local-VLM late-fusion process for seeds 7, 17, 21, 42, and 99.",
        "",
        f"- Mean test AUROC: {summary['mean_test_auc']:.4f} +/- {summary['std_test_auc']:.4f}",
        f"- Mean validation AUROC: {summary['mean_val_auc']:.4f} +/- {summary['std_val_auc']:.4f}",
        f"- Total wall time: {summary['total_wall_seconds']:.1f} s",
        f"- Max peak RSS: {summary['max_peak_rss_mb']:.1f} MB",
        f"- Resource figure: `{out_dir / 'resource_usage.png'}`",
        "",
        "Per-seed results:",
        "",
        metrics_df[["seed", "val_auc", "test_auc", "wall_seconds", "peak_rss_mb", "mean_cpu_percent"]]
        .to_csv(index=False)
        .strip(),
    ]
    (out_dir / "rerun_resource_summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--prepare-features", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    sample_tables = []
    for seed in args.seeds:
        print(f"Running seed {seed}...")
        row, samples = run_seed(seed, args.out_dir, args.sample_interval, args.prepare_features)
        print(f"seed {seed}: test_auc={row['test_auc']:.6f}, peak_rss={row['peak_rss_mb']:.1f} MB")
        metrics.append(row)
        sample_tables.append(samples)

    metrics_df = pd.DataFrame(metrics).sort_values("seed").reset_index(drop=True)
    samples_df = pd.concat(sample_tables, ignore_index=True) if sample_tables else pd.DataFrame()
    samples_df.to_csv(args.out_dir / "resource_samples_by_second.csv", index=False)
    make_summaries(metrics_df, args.out_dir)
    plot_resources(metrics_df, samples_df, args.out_dir)
    write_summary(metrics_df, args.out_dir)
    print(f"Saved outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
