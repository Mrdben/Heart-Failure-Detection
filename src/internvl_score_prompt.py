#!/usr/bin/env python3
"""HFDetection step 3: ask InternVL for abnormality scores and compute AUROC."""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "Output" / "vlm_benchmark_subset" / "manifest.csv"
DEFAULT_MODEL = PROJECT_ROOT / "Models" / "InternVL3-1B"
DEFAULT_OUT_DIR = PROJECT_ROOT / "Output" / "step3_internvl_score_prompt"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SCORE_PROMPTS = {
    "score_medical_features": (
        "<image>\nInspect the ECG waveform, PCG waveform, and PCG spectrogram for abnormal rhythm, abnormal morphology, "
        "murmur-like sound energy, or unusual spectral structure. "
        "Give an abnormality risk score from 0 to 100. "
        "Return only the number."
    ),
    "score_digit_only": (
        "<image>\nTask: estimate cardiac abnormality risk from this ECG+PCG image. "
        "Rules: output digits only, no words, no explanation. "
        "Scale: 0 means normal, 50 means uncertain, 100 means abnormal. "
        "Answer:"
    ),
    "score_json_short": (
        "<image>\nEstimate abnormality risk from the ECG waveform, PCG waveform, and PCG spectrogram. "
        "Return exactly this format with one integer only: SCORE=0 to SCORE=100. "
        "Answer:"
    ),
}


def extract_score(text: str) -> float:
    score_match = re.search(r"score\s*=\s*([-+]?\d*\.?\d+)", text, flags=re.IGNORECASE)
    if score_match:
        return float(np.clip(float(score_match.group(1)), 0.0, 100.0))
    numbers = re.findall(r"[-+]?\d*\.?\d+", text)
    if not numbers:
        return float("nan")
    value = float(numbers[0])
    return float(np.clip(value, 0.0, 100.0))


def load_pixel_values(path: str, input_size: int = 448) -> torch.Tensor:
    transform = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0)


def mps_allocated_bytes() -> int | None:
    if not torch.backends.mps.is_available():
        return None
    try:
        return int(torch.mps.current_allocated_memory())
    except Exception:
        return None


def summarize_prompt(prompt_df: pd.DataFrame, prompt_name: str, peak_rss: int, peak_mps: int) -> dict[str, object]:
    valid = prompt_df[prompt_df["abnormal_score"].notna()].copy()
    summary: dict[str, object] = {
        "prompt_name": prompt_name,
        "n": len(prompt_df),
        "valid_scores": len(valid),
        "mean_seconds": float(prompt_df["seconds"].mean()),
        "median_seconds": float(prompt_df["seconds"].median()),
        "peak_rss_mb_process": round(peak_rss / (1024**2), 1),
        "peak_mps_mb_allocated": round(peak_mps / (1024**2), 1) if peak_mps else None,
    }
    if len(valid):
        y_true = valid["binary_label"].to_numpy()
        scores = valid["abnormal_score"].to_numpy()
        y_pred = (scores >= 50.0).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        summary.update(
            {
                "score_min": float(np.min(scores)),
                "score_max": float(np.max(scores)),
                "score_mean": float(np.mean(scores)),
                "score_std": float(np.std(scores)),
                "accuracy_at_50": float(accuracy_score(y_true, y_pred)),
                "tn_at_50": int(tn),
                "fp_at_50": int(fp),
                "fn_at_50": int(fn),
                "tp_at_50": int(tp),
                "pred_normal_at_50": int((y_pred == 0).sum()),
                "pred_abnormal_at_50": int((y_pred == 1).sum()),
            }
        )
        if len(set(y_true)) == 2 and len(set(scores)) > 1:
            summary["auroc"] = float(roc_auc_score(y_true, scores))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--prompts", nargs="*", default=list(SCORE_PROMPTS))
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    if args.limit:
        df = df.head(args.limit).copy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    process = psutil.Process(os.getpid())
    peak_rss = process.memory_info().rss
    peak_mps = mps_allocated_bytes() or 0

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.float16 if args.device == "mps" else torch.float32,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
    ).eval()
    model.to(args.device)
    peak_rss = max(peak_rss, process.memory_info().rss)
    peak_mps = max(peak_mps, mps_allocated_bytes() or 0)

    generation_config = {"max_new_tokens": 8, "do_sample": False}
    all_rows = []
    summary_rows = []

    for prompt_name in args.prompts:
        if prompt_name not in SCORE_PROMPTS:
            raise KeyError(f"Unknown prompt {prompt_name}. Available: {', '.join(SCORE_PROMPTS)}")
        prompt = SCORE_PROMPTS[prompt_name]
        prompt_rows = []
        print(f"\n=== score prompt: {prompt_name} ===")
        for i, row in enumerate(df.itertuples(index=False), start=1):
            pixel_values = load_pixel_values(row.image_path).to(args.device)
            if args.device == "mps":
                pixel_values = pixel_values.to(torch.float16)

            start = time.perf_counter()
            with torch.inference_mode():
                response = model.chat(tokenizer, pixel_values, prompt, generation_config)
            elapsed = time.perf_counter() - start
            peak_rss = max(peak_rss, process.memory_info().rss)
            peak_mps = max(peak_mps, mps_allocated_bytes() or 0)

            score = extract_score(response)
            result = {
                "prompt_name": prompt_name,
                "sample_id": row.sample_id,
                "label": row.label,
                "binary_label": int(row.binary_label),
                "abnormal_score": score,
                "prediction_at_50": "abnormal" if score >= 50 else "normal" if not np.isnan(score) else "unknown",
                "seconds": elapsed,
                "raw_output": response,
                "image_path": row.image_path,
            }
            prompt_rows.append(result)
            all_rows.append(result)
            print(f"[{i:03d}/{len(df)}] {row.sample_id}: true={row.label} score={score} raw={response!r} {elapsed:.2f}s")

        prompt_df = pd.DataFrame(prompt_rows)
        summary_rows.append(summarize_prompt(prompt_df, prompt_name, peak_rss, peak_mps))

    predictions = pd.DataFrame(all_rows)
    summary = pd.DataFrame(summary_rows).sort_values(["auroc", "accuracy_at_50"], ascending=[False, False], na_position="last")
    predictions.to_csv(args.out_dir / "predictions.csv", index=False)
    summary.to_csv(args.out_dir / "summary_by_score_prompt.csv", index=False)

    print("\nSummary by score prompt")
    print(summary.to_string(index=False))
    print(f"\nWrote: {args.out_dir}")


if __name__ == "__main__":
    main()
