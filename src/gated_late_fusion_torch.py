#!/usr/bin/env python3
"""Compare plain concatenation late fusion vs gated late fusion on MITHSDB ECG/PCG."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import butter, filtfilt, resample
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Data" / "data"
ECG_DIR = DATA_ROOT / "ECG_2000hz_aug"
PCG_DIR = DATA_ROOT / "PCG_1000hz_aug"
REF_CSV = DATA_ROOT / "Reference_aug.csv"
OUTPUT_DIR = PROJECT_ROOT / "Output" / "gated_late_fusion_torch"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def group_id(sample_id: str) -> str:
    return re.sub(r"_\d+$", "", sample_id)


def bandpass_filter(x: np.ndarray, lowcut: float, highcut: float, fs: int, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, x, axis=1).astype("float32")


def normalize(x: np.ndarray, clip: float) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    x = (x - mean) / std
    return np.clip(x, -clip, clip).astype("float32")


def load_dataset(
    target_len: int, pcg_channel: int = 0, pcg_all_channels: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ref = pd.read_csv(REF_CSV, header=None, names=["sample_id", "raw_label"])
    ref["label"] = ref["raw_label"].replace(-1, 0).astype(int)
    ecg_rows, pcg_rows, labels, groups, sample_ids = [], [], [], [], []

    for row in ref.itertuples(index=False):
        ecg_path = ECG_DIR / f"{row.sample_id}.mat"
        pcg_path = PCG_DIR / f"{row.sample_id}.mat"
        if not ecg_path.exists() or not pcg_path.exists():
            continue
        try:
            ecg = scipy.io.loadmat(ecg_path)["val"].astype("float32").reshape(-1)
            pcg = scipy.io.loadmat(pcg_path)["val"].astype("float32")
            if pcg_all_channels:
                if pcg.ndim == 1:
                    pcg = pcg.reshape(-1, 1)
                pcg_channels = []
                for channel in range(pcg.shape[1]):
                    pcg_channels.append(resample(pcg[:, channel].reshape(-1), target_len).astype("float32"))
                pcg = np.stack(pcg_channels, axis=0)
            else:
                if pcg.ndim == 2:
                    pcg = pcg[:, min(pcg_channel, pcg.shape[1] - 1)]
                pcg = resample(pcg.reshape(-1), target_len).astype("float32")

            ecg = resample(ecg, target_len).astype("float32")
            ecg_rows.append(ecg)
            pcg_rows.append(pcg)
            labels.append(int(row.label))
            groups.append(group_id(row.sample_id))
            sample_ids.append(row.sample_id)
        except Exception as exc:
            print(f"Skipped {row.sample_id}: {exc}")

    x_ecg = np.asarray(ecg_rows, dtype="float32")
    x_pcg = np.asarray(pcg_rows, dtype="float32")
    y = np.asarray(labels, dtype="int64")
    groups_arr = np.asarray(groups)
    sample_ids_arr = np.asarray(sample_ids)

    x_ecg = bandpass_filter(x_ecg, 0.5, 45.0, fs=target_len // 8)
    if pcg_all_channels:
        n_samples, n_channels, n_time = x_pcg.shape
        flat_pcg = x_pcg.reshape(n_samples * n_channels, n_time)
        flat_pcg = bandpass_filter(flat_pcg, 25.0, min(400.0, (target_len // 8) * 0.45), fs=target_len // 8)
        flat_pcg = normalize(flat_pcg, clip=3.0)
        x_pcg = flat_pcg.reshape(n_samples, n_channels, n_time)
    else:
        x_pcg = bandpass_filter(x_pcg, 25.0, min(400.0, (target_len // 8) * 0.45), fs=target_len // 8)
        x_pcg = normalize(x_pcg, clip=3.0)
    x_ecg = normalize(x_ecg, clip=5.0)

    if pcg_all_channels:
        return x_ecg[:, None, :], x_pcg, y, groups_arr, sample_ids_arr
    return x_ecg[:, None, :], x_pcg[:, None, :], y, groups_arr, sample_ids_arr


def choose_group_split(y: np.ndarray, groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    test_size = 0.15
    val_size = 0.1765
    overall_rate = y.mean()
    best = None
    best_score = np.inf
    all_idx = np.arange(len(y))

    for split_seed in range(seed, seed + 300):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=split_seed)
        train_val_idx, test_idx = next(gss1.split(all_idx, y, groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=split_seed + 10000)
        rel_train_idx, rel_val_idx = next(
            gss2.split(np.arange(len(train_val_idx)), y[train_val_idx], groups[train_val_idx])
        )
        train_idx = train_val_idx[rel_train_idx]
        val_idx = train_val_idx[rel_val_idx]
        if min(len(np.unique(y[train_idx])), len(np.unique(y[val_idx])), len(np.unique(y[test_idx]))) < 2:
            continue
        score = sum(abs(y[idx].mean() - overall_rate) for idx in [train_idx, val_idx, test_idx])
        if score < best_score:
            best = (train_idx, val_idx, test_idx, split_seed)
            best_score = score

    if best is None:
        raise RuntimeError("Could not find a valid grouped split.")
    return best


class ConvEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, embedding_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, 9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(256, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        avg = x.mean(dim=-1)
        mx = x.amax(dim=-1)
        return self.proj(torch.cat([avg, mx], dim=1))


class PCGChannelAttentionEncoder(nn.Module):
    def __init__(self, n_channels: int, embedding_dim: int = 128):
        super().__init__()
        self.n_channels = n_channels
        self.shared_encoder = ConvEncoder(in_channels=1, embedding_dim=embedding_dim)
        self.score = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, return_weights: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, channels, length = x.shape
        channel_embeddings = self.shared_encoder(x.reshape(batch * channels, 1, length)).reshape(batch, channels, -1)
        weights = torch.softmax(self.score(channel_embeddings).squeeze(-1), dim=1)
        embedding = torch.sum(channel_embeddings * weights.unsqueeze(-1), dim=1)
        if return_weights:
            return embedding, weights
        return embedding


class FusionModel(nn.Module):
    def __init__(self, fusion: str, pcg_channels: int = 1, pcg_channel_attention: bool = False):
        super().__init__()
        self.fusion = fusion
        self.ecg = ConvEncoder()
        if pcg_channel_attention and pcg_channels > 1:
            self.pcg = PCGChannelAttentionEncoder(n_channels=pcg_channels)
        else:
            self.pcg = ConvEncoder(in_channels=pcg_channels)
        if fusion == "concat":
            fused_dim = 256
        elif fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 128), nn.Sigmoid())
            fused_dim = 128 * 6
        elif fusion == "scalar_gated":
            self.gate = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
            fused_dim = 128 * 5
        else:
            raise ValueError(f"Unknown fusion: {fusion}")
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(
        self, ecg: torch.Tensor, pcg: torch.Tensor, return_embeddings: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.ecg(ecg)
        p = self.pcg(pcg)
        if self.fusion == "concat":
            fused = torch.cat([e, p], dim=1)
        elif self.fusion == "gated":
            gate = self.gate(torch.cat([e, p], dim=1))
            fused = torch.cat([e, p, gate * e, (1.0 - gate) * p, torch.abs(e - p), e * p], dim=1)
        else:
            gate = self.gate(torch.cat([e, p], dim=1))
            mix = gate * e + (1.0 - gate) * p
            fused = torch.cat([e, p, mix, torch.abs(e - p), e * p], dim=1)
        logits = self.head(fused).squeeze(1)
        if return_embeddings:
            return logits, e, p
        return logits


def contrastive_alignment_loss(e: torch.Tensor, p: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    e = torch.nn.functional.normalize(e, dim=1)
    p = torch.nn.functional.normalize(p, dim=1)
    logits = e @ p.T / temperature
    labels = torch.arange(e.shape[0], device=e.device)
    return 0.5 * (
        torch.nn.functional.cross_entropy(logits, labels)
        + torch.nn.functional.cross_entropy(logits.T, labels)
    )


def make_loader(x_ecg, x_pcg, y, idx, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.tensor(x_ecg[idx], dtype=torch.float32),
        torch.tensor(x_pcg[idx], dtype=torch.float32),
        torch.tensor(y[idx], dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def apply_input_mode(ecg: torch.Tensor, pcg: torch.Tensor, input_mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    if input_mode == "ecg_only":
        return ecg, torch.zeros_like(pcg)
    if input_mode == "pcg_only":
        return torch.zeros_like(ecg), pcg
    return ecg, pcg


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for ecg, pcg, y in loader:
            ecg, pcg = ecg.to(device), pcg.to(device)
            ecg, pcg = apply_input_mode(ecg, pcg, getattr(model, "input_mode", "both"))
            logits = model(ecg, pcg)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys).astype(int), np.concatenate(probs)


def metrics_at_best_val_threshold(y_val, p_val, y_test, p_test) -> dict:
    thresholds = np.arange(0.05, 0.951, 0.005)
    best_t, best_acc = 0.5, -1.0
    for t in thresholds:
        acc = accuracy_score(y_val, (p_val >= t).astype(int))
        if acc > best_acc:
            best_t = float(t)
            best_acc = float(acc)
    pred_test = (p_test >= best_t).astype(int)
    cm = confusion_matrix(y_test, pred_test, labels=[0, 1])
    return {
        "val_auc": float(roc_auc_score(y_val, p_val)),
        "val_accuracy_0_50": float(accuracy_score(y_val, (p_val >= 0.5).astype(int))),
        "best_val_threshold": best_t,
        "best_val_accuracy": best_acc,
        "test_auc": float(roc_auc_score(y_test, p_test)),
        "test_accuracy_0_50": float(accuracy_score(y_test, (p_test >= 0.5).astype(int))),
        "test_accuracy_tuned": float(accuracy_score(y_test, pred_test)),
        "confusion_matrix_tuned": cm.tolist(),
    }


def train_one(fusion: str, x_ecg, x_pcg, y, train_idx, val_idx, test_idx, args, device) -> dict:
    set_seed(args.seed)
    model_fusion = fusion.removeprefix("contrastive_")
    model = FusionModel(
        model_fusion, pcg_channels=x_pcg.shape[1], pcg_channel_attention=args.pcg_channel_attention
    ).to(device)
    model.input_mode = args.input_mode
    class_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[train_idx])
    pos_weight = torch.tensor(class_weights[1] / class_weights[0], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_loader = make_loader(x_ecg, x_pcg, y, train_idx, args.batch_size, shuffle=True)
    val_loader = make_loader(x_ecg, x_pcg, y, val_idx, args.batch_size, shuffle=False)
    test_loader = make_loader(x_ecg, x_pcg, y, test_idx, args.batch_size, shuffle=False)

    best_state = None
    best_val_auc = -1.0
    best_epoch = 0
    stale = 0
    history = []
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for ecg, pcg, label in train_loader:
            ecg, pcg, label = ecg.to(device), pcg.to(device), label.to(device)
            ecg, pcg = apply_input_mode(ecg, pcg, args.input_mode)
            optimizer.zero_grad(set_to_none=True)
            if args.modality_dropout > 0 and random.random() < args.modality_dropout:
                if random.random() < 0.5:
                    ecg = torch.zeros_like(ecg)
                else:
                    pcg = torch.zeros_like(pcg)

            if fusion.startswith("contrastive_"):
                logits, e, p = model(ecg, pcg, return_embeddings=True)
                loss = loss_fn(logits, label) + args.contrastive_lambda * contrastive_alignment_loss(e, p)
            else:
                loss = loss_fn(model(ecg, pcg), label)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        y_val, p_val = predict(model, val_loader, device)
        val_auc = roc_auc_score(y_val, p_val)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auc": float(val_auc)})
        print(f"{fusion} epoch {epoch:03d}: loss={np.mean(losses):.4f} val_auc={val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = float(val_auc)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    y_val, p_val = predict(model, val_loader, device)
    y_test, p_test = predict(model, test_loader, device)
    result = metrics_at_best_val_threshold(y_val, p_val, y_test, p_test)
    result.update(
        {
            "fusion": fusion,
            "best_epoch": best_epoch,
            "best_val_auc_seen": best_val_auc,
            "train_seconds": float(time.perf_counter() - start),
            "history": history,
        }
    )
    run_name = f"{fusion}_{args.run_tag}" if args.run_tag else fusion
    torch.save(model.state_dict(), OUTPUT_DIR / f"{run_name}_model.pt")
    np.savez(OUTPUT_DIR / f"{run_name}_predictions.npz", y_val=y_val, p_val=p_val, y_test=y_test, p_test=p_test)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--target-len", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fusions", nargs="+", default=["concat", "gated", "scalar_gated"])
    parser.add_argument("--contrastive-lambda", type=float, default=0.05)
    parser.add_argument("--modality-dropout", type=float, default=0.0)
    parser.add_argument("--input-mode", choices=["both", "ecg_only", "pcg_only"], default="both")
    parser.add_argument("--pcg-channel", type=int, default=0)
    parser.add_argument("--pcg-all-channels", action="store_true")
    parser.add_argument("--pcg-channel-attention", action="store_true")
    parser.add_argument("--run-tag", default="", help="Suffix for saved model, prediction, and summary files.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    x_ecg, x_pcg, y, groups, sample_ids = load_dataset(
        args.target_len, pcg_channel=args.pcg_channel, pcg_all_channels=args.pcg_all_channels
    )
    train_idx, val_idx, test_idx, split_seed = choose_group_split(y, groups, args.seed)
    print(f"Loaded n={len(y)} split_seed={split_seed}")
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        counts = np.bincount(y[idx], minlength=2)
        print(f"{name}: n={len(idx)} counts={counts.tolist()} pos_rate={y[idx].mean():.3f}")

    results = {
        "settings": vars(args),
        "split_seed": int(split_seed),
        "n_samples": int(len(y)),
        "device": str(device),
        "runs": [],
    }
    for fusion in args.fusions:
        results["runs"].append(train_one(fusion, x_ecg, x_pcg, y, train_idx, val_idx, test_idx, args, device))

    suffix = f"_{args.run_tag}" if args.run_tag else ""
    results_path = OUTPUT_DIR / f"results{suffix}.json"
    results_path.write_text(json.dumps(results, indent=2))
    summary = pd.DataFrame(
        [
            {
                "fusion": r["fusion"],
                "val_auc": r["val_auc"],
                "test_auc": r["test_auc"],
                "test_accuracy_tuned": r["test_accuracy_tuned"],
                "test_accuracy_0_50": r["test_accuracy_0_50"],
                "best_val_threshold": r["best_val_threshold"],
                "best_epoch": r["best_epoch"],
                "confusion_matrix_tuned": r["confusion_matrix_tuned"],
            }
            for r in results["runs"]
        ]
    )
    summary.to_csv(OUTPUT_DIR / f"summary{suffix}.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
