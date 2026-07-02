#!/usr/bin/env python3
"""Split-safe HFDetection: train signal model on the same split as VLM features, then fuse."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import torch
from scipy.signal import resample
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gated_late_fusion_torch import (
    ECG_DIR,
    PCG_DIR,
    REF_CSV,
    FusionModel,
    bandpass_filter,
    contrastive_alignment_loss,
    group_id,
    load_dataset,
    normalize,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MULTI_DIR = PROJECT_ROOT / "Output" / "200_biomedclip_selected_views_seed17"
DEFAULT_OUT_DIR = PROJECT_ROOT / "Output" / "200_split_safe_signal_fusion_seed17"


class WideConvEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, embedding_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 48, 11, padding=5),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(48, 96, 9, padding=4),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(96, 160, 7, padding=3),
            nn.BatchNorm1d(160),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(160, 192, 5, padding=2),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Conv1d(192, 192, 3, padding=1),
            nn.BatchNorm1d(192),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(384, 192),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(192, embedding_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return self.proj(torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1))


class WidePCGChannelAttentionEncoder(nn.Module):
    def __init__(self, n_channels: int, embedding_dim: int = 128):
        super().__init__()
        self.shared_encoder = WideConvEncoder(in_channels=1, embedding_dim=embedding_dim)
        self.score = nn.Sequential(nn.Linear(embedding_dim, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        embeddings = self.shared_encoder(x.reshape(batch * channels, 1, length)).reshape(batch, channels, -1)
        weights = torch.softmax(self.score(embeddings).squeeze(-1), dim=1)
        return torch.sum(embeddings * weights.unsqueeze(-1), dim=1)


class WideFusionModel(nn.Module):
    def __init__(self, fusion: str, pcg_channels: int = 1, pcg_channel_attention: bool = False):
        super().__init__()
        self.fusion = fusion
        self.ecg = WideConvEncoder()
        if pcg_channel_attention and pcg_channels > 1:
            self.pcg = WidePCGChannelAttentionEncoder(n_channels=pcg_channels)
        else:
            self.pcg = WideConvEncoder(in_channels=pcg_channels)
        if fusion == "concat":
            fused_dim = 256
        elif fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 128), nn.Sigmoid())
            fused_dim = 128 * 6
        elif fusion == "scalar_gated":
            self.gate = nn.Sequential(nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 1), nn.Sigmoid())
            fused_dim = 128 * 5
        else:
            raise ValueError(f"Unknown fusion: {fusion}")
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 192),
            nn.SiLU(),
            nn.BatchNorm1d(192),
            nn.Dropout(0.20),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 1),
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


def peak_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return float(value) / (1024**2)
    return float(value) / 1024


def mps_memory_mb() -> dict:
    if not torch.backends.mps.is_available():
        return {}
    out = {}
    for name in ["current_allocated_memory", "driver_allocated_memory"]:
        fn = getattr(torch.mps, name, None)
        if fn is not None:
            try:
                out[f"mps_{name}_mb"] = float(fn()) / (1024**2)
            except RuntimeError:
                pass
    return out


def load_vlm_features(multiview_dir: Path, views: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(multiview_dir / "features_by_view.csv")
    feats = np.load(multiview_dir / "features_by_view.npz")["features"]
    sample_meta = (
        meta[["sample_id", "split", "binary_label", "label"]]
        .drop_duplicates("sample_id")
        .reset_index(drop=True)
    )
    blocks = []
    for view in views:
        view_mask = meta["view"].to_numpy() == view
        view_meta = meta[view_mask].reset_index(drop=True)
        view_feats = feats[view_mask]
        idx = sample_meta[["sample_id"]].merge(
            view_meta[["sample_id"]].assign(_row=np.arange(len(view_meta))),
            on="sample_id",
            how="left",
        )["_row"]
        if idx.isna().any():
            raise ValueError(f"Missing VLM view: {view}")
        blocks.append(view_feats[idx.to_numpy(dtype=int)])
    return sample_meta, np.concatenate(blocks, axis=1)


def score_model(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def build_vlm_scores(meta: pd.DataFrame, x: np.ndarray, seed: int) -> pd.DataFrame:
    split = meta["split"].to_numpy()
    y = meta["binary_label"].to_numpy(dtype=int)
    train = split == "train"
    models = {
        "vlm_ridge100": make_pipeline(
            StandardScaler(), RidgeClassifier(alpha=100.0, class_weight="balanced", random_state=seed)
        ),
        "vlm_rbf_g001_c01": make_pipeline(
            StandardScaler(), SVC(C=0.1, gamma=0.01, class_weight="balanced", random_state=seed)
        ),
    }
    out = meta[["sample_id", "split", "binary_label", "label"]].copy()
    for name, model in models.items():
        model.fit(x[train], y[train])
        out[name] = score_model(model, x)
    return out


def crop_1d(x: np.ndarray, position: str, fraction: float) -> np.ndarray:
    if position == "full":
        return x
    n = x.shape[0]
    crop_n = max(8, min(n, int(round(n * fraction))))
    if position == "start":
        start = 0
    elif position == "middle":
        start = (n - crop_n) // 2
    elif position == "end":
        start = n - crop_n
    else:
        raise ValueError(f"Unknown crop position: {position}")
    return x[start : start + crop_n]


def crop_pcg(pcg: np.ndarray, position: str, fraction: float) -> np.ndarray:
    if position == "full":
        return pcg
    n = pcg.shape[0]
    crop_n = max(8, min(n, int(round(n * fraction))))
    if position == "start":
        start = 0
    elif position == "middle":
        start = (n - crop_n) // 2
    elif position == "end":
        start = n - crop_n
    else:
        raise ValueError(f"Unknown crop position: {position}")
    return pcg[start : start + crop_n]


def load_dataset_windowed(
    target_len: int, pcg_all_channels: bool, crop_position: str, crop_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if crop_position == "full":
        return load_dataset(target_len, pcg_all_channels=pcg_all_channels)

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
            ecg = crop_1d(ecg, crop_position, crop_fraction)
            pcg = crop_pcg(pcg, crop_position, crop_fraction)

            if pcg_all_channels:
                if pcg.ndim == 1:
                    pcg = pcg.reshape(-1, 1)
                pcg = np.stack(
                    [resample(pcg[:, channel].reshape(-1), target_len).astype("float32") for channel in range(pcg.shape[1])],
                    axis=0,
                )
            else:
                if pcg.ndim == 2:
                    pcg = pcg[:, 0]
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
    x_ecg = bandpass_filter(x_ecg, 0.5, 45.0, fs=target_len // 8)
    if pcg_all_channels:
        n_samples, n_channels, n_time = x_pcg.shape
        flat = x_pcg.reshape(n_samples * n_channels, n_time)
        flat = bandpass_filter(flat, 25.0, min(400.0, (target_len // 8) * 0.45), fs=target_len // 8)
        flat = normalize(flat, clip=3.0)
        x_pcg = flat.reshape(n_samples, n_channels, n_time)
    else:
        x_pcg = bandpass_filter(x_pcg, 25.0, min(400.0, (target_len // 8) * 0.45), fs=target_len // 8)
        x_pcg = normalize(x_pcg, clip=3.0)
    x_ecg = normalize(x_ecg, clip=5.0)
    if pcg_all_channels:
        return x_ecg[:, None, :], x_pcg, y, np.asarray(groups), np.asarray(sample_ids)
    return x_ecg[:, None, :], x_pcg[:, None, :], y, np.asarray(groups), np.asarray(sample_ids)


def index_signal_arrays(
    sample_ids: list[str], target_len: int, pcg_all_channels: bool, crop_position: str, crop_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_ecg, x_pcg, y, _groups, all_sample_ids = load_dataset_windowed(
        target_len, pcg_all_channels=pcg_all_channels, crop_position=crop_position, crop_fraction=crop_fraction
    )
    index = {sid: i for i, sid in enumerate(all_sample_ids)}
    missing = [sid for sid in sample_ids if sid not in index]
    if missing:
        raise ValueError(f"Missing signal samples: {missing[:5]}")
    idx = np.asarray([index[sid] for sid in sample_ids], dtype=int)
    return x_ecg[idx], x_pcg[idx], y[idx]


def make_loader(x_ecg, x_pcg, y, mask: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    idx = np.where(mask)[0]
    ds = TensorDataset(
        torch.tensor(x_ecg[idx], dtype=torch.float32),
        torch.tensor(x_pcg[idx], dtype=torch.float32),
        torch.tensor(y[idx], dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for ecg, pcg, y in loader:
            logits = model(ecg.to(device), pcg.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(labels).astype(int), np.concatenate(probs)


def train_signal_model(
    x_ecg: np.ndarray,
    x_pcg: np.ndarray,
    y: np.ndarray,
    splits: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    set_seed(args.seed)
    model_cls = WideFusionModel if args.signal_encoder == "wide" else FusionModel
    model = model_cls(args.signal_fusion, pcg_channels=x_pcg.shape[1], pcg_channel_attention=args.pcg_channel_attention).to(device)
    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"
    pos = max(float(y[train_mask].mean()), 1e-6)
    neg = max(1.0 - pos, 1e-6)
    pos_weight = torch.tensor((neg / pos) * args.pos_weight_multiplier, dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = make_loader(x_ecg, x_pcg, y, train_mask, args.batch_size, True)
    val_loader = make_loader(x_ecg, x_pcg, y, val_mask, args.batch_size, False)
    test_loader = make_loader(x_ecg, x_pcg, y, test_mask, args.batch_size, False)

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
            opt.zero_grad(set_to_none=True)
            if args.contrastive_lambda > 0:
                logits, e, p = model(ecg, pcg, return_embeddings=True)
                loss = loss_fn(logits, label) + args.contrastive_lambda * contrastive_alignment_loss(e, p)
            else:
                loss = loss_fn(model(ecg, pcg), label)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        y_val, p_val = predict(model, val_loader, device)
        val_auc = float(roc_auc_score(y_val, p_val))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_auc": val_auc})
        print(f"signal epoch {epoch:03d}: loss={np.mean(losses):.4f} val_auc={val_auc:.4f}")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    all_loader = make_loader(x_ecg, x_pcg, y, np.ones(len(y), dtype=bool), args.batch_size, False)
    y_all, p_all = predict(model, all_loader, device)
    y_val, p_val = predict(model, val_loader, device)
    y_test, p_test = predict(model, test_loader, device)
    metrics = {
        "best_epoch": int(best_epoch),
        "best_val_auc_seen": float(best_val_auc),
        "train_seconds": float(time.perf_counter() - start),
        "signal_val_auc": float(roc_auc_score(y_val, p_val)),
        "signal_test_auc": float(roc_auc_score(y_test, p_test)),
        "history": history,
    }
    return p_all, metrics


def orient_by_val(y_val: np.ndarray, s_val: np.ndarray, s_all: np.ndarray) -> tuple[str, np.ndarray]:
    direct = roc_auc_score(y_val, s_val) if len(np.unique(s_val)) > 1 else np.nan
    inv = roc_auc_score(y_val, -s_val) if len(np.unique(s_val)) > 1 else np.nan
    if np.nan_to_num(inv, nan=-1.0) > np.nan_to_num(direct, nan=-1.0):
        return "invert", -s_all
    return "direct", s_all


def zscore_by_val(s_val: np.ndarray, s_all: np.ndarray) -> np.ndarray:
    mean = float(np.mean(s_val))
    std = float(np.std(s_val))
    if std <= 1e-8:
        return s_all * 0.0
    return (s_all - mean) / std


def metric_row(name: str, data: pd.DataFrame, score: np.ndarray) -> dict:
    val = data["split"].to_numpy() == "val"
    test = data["split"].to_numpy() == "test"
    y_val = data.loc[val, "binary_label"].to_numpy(dtype=int)
    y_test = data.loc[test, "binary_label"].to_numpy(dtype=int)
    s_val, s_test = score[val], score[test]
    best_t, best_acc = 0.0, -1.0
    for t in np.linspace(float(np.min(s_val)), float(np.max(s_val)), 193):
        acc = accuracy_score(y_val, (s_val >= t).astype(int))
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    pred = (s_test >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "source": name,
        "val_auc": float(roc_auc_score(y_val, s_val)),
        "test_auc": float(roc_auc_score(y_test, s_test)),
        "test_accuracy_tuned": float(accuracy_score(y_test, pred)),
        "best_val_threshold": best_t,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multiview-dir", type=Path, default=DEFAULT_MULTI_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--views", nargs="+", default=["combined_panel", "ecg_only"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--target-len", type=int, default=4000)
    parser.add_argument("--signal-encoder", choices=["baseline", "wide"], default="baseline")
    parser.add_argument("--signal-fusion", choices=["concat", "gated", "scalar_gated"], default="concat")
    parser.add_argument("--crop-position", choices=["full", "start", "middle", "end"], default="full")
    parser.add_argument("--crop-fraction", type=float, default=0.75)
    parser.add_argument("--pcg-all-channels", action="store_true")
    parser.add_argument("--pcg-channel-attention", action="store_true")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight-multiplier", type=float, default=1.0)
    parser.add_argument("--contrastive-lambda", type=float, default=0.05)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    start = time.perf_counter()
    meta, x_vlm = load_vlm_features(args.multiview_dir, args.views)
    data = build_vlm_scores(meta, x_vlm, args.seed)
    x_ecg, x_pcg, y_signal = index_signal_arrays(
        data["sample_id"].tolist(), args.target_len, args.pcg_all_channels, args.crop_position, args.crop_fraction
    )
    if not np.array_equal(y_signal, data["binary_label"].to_numpy(dtype=int)):
        raise ValueError("Signal labels do not match VLM metadata labels.")
    signal_score, signal_metrics = train_signal_model(x_ecg, x_pcg, y_signal, data["split"].to_numpy(), args, device)
    data["signal_split_safe"] = signal_score
    data.to_csv(args.out_dir / "aligned_scores.csv", index=False)

    val_mask = data["split"].to_numpy() == "val"
    y_val = data.loc[val_mask, "binary_label"].to_numpy(dtype=int)
    score_cols = ["vlm_ridge100", "vlm_rbf_g001_c01", "signal_split_safe"]
    rows = []
    oriented = {}
    for col in score_cols:
        orientation, s_oriented = orient_by_val(y_val, data.loc[val_mask, col].to_numpy(float), data[col].to_numpy(float))
        oriented[col] = s_oriented
        rows.append(metric_row(col, data, s_oriented) | {"orientation": orientation})

    fusion_specs = {
        "fusion_vlm_fixed_zmean": ["vlm_ridge100", "vlm_rbf_g001_c01"],
        "fusion_vlm_signal_zmean": score_cols,
        "fusion_vlm_rbf_signal_zmean": ["vlm_rbf_g001_c01", "signal_split_safe"],
        "fusion_vlm_ridge_signal_zmean": ["vlm_ridge100", "signal_split_safe"],
    }
    for name, cols in fusion_specs.items():
        zparts = [zscore_by_val(oriented[c][val_mask], oriented[c]) for c in cols]
        rows.append(metric_row(name, data, np.mean(np.column_stack(zparts), axis=1)) | {"orientation": "componentwise", "n_components": len(cols)})

    x_val = np.column_stack([zscore_by_val(oriented[c][val_mask], oriented[c])[val_mask] for c in score_cols])
    x_all = np.column_stack([zscore_by_val(oriented[c][val_mask], oriented[c]) for c in score_cols])
    clf = LogisticRegression(C=0.1, solver="liblinear", random_state=args.seed)
    clf.fit(x_val, y_val)
    rows.append(metric_row("fusion_vlm_signal_logreg_on_val", data, clf.predict_proba(x_all)[:, 1]) | {"orientation": "componentwise", "n_components": len(score_cols)})

    summary = pd.DataFrame(rows).sort_values(["test_auc", "val_auc"], ascending=False)
    summary.to_csv(args.out_dir / "fusion_summary.csv", index=False)
    (args.out_dir / "signal_training_history.json").write_text(json.dumps(signal_metrics, indent=2))
    resource = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "wall_seconds": float(time.perf_counter() - start),
        "n_samples": int(len(data)),
        "peak_rss_mb": peak_rss_mb(),
        **mps_memory_mb(),
    }
    (args.out_dir / "resource_usage.json").write_text(json.dumps(resource, indent=2))
    print(summary.to_string(index=False))
    print(f"Signal metrics: val={signal_metrics['signal_val_auc']:.4f} test={signal_metrics['signal_test_auc']:.4f}")
    print(f"Saved outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
