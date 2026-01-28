from __future__ import annotations

import os
import json
import time
import math
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

# ---- Matplotlib (requested: TkAgg) ----
import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception as e:
    # headless env fallback
    print(f"[WARN] Failed to use TkAgg ({e}). Falling back to Agg.")
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import LSTMStatePredictor
from data_builder import TrigonometricThreeInputDatasetBuilder


# =========================================================
# Config
# =========================================================

@dataclass
class TrainConfig:
    # data
    T: int = 5000
    dt: float = 1.0
    mode: str = "sin"         # "sin" | "cos" | "both"
    noise_std: float = 0.02
    seed: int = 42
    split_train: float = 0.7
    split_val: float = 0.15

    seq_len: int = 20
    standardize: bool = True

    # training
    batch_size: int = 128
    eval_batch_size: int = 256
    num_workers: int = 0
    pin_memory: bool = True

    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0

    # model
    hidden_dim: int = 64
    num_layers: int = 1
    dropout: float = 0.0

    # bookkeeping
    run_name: str = "lstm_trig"
    out_dir: str = "runs"
    save_best_only: bool = True

    # free rollout
    rollout_horizon: int = 200      # how many steps to roll
    rollout_start_index: int = 0    # start position inside test split (after standardization)
    rollout_plot_dims: int = 3      # plot first N dims


# =========================================================
# Utils
# =========================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # safe even if no cuda
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def infer_feature_columns(meta: Dict) -> List[str]:
    cols = list(meta.get("columns", []))
    # Drop time column if present
    cols = [c for c in cols if c != "t"]
    if not cols:
        raise ValueError("No feature columns inferred from meta['columns'].")
    return cols


class Standardizer:
    """
    Standardize x features using mean/std computed on train split.
    """
    def __init__(self, mean: np.ndarray, std: np.ndarray, eps: float = 1e-8):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.eps = float(eps)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        # x: (N, D)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)  # avoid degenerate dims
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + self.eps)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * (self.std + self.eps) + self.mean

    def state_dict(self) -> Dict:
        return {"mean": self.mean, "std": self.std, "eps": self.eps}

    @classmethod
    def from_state_dict(cls, d: Dict) -> "Standardizer":
        return cls(mean=np.asarray(d["mean"]), std=np.asarray(d["std"]), eps=float(d.get("eps", 1e-8)))


class NextStateWindowDataset(Dataset):
    """
    Turn a continuous time-series into (window -> next) samples.

    Given series X of shape (T, D), and seq_len K:
      x_seq = X[t : t+K]        -> (K, D)
      y_next = X[t+K]           -> (D,)
    t ranges from 0 .. (T-K-1)
    """
    def __init__(self, series: np.ndarray, seq_len: int):
        if series.ndim != 2:
            raise ValueError(f"series must be (T,D), got {series.shape}")
        if seq_len <= 0:
            raise ValueError("seq_len must be > 0")
        if len(series) <= seq_len:
            raise ValueError(f"series length {len(series)} must be > seq_len {seq_len}")

        self.series = series.astype(np.float32)
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return len(self.series) - self.seq_len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_seq: (K, D)
        x_seq = self.series[idx: idx + self.seq_len]
        y_next = self.series[idx + self.seq_len]
        return torch.from_numpy(x_seq), torch.from_numpy(y_next)


def build_series_from_df(df, feature_cols: List[str]) -> np.ndarray:
    arr = df[feature_cols].to_numpy(dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("feature array must be 2D")
    return arr


def build_datasets_from_splits(
    train_df,
    val_df,
    test_df,
    meta: Dict,
    seq_len: int,
    standardize: bool = True,
) -> Tuple[NextStateWindowDataset, NextStateWindowDataset, NextStateWindowDataset, List[str], Optional[Standardizer]]:
    feature_cols = infer_feature_columns(meta)
    train_x = build_series_from_df(train_df, feature_cols)
    val_x = build_series_from_df(val_df, feature_cols)
    test_x = build_series_from_df(test_df, feature_cols)

    stdz = None
    if standardize:
        stdz = Standardizer.fit(train_x)
        train_x = stdz.transform(train_x)
        val_x = stdz.transform(val_x)
        test_x = stdz.transform(test_x)

    train_ds = NextStateWindowDataset(train_x, seq_len=seq_len)
    val_ds = NextStateWindowDataset(val_x, seq_len=seq_len)
    test_ds = NextStateWindowDataset(test_x, seq_len=seq_len)
    return train_ds, val_ds, test_ds, feature_cols, stdz


# =========================================================
# Train/Eval loops
# =========================================================

@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> float:
    model.eval()
    total_loss = 0.0
    total_n = 0

    for x_seq, y_next in loader:
        x_seq = x_seq.to(device)
        y_next = y_next.to(device)

        y_pred = model(x_seq)
        loss = loss_fn(y_pred, y_next)

        bs = x_seq.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(1, total_n)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_clip: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0

    for x_seq, y_next in loader:
        x_seq = x_seq.to(device)
        y_next = y_next.to(device)

        optimizer.zero_grad(set_to_none=True)
        y_pred = model(x_seq)
        loss = loss_fn(y_pred, y_next)
        loss.backward()

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        bs = x_seq.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(1, total_n)


# =========================================================
# Prediction collection & plotting
# =========================================================

@torch.no_grad()
def collect_true_pred(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect y_true and y_pred across loader. Returns arrays:
      y_true: (N, D)
      y_pred: (N, D)
    """
    model.eval()
    ys_true = []
    ys_pred = []

    for bi, (x_seq, y_next) in enumerate(loader):
        x_seq = x_seq.to(device)
        y_next = y_next.to(device)

        y_pred = model(x_seq)

        ys_true.append(y_next.detach().cpu().numpy())
        ys_pred.append(y_pred.detach().cpu().numpy())

        if max_batches is not None and (bi + 1) >= max_batches:
            break

    y_true = np.concatenate(ys_true, axis=0) if ys_true else np.zeros((0, 0), dtype=np.float32)
    y_pred = np.concatenate(ys_pred, axis=0) if ys_pred else np.zeros((0, 0), dtype=np.float32)
    return y_true, y_pred


def plot_true_vs_pred_curves(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Optional[str] = None,
    dims: int = 3,
    max_points: int = 2000,
) -> plt.Figure:
    """
    Plot time-indexed curves for a few dimensions: true vs pred.
    """
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("y_true/y_pred must be 2D arrays (N,D).")

    n = min(len(y_true), len(y_pred), max_points)
    d = min(y_true.shape[1], y_pred.shape[1], max(1, dims))

    fig = plt.figure(figsize=(10, 3.2 * d))
    for i in range(d):
        ax = fig.add_subplot(d, 1, i + 1)
        ax.plot(y_true[:n, i], label="true", linewidth=2)
        ax.plot(y_pred[:n, i], label="pred", linestyle="--")
        ax.set_title(f"{title} | dim {i}")
        ax.set_xlabel("sample index")
        ax.set_ylabel("value")
        ax.legend(loc="best")

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=160)
    return fig


# =========================================================
# Free rollout
# =========================================================

@torch.no_grad()
def free_rollout(
    model: nn.Module,
    series: np.ndarray,
    seq_len: int,
    start_index: int,
    horizon: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Closed-loop rollout:
      - start from a real window series[start_index : start_index+seq_len]
      - predict next state
      - append prediction, slide window (use prediction as next input)
      - compare against ground-truth series

    Inputs:
      series: standardized feature series (T,D)
    Returns:
      y_true: (H, D) ground truth for steps [start_index+seq_len ... start_index+seq_len+H-1]
      y_pred: (H, D) predictions
      mse: scalar mse over rollout
      mse_per_step: (H,) mse per step
    """
    if series.ndim != 2:
        raise ValueError("series must be (T,D)")
    T = len(series)
    D = series.shape[1]
    if start_index < 0:
        start_index = 0

    max_h = T - (start_index + seq_len)
    if max_h <= 0:
        raise ValueError("Not enough data for rollout: adjust start_index/seq_len.")
    H = min(int(horizon), int(max_h))

    window = series[start_index:start_index + seq_len].copy()  # (K,D)
    preds = []
    trues = []

    for k in range(H):
        x_seq = torch.from_numpy(window[None, :, :]).to(device)  # (1,K,D)
        y_hat = model(x_seq).detach().cpu().numpy().reshape(D)
        y_true = series[start_index + seq_len + k]  # (D,)

        preds.append(y_hat)
        trues.append(y_true)

        # slide: drop first, append predicted
        window = np.concatenate([window[1:], y_hat[None, :]], axis=0)

    y_pred = np.stack(preds, axis=0).astype(np.float32)
    y_true = np.stack(trues, axis=0).astype(np.float32)

    mse_per_step = ((y_pred - y_true) ** 2).mean(axis=1)
    mse = float(mse_per_step.mean())
    return y_true, y_pred, mse, mse_per_step


def plot_rollout(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mse_per_step: np.ndarray,
    title: str,
    out_path: Optional[str] = None,
    dims: int = 3,
    max_points: int = 2000,
) -> plt.Figure:
    H = min(len(y_true), max_points)
    d = min(y_true.shape[1], max(1, dims))

    fig = plt.figure(figsize=(10, 3.2 * (d + 1)))

    # dims
    for i in range(d):
        ax = fig.add_subplot(d + 1, 1, i + 1)
        ax.plot(y_true[:H, i], label="true", linewidth=2)
        ax.plot(y_pred[:H, i], label="pred", linestyle="--")
        ax.set_title(f"{title} | dim {i}")
        ax.set_xlabel("rollout step")
        ax.set_ylabel("value")
        ax.legend(loc="best")

    # mse curve
    ax = fig.add_subplot(d + 1, 1, d + 1)
    ax.plot(mse_per_step[:H], linewidth=2)
    ax.set_title(f"{title} | MSE per step")
    ax.set_xlabel("rollout step")
    ax.set_ylabel("mse")

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=160)
    return fig


# =========================================================
# Checkpointing
# =========================================================

def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    meta: Dict,
    feature_cols: List[str],
    stdz: Optional[Standardizer],
    epoch: int,
    best_val: float,
) -> None:
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "cfg": asdict(cfg),
        "meta": meta,
        "feature_cols": feature_cols,
        "standardizer": None if stdz is None else stdz.state_dict(),
        "epoch": epoch,
        "best_val": best_val,
    }
    torch.save(ckpt, path)


# =========================================================
# Main
# =========================================================

def main(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = get_device()
    print("Device:", device)

    # ---- output layout ----
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg.out_dir, f"{cfg.run_name}_{run_id}")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    fig_dir = os.path.join(run_dir, "figures")
    ensure_dir(run_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(fig_dir)

    # save cfg
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    writer = SummaryWriter(log_dir=run_dir)

    # =========================
    # 1) Build raw data + split
    # =========================
    builder = TrigonometricThreeInputDatasetBuilder(
        T=cfg.T,
        dt=cfg.dt,
        mode=cfg.mode,            # type: ignore
        noise_std=cfg.noise_std,
        seed=cfg.seed,
        split_train=cfg.split_train,
        split_val=cfg.split_val,
        autosave=False,
        save_dir=None,
        basename="trig_3input",
    )
    train_df, val_df, test_df, meta = builder.build()

    feature_cols = infer_feature_columns(meta)
    input_dim = len(feature_cols)

    print("Mode:", cfg.mode)
    print("Feature cols:", feature_cols)
    print("Input dim:", input_dim)
    print("Split sizes:", len(train_df), len(val_df), len(test_df))

    # =========================
    # 2) Window datasets + std
    # =========================
    train_ds, val_ds, test_ds, _, stdz = build_datasets_from_splits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        meta=meta,
        seq_len=cfg.seq_len,
        standardize=cfg.standardize,
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and device.type == "cuda",
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and device.type == "cuda",
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and device.type == "cuda",
    )

    x_seq, y_next = next(iter(train_dl))
    print("Batch shapes:", tuple(x_seq.shape), tuple(y_next.shape))  # (B,K,D), (B,D)

    # =========================
    # 3) Model / opt
    # =========================
    model = LSTMStatePredictor(
        input_dim=input_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(device)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    # Optional: scheduler (kept simple; you can swap to CosineAnnealingLR etc.)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=True,
    )

    # =========================
    # 4) Train loop
    # =========================
    best_val = float("inf")
    best_path = os.path.join(ckpt_dir, "best.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        train_mse = train_epoch(
            model=model,
            loader=train_dl,
            device=device,
            loss_fn=loss_fn,
            optimizer=optimizer,
            grad_clip=cfg.grad_clip,
        )
        val_mse = eval_epoch(model, val_dl, device, loss_fn)
        test_mse = eval_epoch(model, test_dl, device, loss_fn)

        # scheduler step on val
        scheduler.step(val_mse)

        # log scalars
        writer.add_scalar("mse/train", train_mse, epoch)
        writer.add_scalar("mse/val", val_mse, epoch)
        writer.add_scalar("mse/test", test_mse, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        # checkpointing
        improved = val_mse < best_val
        if improved:
            best_val = val_mse
            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                cfg=cfg,
                meta=meta,
                feature_cols=feature_cols,
                stdz=stdz,
                epoch=epoch,
                best_val=best_val,
            )
        if not cfg.save_best_only:
            save_checkpoint(
                path=last_path,
                model=model,
                optimizer=optimizer,
                cfg=cfg,
                meta=meta,
                feature_cols=feature_cols,
                stdz=stdz,
                epoch=epoch,
                best_val=best_val,
            )

        dt_sec = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train {train_mse:.6f} | val {val_mse:.6f} | test {test_mse:.6f} | "
            f"best_val {best_val:.6f} | {dt_sec:.2f}s"
        )

    # Always save last as well for convenience
    save_checkpoint(
        path=last_path,
        model=model,
        optimizer=optimizer,
        cfg=cfg,
        meta=meta,
        feature_cols=feature_cols,
        stdz=stdz,
        epoch=cfg.epochs,
        best_val=best_val,
    )

    # =========================
    # 5) Load best & final eval
    # =========================
    print("\nLoading best checkpoint for final analysis:", best_path)
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    final_train_mse = eval_epoch(model, train_dl, device, loss_fn)
    final_val_mse = eval_epoch(model, val_dl, device, loss_fn)
    final_test_mse = eval_epoch(model, test_dl, device, loss_fn)
    print(f"Final (best) MSE | train {final_train_mse:.6f} | val {final_val_mse:.6f} | test {final_test_mse:.6f}")

    writer.add_hparams(
        hparam_dict={
            "seq_len": cfg.seq_len,
            "hidden_dim": cfg.hidden_dim,
            "num_layers": cfg.num_layers,
            "dropout": cfg.dropout,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "noise_std": cfg.noise_std,
            "mode": cfg.mode,
        },
        metric_dict={
            "hparam/best_val_mse": best_val,
            "hparam/final_test_mse": final_test_mse,
        },
    )

    # =========================
    # 6) Collect true/pred after training (no per-epoch plotting)
    # =========================
    # Collect limited batches to keep it reasonable; increase if you want.
    ytr_train, ypr_train = collect_true_pred(model, train_dl, device, max_batches=20)
    ytr_val, ypr_val = collect_true_pred(model, val_dl, device, max_batches=20)
    ytr_test, ypr_test = collect_true_pred(model, test_dl, device, max_batches=40)

    # Optionally inverse-transform to original scale for visualization
    def maybe_inv(x: np.ndarray) -> np.ndarray:
        if stdz is None:
            return x
        return stdz.inverse_transform(x)

    ytr_train_u, ypr_train_u = maybe_inv(ytr_train), maybe_inv(ypr_train)
    ytr_val_u, ypr_val_u = maybe_inv(ytr_val), maybe_inv(ypr_val)
    ytr_test_u, ypr_test_u = maybe_inv(ytr_test), maybe_inv(ypr_test)

    fig_train = plot_true_vs_pred_curves(
        ytr_train_u, ypr_train_u,
        title="Train true vs pred",
        out_path=os.path.join(fig_dir, "true_pred_train.png"),
        dims=min(cfg.rollout_plot_dims, input_dim),
    )
    fig_val = plot_true_vs_pred_curves(
        ytr_val_u, ypr_val_u,
        title="Val true vs pred",
        out_path=os.path.join(fig_dir, "true_pred_val.png"),
        dims=min(cfg.rollout_plot_dims, input_dim),
    )
    fig_test = plot_true_vs_pred_curves(
        ytr_test_u, ypr_test_u,
        title="Test true vs pred",
        out_path=os.path.join(fig_dir, "true_pred_test.png"),
        dims=min(cfg.rollout_plot_dims, input_dim),
    )

    writer.add_figure("true_pred/train", fig_train, global_step=cfg.epochs)
    writer.add_figure("true_pred/val", fig_val, global_step=cfg.epochs)
    writer.add_figure("true_pred/test", fig_test, global_step=cfg.epochs)

    # =========================
    # 7) Free rollout on test split (standardized series!)
    # =========================
    # Rebuild the standardized test series used by test_ds
    # (test_ds.series is already standardized if cfg.standardize=True)
    test_series_std = test_ds.series  # (T_test, D)

    y_true_roll, y_pred_roll, rollout_mse, mse_per_step = free_rollout(
        model=model,
        series=test_series_std,
        seq_len=cfg.seq_len,
        start_index=cfg.rollout_start_index,
        horizon=cfg.rollout_horizon,
        device=device,
    )
    print(f'Free rollout MSE: {rollout_mse:.6f}')
    # inverse for plotting
    y_true_roll_u = maybe_inv(y_true_roll)
    y_pred_roll_u = maybe_inv(y_pred_roll)

    writer.add_scalar("rollout/mse", rollout_mse, cfg.epochs)
    # You can also log mean MSE over first 50 steps, etc.
    if len(mse_per_step) >= 50:
        writer.add_scalar("rollout/mse_first50", float(mse_per_step[:50].mean()), cfg.epochs)

    fig_roll = plot_rollout(
        y_true=y_true_roll_u,
        y_pred=y_pred_roll_u,
        mse_per_step=mse_per_step,
        title=f"Free rollout (H={len(y_true_roll)})",
        out_path=os.path.join(fig_dir, "free_rollout.png"),
        dims=min(cfg.rollout_plot_dims, input_dim),
    )
    writer.add_figure("rollout/free", fig_roll, global_step=cfg.epochs)

    # save a small json summary
    summary = {
        "best_val_mse": best_val,
        "final_train_mse": final_train_mse,
        "final_val_mse": final_val_mse,
        "final_test_mse": final_test_mse,
        "rollout_mse": rollout_mse,
        "run_dir": run_dir,
        "checkpoint_best": best_path,
        "checkpoint_last": last_path,
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    writer.flush()
    writer.close()

    # If you are running interactively, show figures (TkAgg path)
    # (If Agg fallback occurred, show() might no-op; files are still saved.)
    try:
        plt.show()
    except Exception:
        pass

    print("\nDone. Run TensorBoard with:")
    print(f"  tensorboard --logdir {cfg.out_dir}")
    print("Run dir:", run_dir)


if __name__ == "__main__":
    # Simple no-arg run; if you want argparse, tell me你常用的参数风格，我可以补上
    cfg = TrainConfig()
    main(cfg)
