# dataset.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# -----------------------------
# 1) Feature column resolver
# -----------------------------
def infer_feature_columns(meta: Dict) -> List[str]:
    """
    Decide which columns to use as model inputs based on meta["mode"].
    mode="sin"  -> ["x1","x2","x3"]
    mode="cos"  -> ["x1","x2","x3"]
    mode="both" -> ["x1_sin","x1_cos","x2_sin","x2_cos","x3_sin","x3_cos"]
    """
    mode = meta.get("mode", None)
    if mode not in ("sin", "cos", "both"):
        raise ValueError(f"meta['mode'] must be one of 'sin','cos','both', got: {mode}")

    if mode in ("sin", "cos"):
        cols = ["x1", "x2", "x3"]
    else:
        cols = ["x1_sin", "x1_cos", "x2_sin", "x2_cos", "x3_sin", "x3_cos"]

    # optional sanity: ensure meta has these columns
    meta_cols = meta.get("columns", [])
    if meta_cols:
        missing = [c for c in cols if c not in meta_cols]
        if missing:
            raise ValueError(f"Missing required columns {missing} in meta['columns'].")

    return cols


# -----------------------------
# 2) Standardizer
# -----------------------------
@dataclass
class Standardizer:
    mean: np.ndarray  # (D,)
    std: np.ndarray   # (D,)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + 1e-8)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * (self.std + 1e-8) + self.mean


def fit_standardizer(df: pd.DataFrame, feature_cols: List[str]) -> Standardizer:
    X = df[feature_cols].to_numpy(dtype=np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    return Standardizer(mean=mean, std=std)


# -----------------------------
# 3) Sliding window dataset
# -----------------------------
class NextStateWindowDataset(Dataset):
    """
    Windowed next-step prediction dataset.

    Given a multivariate time series X of shape (T, D),
    create samples:
      x_seq  = X[t-K+1 : t+1]   shape (K, D)
      y_next = X[t+1]           shape (D)

    Notes:
    - This is the standard "state predictor" setup for LSTM/GRU.
    - Split should be time-ordered (train/val/test already handled by builder).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        seq_len: int,
        standardizer: Optional[Standardizer] = None,
    ):
        if seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        self.seq_len = int(seq_len)
        self.feature_cols = list(feature_cols)

        X = df[self.feature_cols].to_numpy(dtype=np.float32)  # (T, D)
        if standardizer is not None:
            X = standardizer.transform(X)

        self.X = torch.tensor(X, dtype=torch.float32)  # (T, D)
        self.T = self.X.size(0)
        self.D = self.X.size(1)

        # valid indices t: K-1 .. T-2 because y is t+1
        self.valid_t = list(range(self.seq_len - 1, self.T - 1))

    def __len__(self) -> int:
        return len(self.valid_t)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        t = self.valid_t[idx]
        K = self.seq_len
        x_seq = self.X[t - K + 1 : t + 1, :]  # (K, D)
        y_next = self.X[t + 1, :]             # (D,)
        return x_seq, y_next


# -----------------------------
# 4) Convenience: build datasets from builder outputs
# -----------------------------
def build_datasets_from_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta: Dict,
    seq_len: int,
    standardize: bool = True,
) -> Tuple[NextStateWindowDataset, NextStateWindowDataset, NextStateWindowDataset, List[str], Optional[Standardizer]]:
    """
    Convenience wrapper:
    - infers feature columns from meta
    - fits standardizer on train only
    - builds window datasets for train/val/test
    - returns (train_ds, val_ds, test_ds, feature_cols, standardizer)
    """
    feature_cols = infer_feature_columns(meta)

    stdz = None
    if standardize:
        stdz = fit_standardizer(train_df, feature_cols)

    train_ds = NextStateWindowDataset(train_df, feature_cols, seq_len=seq_len, standardizer=stdz)
    val_ds = NextStateWindowDataset(val_df, feature_cols, seq_len=seq_len, standardizer=stdz)
    test_ds = NextStateWindowDataset(test_df, feature_cols, seq_len=seq_len, standardizer=stdz)

    return train_ds, val_ds, test_ds, feature_cols, stdz
