from __future__ import annotations

import os
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple, List

import numpy as np
import torch
import torch.nn as nn

from simulator_dataset import TransitionData, make_dataloaders
from model import LSTMDigitalTwin


# =========================================================
# Standardizer
# =========================================================
class Standardizer:
    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray):
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer not fitted")
        return (x - self.mean_) / (self.std_ + self.eps)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer not fitted")
        return x * (self.std_ + self.eps) + self.mean_

    def to_dict(self) -> Dict[str, Any]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer not fitted")
        return {
            "eps": self.eps,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Standardizer":
        s = Standardizer(eps=float(d["eps"]))
        s.mean_ = np.asarray(d["mean"], dtype=np.float32)
        s.std_ = np.asarray(d["std"], dtype=np.float32)
        return s


def save_scalers(
    out_path: str,
    x_scaler: Standardizer,
    s_scaler: Standardizer,
    r_scaler: Standardizer,
):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "x_scaler": x_scaler.to_dict(),
                "s_scaler": s_scaler.to_dict(),
                "r_scaler": r_scaler.to_dict(),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


def load_scalers(path: str):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    x_scaler = Standardizer.from_dict(d["x_scaler"])
    s_scaler = Standardizer.from_dict(d["s_scaler"])
    r_scaler = Standardizer.from_dict(d["r_scaler"])
    return x_scaler, s_scaler, r_scaler


# =========================================================
# Stats
# =========================================================

@dataclass
class TrainStats:
    epoch: List[int]

    train_total_loss: List[float]
    train_state_loss: List[float]
    train_reward_loss: List[float]
    train_state_dim_loss: List[List[float]]   # [[dim0, dim1, dim2], ...]

    val_total_loss: List[float]
    val_state_loss: List[float]
    val_reward_loss: List[float]
    val_state_dim_loss: List[List[float]]     # [[dim0, dim1, dim2], ...]

    test_total_loss: float
    test_state_loss: float
    test_reward_loss: float
    test_state_dim_loss: List[float]

    reward_loss_weight: float


# =========================================================
# Data preparation
# =========================================================
def contiguous_split_arrays(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    next_states: np.ndarray,
    split: Tuple[float, float, float],
):
    if not np.isclose(sum(split), 1.0):
        raise ValueError("split ratios must sum to 1.0")

    T = states.shape[0]
    n_train = int(T * split[0])
    n_val = int(T * split[1])

    train = (
        states[:n_train],
        actions[:n_train],
        rewards[:n_train],
        next_states[:n_train],
    )
    val = (
        states[n_train:n_train + n_val],
        actions[n_train:n_train + n_val],
        rewards[n_train:n_train + n_val],
        next_states[n_train:n_train + n_val],
    )
    test = (
        states[n_train + n_val:],
        actions[n_train + n_val:],
        rewards[n_train + n_val:],
        next_states[n_train + n_val:],
    )
    return train, val, test


def apply_scalers_to_data(
    data: TransitionData,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
):
    train, val, test = contiguous_split_arrays(
        data.states, data.actions, data.rewards, data.next_states, split
    )

    train_s, train_a, train_r, train_sn = train
    val_s, val_a, val_r, val_sn = val
    test_s, test_a, test_r, test_sn = test

    train_x = np.concatenate([train_s, train_a], axis=-1).astype(np.float32)
    val_x = np.concatenate([val_s, val_a], axis=-1).astype(np.float32)
    test_x = np.concatenate([test_s, test_a], axis=-1).astype(np.float32)

    x_scaler = Standardizer().fit(train_x)
    s_scaler = Standardizer().fit(train_sn.astype(np.float32))
    r_scaler = Standardizer().fit(train_r.astype(np.float32))

    def _transform_split(s, a, r, sn):
        x = np.concatenate([s, a], axis=-1).astype(np.float32)
        x = x_scaler.transform(x)
        s_norm = x[:, :s.shape[1]]
        a_norm = x[:, s.shape[1]:]
        r_norm = r_scaler.transform(r.astype(np.float32))
        sn_norm = s_scaler.transform(sn.astype(np.float32))
        return s_norm, a_norm, r_norm, sn_norm

    train_norm = _transform_split(train_s, train_a, train_r, train_sn)
    val_norm = _transform_split(val_s, val_a, val_r, val_sn)
    test_norm = _transform_split(test_s, test_a, test_r, test_sn)

    return train_norm, val_norm, test_norm, x_scaler, s_scaler, r_scaler


class PreNormalizedTransitionDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
    ):
        self.states = np.asarray(states, dtype=np.float32)
        self.actions = np.asarray(actions, dtype=np.float32)
        self.rewards = np.asarray(rewards, dtype=np.float32)
        self.next_states = np.asarray(next_states, dtype=np.float32)

    def __len__(self):
        return self.states.shape[0]

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_states[idx]),
        )


def make_normalized_dataloaders(
    data: TransitionData,
    batch_size: int,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
):
    train_norm, val_norm, test_norm, x_scaler, s_scaler, r_scaler = apply_scalers_to_data(data, split)

    train_ds = PreNormalizedTransitionDataset(*train_norm)
    val_ds = PreNormalizedTransitionDataset(*val_norm)
    test_ds = PreNormalizedTransitionDataset(*test_norm)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, x_scaler, s_scaler, r_scaler


# =========================================================
# Eval helper
# =========================================================
def per_dim_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    pred, target: [B, D]
    return: [D]
    """
    return ((pred - target) ** 2).mean(dim=0)


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    device,
    reward_loss_weight: float = 1.0,
):
    model.eval()

    running_total = 0.0
    running_state = 0.0
    running_reward = 0.0
    running_state_dim = None
    n_batches = 0

    mse_loss = nn.MSELoss()

    for s_t, a_t, r_t, s_next in loader:
        s_t = s_t.to(device).float()
        a_t = a_t.to(device).float()
        r_t = r_t.to(device).float()
        s_next = s_next.to(device).float()

        s_pred, r_pred = model(s_t, a_t, h=None)

        loss_state = mse_loss(s_pred, s_next)
        loss_reward = mse_loss(r_pred, r_t)
        loss = loss_state + reward_loss_weight * loss_reward

        loss_state_dim = per_dim_mse(s_pred, s_next).detach().cpu().numpy()

        running_total += float(loss.item())
        running_state += float(loss_state.item())
        running_reward += float(loss_reward.item())

        if running_state_dim is None:
            running_state_dim = np.zeros_like(loss_state_dim, dtype=np.float64)
        running_state_dim += loss_state_dim

        n_batches += 1

    if n_batches == 0:
        raise ValueError("Empty loader in evaluate_model")

    return {
        "total_loss": running_total / n_batches,
        "state_loss": running_state / n_batches,
        "reward_loss": running_reward / n_batches,
        "state_dim_loss": (running_state_dim / n_batches).tolist(),
    }


# =========================================================
# Train entry
# =========================================================
def train_and_save(
    data: TransitionData,
    out_dir: str,
    batch_size: int = 128,
    epochs: int = 50,
    lr: float = 1e-3,
    hidden_dim: int = 64,
    num_layers: int = 1,
    reward_loss_weight: float = 1.0,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    device: str = "cpu",
):
    os.makedirs(out_dir, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)

    device_t = torch.device(device)

    train_loader, val_loader, test_loader, x_scaler, s_scaler, r_scaler = make_normalized_dataloaders(
        data=data,
        batch_size=batch_size,
        split=split,
    )

    state_dim = int(data.states.shape[1])
    action_dim = int(data.actions.shape[1])

    model = LSTMDigitalTwin(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    ).to(device_t)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    stats = TrainStats(
        epoch=[],

        train_total_loss=[],
        train_state_loss=[],
        train_reward_loss=[],
        train_state_dim_loss=[],

        val_total_loss=[],
        val_state_loss=[],
        val_reward_loss=[],
        val_state_dim_loss=[],

        test_total_loss=0.0,
        test_state_loss=0.0,
        test_reward_loss=0.0,
        test_state_dim_loss=[],

        reward_loss_weight=reward_loss_weight,
    )

    for epoch in range(epochs):
        model.train()

        running_total = 0.0
        running_state = 0.0
        running_reward = 0.0
        running_state_dim = np.zeros(state_dim, dtype=np.float64)
        n_batches = 0

        for s_t, a_t, r_t, s_next in train_loader:
            s_t = s_t.to(device_t).float()
            a_t = a_t.to(device_t).float()
            r_t = r_t.to(device_t).float()
            s_next = s_next.to(device_t).float()

            s_pred, r_pred = model(s_t, a_t, h=None)

            loss_state = mse_loss(s_pred, s_next)
            loss_reward = mse_loss(r_pred, r_t)
            loss = loss_state + reward_loss_weight * loss_reward

            loss_state_dim = per_dim_mse(s_pred, s_next)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_total += float(loss.item())
            running_state += float(loss_state.item())
            running_reward += float(loss_reward.item())
            running_state_dim += loss_state_dim.detach().cpu().numpy()

            n_batches += 1

        train_metrics = {
            "total_loss": running_total / max(n_batches, 1),
            "state_loss": running_state / max(n_batches, 1),
            "reward_loss": running_reward / max(n_batches, 1),
            "state_dim_loss": (running_state_dim / max(n_batches, 1)).tolist(),
        }

        val_metrics = evaluate_model(
            model=model,
            loader=val_loader,
            device=device_t,
            reward_loss_weight=reward_loss_weight,
        )

        stats.epoch.append(epoch)

        stats.train_total_loss.append(train_metrics["total_loss"])
        stats.train_state_loss.append(train_metrics["state_loss"])
        stats.train_reward_loss.append(train_metrics["reward_loss"])
        stats.train_state_dim_loss.append(train_metrics["state_dim_loss"])

        stats.val_total_loss.append(val_metrics["total_loss"])
        stats.val_state_loss.append(val_metrics["state_loss"])
        stats.val_reward_loss.append(val_metrics["reward_loss"])
        stats.val_state_dim_loss.append(val_metrics["state_dim_loss"])

        print(
            f"[TRAIN] Epoch {epoch:03d} | "
            f"train_total={train_metrics['total_loss']:.6f} | "
            f"train_state={train_metrics['state_loss']:.6f} | "
            f"train_reward={train_metrics['reward_loss']:.6f} | "
            f"val_total={val_metrics['total_loss']:.6f}"
        )

    test_metrics = evaluate_model(
        model=model,
        loader=test_loader,
        device=device_t,
        reward_loss_weight=reward_loss_weight,
    )

    stats.test_total_loss = float(test_metrics["total_loss"])
    stats.test_state_loss = float(test_metrics["state_loss"])
    stats.test_reward_loss = float(test_metrics["reward_loss"])
    stats.test_state_dim_loss = list(test_metrics["state_dim_loss"])

    ckpt_path = os.path.join(out_dir, "model.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "state_dim": state_dim,
                "action_dim": action_dim,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
            },
        },
        ckpt_path,
    )

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "state_dim": state_dim,
                "action_dim": action_dim,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "batch_size": batch_size,
                "epochs": epochs,
                "lr": lr,
                "reward_loss_weight": reward_loss_weight,
                "split": split,
                "seed": seed,
                "device": str(device_t),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    save_scalers(os.path.join(out_dir, "scalers.json"), x_scaler, s_scaler, r_scaler)

    with open(os.path.join(out_dir, "train_stats.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(stats), f, indent=2, ensure_ascii=False)

    print(f"[TRAIN] Saved model to {ckpt_path}")
    print(f"[TRAIN] Saved stats to {os.path.join(out_dir, 'train_stats.json')}")

    return model, stats


# =========================================================
# Load helper
# =========================================================
def load_trained_model(model_dir: str, device: str = "cpu"):
    ckpt_path = os.path.join(model_dir, "model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["model_config"]

    model = LSTMDigitalTwin(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x_scaler, s_scaler, r_scaler = load_scalers(os.path.join(model_dir, "scalers.json"))

    return model, cfg, x_scaler, s_scaler, r_scaler