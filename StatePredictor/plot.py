from __future__ import annotations

import os
import json
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# Utils
# =========================================================
def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# =========================================================
# 1. Train loss plot
# =========================================================
def plot_train_stats(stats_path: str, out_dir: str):
    _ensure_dir(out_dir)

    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Train stats not found: {stats_path}")

    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    epoch = stats["epoch"]

    # ---------- FIG 1: total loss ----------
    plt.figure(figsize=(8, 5))
    plt.plot(epoch, stats["train_total_loss"], label="train_total_loss")
    plt.plot(epoch, stats["val_total_loss"], label="val_total_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Total Loss Curve")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, "train_total_loss.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")

    # ---------- FIG 2: state vs reward ----------
    plt.figure(figsize=(8, 5))
    plt.plot(epoch, stats["train_state_loss"], label="train_state_loss")
    plt.plot(epoch, stats["train_reward_loss"], label="train_reward_loss")
    plt.plot(epoch, stats["val_state_loss"], label="val_state_loss")
    plt.plot(epoch, stats["val_reward_loss"], label="val_reward_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("State & Reward Loss")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, "train_split_loss.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


# =========================================================
# Load rollout
# =========================================================
def _load_rollout(rollout_path: str):
    if not os.path.exists(rollout_path):
        raise FileNotFoundError(f"Rollout file not found: {rollout_path}")

    d = np.load(rollout_path)

    return {
        "input_state": d["input_state"],
        "input_action": d["input_action"],
        "true_state": d["true_state"],
        "pred_state": d["pred_state"],
        "true_reward": d["true_reward"],
        "pred_reward": d["pred_reward"],
    }


# =========================================================
# 2. State trend (3 subplots)
# =========================================================
def plot_rollout_state(rollout_path: str, out_dir: str):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_s = d["true_state"]
    pred_s = d["pred_state"]

    T = true_s.shape[0]
    t = np.arange(T)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    for i in range(3):
        axes[i].plot(t, true_s[:, i], label="true")
        axes[i].plot(t, pred_s[:, i], label="pred")
        axes[i].set_title(f"State dim {i}")
        axes[i].legend()

    axes[-1].set_xlabel("time")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "rollout_state_trend.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


# =========================================================
# 3. Reward trend（单独一张）
# =========================================================
def plot_rollout_reward(rollout_path: str, out_dir: str):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_r = d["true_reward"]
    pred_r = d["pred_reward"]

    T = true_r.shape[0]
    t = np.arange(T)

    plt.figure(figsize=(10, 4))
    plt.plot(t, true_r[:, 0], label="true_reward")
    plt.plot(t, pred_r[:, 0], label="pred_reward")
    plt.xlabel("time")
    plt.ylabel("reward")
    plt.title("Reward Trend")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, "rollout_reward_trend.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


# =========================================================
# 4. Scatter fit（state + reward）
# =========================================================
def plot_rollout_scatter(rollout_path: str, out_dir: str):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_s = d["true_state"]
    pred_s = d["pred_state"]
    true_r = d["true_reward"]
    pred_r = d["pred_reward"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    names = ["state dim0", "state dim1", "state dim2", "reward"]

    xs = [
        true_s[:, 0],
        true_s[:, 1],
        true_s[:, 2],
        true_r[:, 0],
    ]

    ys = [
        pred_s[:, 0],
        pred_s[:, 1],
        pred_s[:, 2],
        pred_r[:, 0],
    ]

    for ax, name, x, y in zip(axes, names, xs, ys):
        ax.scatter(x, y, s=8, alpha=0.6)

        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], "--")

        ax.set_title(name)
        ax.set_xlabel("true")
        ax.set_ylabel("pred")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "rollout_scatter.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")