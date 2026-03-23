from __future__ import annotations

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# =========================================================
# Utils
# =========================================================
def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def smooth_series(x, method="ema", window=11, alpha=0.2):
    x = np.asarray(x, dtype=np.float64)

    if len(x) == 0:
        return x

    if method == "ma":
        if window <= 1:
            return x
        kernel = np.ones(window, dtype=np.float64) / float(window)
        return np.convolve(x, kernel, mode="same")

    if method == "ema":
        y = np.zeros_like(x, dtype=np.float64)
        y[0] = x[0]
        for i in range(1, len(x)):
            y[i] = alpha * x[i] + (1.0 - alpha) * y[i - 1]
        return y

    raise ValueError(f"Unknown smoothing method: {method}")


def _maybe_smooth(x, smooth=True, method="ema", window=11, alpha=0.2):
    x = np.asarray(x, dtype=np.float64)
    if not smooth:
        return x
    return smooth_series(x, method=method, window=window, alpha=alpha)


# =========================================================
# Loaders
# =========================================================
def _load_train_stats(stats_path: str):
    if os.path.isdir(stats_path):
        raise ValueError(f"Expected file but got directory: {stats_path}")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Train stats not found: {stats_path}")

    with open(stats_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_rollout(rollout_path: str):
    if os.path.isdir(rollout_path):
        raise ValueError(f"Expected file but got directory: {rollout_path}")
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


def _compute_rollout_losses(rollout_path: str):
    d = _load_rollout(rollout_path)

    true_s = np.asarray(d["true_state"], dtype=np.float64)
    pred_s = np.asarray(d["pred_state"], dtype=np.float64)
    true_r = np.asarray(d["true_reward"], dtype=np.float64).reshape(-1)
    pred_r = np.asarray(d["pred_reward"], dtype=np.float64).reshape(-1)

    state_sq = (pred_s - true_s) ** 2
    reward_sq = (pred_r - true_r) ** 2

    state_general_t = state_sq.mean(axis=1)
    state_dim_t = state_sq
    reward_t = reward_sq
    total_t = state_general_t + reward_t

    return {
        "state_general_t": state_general_t,
        "state_dim_t": state_dim_t,
        "reward_t": reward_t,
        "total_t": total_t,
        "state_general_mean": float(state_general_t.mean()),
        "state_dim_mean": state_dim_t.mean(axis=0).tolist(),
        "reward_mean": float(reward_t.mean()),
        "total_mean": float(total_t.mean()),
    }


# =========================================================
# Loss plots
# state:
#   1) train state loss: total + dim0 + dim1 + dim2 + test points
#   2) val state loss:   total + dim0 + dim1 + dim2 + test points
#   3) rollout state loss: total + dim0 + dim1 + dim2 + test points
# reward:
#   4) train reward loss + test point
#   5) val reward loss + test point
#   6) rollout reward loss + test point
# =========================================================
def _plot_state_split_loss(
    x,
    total,
    dim_loss,
    test_total,
    test_dim,
    title,
    xlabel,
    out_path,
    smooth=True,
    method="ema",
    window=11,
    alpha=0.2,
):
    x = np.asarray(x, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64)
    dim_loss = np.asarray(dim_loss, dtype=np.float64)
    test_dim = np.asarray(test_dim, dtype=np.float64)

    total = _maybe_smooth(total, smooth, method, window, alpha)
    dim0 = _maybe_smooth(dim_loss[:, 0], smooth, method, window, alpha)
    dim1 = _maybe_smooth(dim_loss[:, 1], smooth, method, window, alpha)
    dim2 = _maybe_smooth(dim_loss[:, 2], smooth, method, window, alpha)

    plt.figure(figsize=(9, 5))
    plt.plot(x, total, label="total")
    plt.plot(x, dim0, label="dim0")
    plt.plot(x, dim1, label="dim1")
    plt.plot(x, dim2, label="dim2")

    x_test = x[-1] if len(x) > 0 else 0.0
    plt.scatter([x_test], [float(test_total)], s=70, marker="o", label="test_total")
    plt.scatter([x_test], [float(test_dim[0])], s=70, marker="s", label="test_dim0")
    plt.scatter([x_test], [float(test_dim[1])], s=70, marker="^", label="test_dim1")
    plt.scatter([x_test], [float(test_dim[2])], s=70, marker="D", label="test_dim2")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


def _plot_reward_split_loss(
    x,
    reward_loss,
    test_reward,
    title,
    xlabel,
    out_path,
    smooth=True,
    method="ema",
    window=11,
    alpha=0.2,
):
    x = np.asarray(x, dtype=np.float64)
    reward_loss = np.asarray(reward_loss, dtype=np.float64)
    reward_loss = _maybe_smooth(reward_loss, smooth, method, window, alpha)

    plt.figure(figsize=(9, 5))
    plt.plot(x, reward_loss, label="reward")
    x_test = x[-1] if len(x) > 0 else 0.0
    plt.scatter([x_test], [float(test_reward)], s=70, marker="o", label="test_reward")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


def plot_train_state_loss(
    stats_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
):
    _ensure_dir(out_dir)
    stats = _load_train_stats(stats_path)

    x = np.asarray(stats["epoch"], dtype=np.int64)
    total = np.asarray(stats["train_state_loss"], dtype=np.float64)
    dim_loss = np.asarray(stats["train_state_dim_loss"], dtype=np.float64)
    test_total = float(stats["test_state_loss"])
    test_dim = np.asarray(stats["test_state_dim_loss"], dtype=np.float64)

    _plot_state_split_loss(
        x=x,
        total=total,
        dim_loss=dim_loss,
        test_total=test_total,
        test_dim=test_dim,
        title="Train State Loss",
        xlabel="epoch",
        out_path=os.path.join(out_dir, "train_state_loss.png"),
        smooth=smooth,
        method=method,
        window=window,
        alpha=alpha,
    )


def plot_val_state_loss(
    stats_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
):
    _ensure_dir(out_dir)
    stats = _load_train_stats(stats_path)

    x = np.asarray(stats["epoch"], dtype=np.int64)
    total = np.asarray(stats["val_state_loss"], dtype=np.float64)
    dim_loss = np.asarray(stats["val_state_dim_loss"], dtype=np.float64)
    test_total = float(stats["test_state_loss"])
    test_dim = np.asarray(stats["test_state_dim_loss"], dtype=np.float64)

    _plot_state_split_loss(
        x=x,
        total=total,
        dim_loss=dim_loss,
        test_total=test_total,
        test_dim=test_dim,
        title="Val State Loss",
        xlabel="epoch",
        out_path=os.path.join(out_dir, "val_state_loss.png"),
        smooth=smooth,
        method=method,
        window=window,
        alpha=alpha,
    )


def plot_rollout_state_loss(
    rollout_path: str,
    stats_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
):
    _ensure_dir(out_dir)
    stats = _load_train_stats(stats_path)
    rollout_loss = _compute_rollout_losses(rollout_path)

    x = np.arange(len(rollout_loss["state_general_t"]))
    total = np.asarray(rollout_loss["state_general_t"], dtype=np.float64)
    dim_loss = np.asarray(rollout_loss["state_dim_t"], dtype=np.float64)
    test_total = float(stats["test_state_loss"])
    test_dim = np.asarray(stats["test_state_dim_loss"], dtype=np.float64)

    _plot_state_split_loss(
        x=x,
        total=total,
        dim_loss=dim_loss,
        test_total=test_total,
        test_dim=test_dim,
        title="Rollout State Loss",
        xlabel="time",
        out_path=os.path.join(out_dir, "rollout_state_loss.png"),
        smooth=smooth,
        method=method,
        window=window,
        alpha=alpha,
    )


def plot_train_reward_loss(
    stats_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
):
    _ensure_dir(out_dir)
    stats = _load_train_stats(stats_path)

    x = np.asarray(stats["epoch"], dtype=np.int64)
    reward = np.asarray(stats["train_reward_loss"], dtype=np.float64)
    test_reward = float(stats["test_reward_loss"])

    _plot_reward_split_loss(
        x=x,
        reward_loss=reward,
        test_reward=test_reward,
        title="Train Reward Loss",
        xlabel="epoch",
        out_path=os.path.join(out_dir, "train_reward_loss.png"),
        smooth=smooth,
        method=method,
        window=window,
        alpha=alpha,
    )


def plot_val_reward_loss(
    stats_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
):
    _ensure_dir(out_dir)
    stats = _load_train_stats(stats_path)

    x = np.asarray(stats["epoch"], dtype=np.int64)
    reward = np.asarray(stats["val_reward_loss"], dtype=np.float64)
    test_reward = float(stats["test_reward_loss"])

    _plot_reward_split_loss(
        x=x,
        reward_loss=reward,
        test_reward=test_reward,
        title="Val Reward Loss",
        xlabel="epoch",
        out_path=os.path.join(out_dir, "val_reward_loss.png"),
        smooth=smooth,
        method=method,
        window=window,
        alpha=alpha,
    )


def plot_rollout_reward_loss(
    rollout_path: str,
    stats_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
):
    _ensure_dir(out_dir)
    stats = _load_train_stats(stats_path)
    rollout_loss = _compute_rollout_losses(rollout_path)

    x = np.arange(len(rollout_loss["reward_t"]))
    reward = np.asarray(rollout_loss["reward_t"], dtype=np.float64)
    test_reward = float(stats["test_reward_loss"])

    _plot_reward_split_loss(
        x=x,
        reward_loss=reward,
        test_reward=test_reward,
        title="Rollout Reward Loss",
        xlabel="time",
        out_path=os.path.join(out_dir, "rollout_reward_loss.png"),
        smooth=smooth,
        method=method,
        window=window,
        alpha=alpha,
    )


# =========================================================
# Rollout trend plots
# =========================================================
def plot_rollout_state(
    rollout_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
    show_raw: bool = True,
):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_s = np.asarray(d["true_state"], dtype=np.float64)
    pred_s = np.asarray(d["pred_state"], dtype=np.float64)

    T = true_s.shape[0]
    t = np.arange(T)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    for i in range(3):
        true_curve = _maybe_smooth(true_s[:, i], smooth, method, window, alpha)
        pred_curve = _maybe_smooth(pred_s[:, i], smooth, method, window, alpha)

        if show_raw:
            axes[i].plot(t, true_s[:, i], alpha=0.25, label="true_raw")
            axes[i].plot(t, pred_s[:, i], alpha=0.25, label="pred_raw")

        axes[i].plot(t, true_curve, label="true")
        axes[i].plot(t, pred_curve, label="pred")
        axes[i].set_title(f"State dim {i}")
        axes[i].legend()

    axes[-1].set_xlabel("time")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "rollout_state_trend.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


def plot_rollout_reward(
    rollout_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
    show_raw: bool = True,
):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_r = np.asarray(d["true_reward"], dtype=np.float64).reshape(-1)
    pred_r = np.asarray(d["pred_reward"], dtype=np.float64).reshape(-1)

    T = true_r.shape[0]
    t = np.arange(T)

    true_curve = _maybe_smooth(true_r, smooth, method, window, alpha)
    pred_curve = _maybe_smooth(pred_r, smooth, method, window, alpha)

    plt.figure(figsize=(10, 4))

    if show_raw:
        plt.plot(t, true_r, alpha=0.25, label="true_raw")
        plt.plot(t, pred_r, alpha=0.25, label="pred_raw")

    plt.plot(t, true_curve, label="true_reward")
    plt.plot(t, pred_curve, label="pred_reward")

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
# Scatter fit
# =========================================================
def plot_rollout_scatter(rollout_path: str, out_dir: str):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_s = np.asarray(d["true_state"], dtype=np.float64)
    pred_s = np.asarray(d["pred_state"], dtype=np.float64)
    true_r = np.asarray(d["true_reward"], dtype=np.float64).reshape(-1)
    pred_r = np.asarray(d["pred_reward"], dtype=np.float64).reshape(-1)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    names = ["state dim0", "state dim1", "state dim2", "reward"]

    xs = [true_s[:, 0], true_s[:, 1], true_s[:, 2], true_r]
    ys = [pred_s[:, 0], pred_s[:, 1], pred_s[:, 2], pred_r]

    for ax, name, x, y in zip(axes, names, xs, ys):
        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())

        ax.scatter(x, x, s=10, alpha=0.6, label="true", color="tab:blue")
        ax.scatter(x, y, s=10, alpha=0.6, label="pred", color="tab:orange")
        ax.plot([lo, hi], [lo, hi], "--", label="y=x", color="black")

        ax.set_title(name)
        ax.set_xlabel("true")
        ax.set_ylabel("value")
        ax.legend()

    plt.tight_layout()
    out_path = os.path.join(out_dir, "rollout_scatter.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


# =========================================================
# Residual vs True
# =========================================================
def plot_residual_vs_true(
    rollout_path: str,
    out_dir: str,
):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_s = np.asarray(d["true_state"], dtype=np.float64)
    pred_s = np.asarray(d["pred_state"], dtype=np.float64)
    true_r = np.asarray(d["true_reward"], dtype=np.float64).reshape(-1)
    pred_r = np.asarray(d["pred_reward"], dtype=np.float64).reshape(-1)

    resid_s = pred_s - true_s
    resid_r = pred_r - true_r

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    names = ["state dim0", "state dim1", "state dim2", "reward"]
    xs = [true_s[:, 0], true_s[:, 1], true_s[:, 2], true_r]
    ys = [resid_s[:, 0], resid_s[:, 1], resid_s[:, 2], resid_r]

    for ax, name, x, y in zip(axes, names, xs, ys):
        ax.scatter(x, y, s=10, alpha=0.6, color="tab:red", label="residual")
        ax.axhline(0.0, linestyle="--", color="black", label="zero error")
        ax.set_title(f"Residual vs True: {name}")
        ax.set_xlabel("true")
        ax.set_ylabel("pred - true")
        ax.legend()

    plt.tight_layout()
    out_path = os.path.join(out_dir, "residual_vs_true.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


# =========================================================
# 3D State Trajectory
# =========================================================
def plot_state_3d_trajectory(
    rollout_path: str,
    out_dir: str,
    max_points: int | None = None,
):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_s = np.asarray(d["true_state"], dtype=np.float64)
    pred_s = np.asarray(d["pred_state"], dtype=np.float64)

    if true_s.shape[1] < 3 or pred_s.shape[1] < 3:
        raise ValueError("true_state and pred_state must have at least 3 dims")

    if max_points is not None:
        true_s = true_s[:max_points]
        pred_s = pred_s[:max_points]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(true_s[:, 0], true_s[:, 1], true_s[:, 2], label="true_traj", color="tab:blue")
    ax.plot(pred_s[:, 0], pred_s[:, 1], pred_s[:, 2], label="pred_traj", color="tab:orange")

    ax.scatter(true_s[0, 0], true_s[0, 1], true_s[0, 2], s=40, marker="o", color="tab:blue", label="true_start")
    ax.scatter(pred_s[0, 0], pred_s[0, 1], pred_s[0, 2], s=40, marker="o", color="tab:orange", label="pred_start")

    ax.scatter(true_s[-1, 0], true_s[-1, 1], true_s[-1, 2], s=60, marker="^", color="tab:blue", label="true_end")
    ax.scatter(pred_s[-1, 0], pred_s[-1, 1], pred_s[-1, 2], s=60, marker="^", color="tab:orange", label="pred_end")

    ax.set_title("3D State Trajectory")
    ax.set_xlabel("state dim0")
    ax.set_ylabel("state dim1")
    ax.set_zlabel("state dim2")
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(out_dir, "state_3d_trajectory.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


# =========================================================
# Rollout error growth
# =========================================================
def plot_rollout_error_growth(
    rollout_path: str,
    out_dir: str,
    smooth: bool = True,
    method: str = "ema",
    window: int = 11,
    alpha: float = 0.2,
    include_general: bool = True,
):
    _ensure_dir(out_dir)

    d = _load_rollout(rollout_path)

    true_s = np.asarray(d["true_state"], dtype=np.float64)
    pred_s = np.asarray(d["pred_state"], dtype=np.float64)
    true_r = np.asarray(d["true_reward"], dtype=np.float64).reshape(-1)
    pred_r = np.asarray(d["pred_reward"], dtype=np.float64).reshape(-1)

    state_sq = (pred_s - true_s) ** 2
    reward_sq = (pred_r - true_r) ** 2
    state_general = state_sq.mean(axis=1)

    T = state_sq.shape[0]
    t = np.arange(T)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=False)

    if include_general:
        axes[0].plot(
            t,
            _maybe_smooth(state_general, smooth, method, window, alpha),
            label="state_general"
        )

    for i in range(state_sq.shape[1]):
        axes[0].plot(
            t,
            _maybe_smooth(state_sq[:, i], smooth, method, window, alpha),
            label=f"state_dim{i}"
        )

    axes[0].set_title("Rollout State Error Growth")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("squared error")
    axes[0].legend()

    axes[1].plot(
        t,
        _maybe_smooth(reward_sq, smooth, method, window, alpha),
        label="reward_error"
    )
    axes[1].set_title("Rollout Reward Error Growth")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("squared error")
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(out_dir, "rollout_error_growth.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved {out_path}")


# =========================================================
# Main entry
# plot_all(model_dir, rollout_dir, plot_dir)
# =========================================================
def plot_all(model_dir, rollout_dir, plot_dir):
    stats_path = os.path.join(model_dir, "train_stats.json")
    rollout_t1_path = os.path.join(rollout_dir, "rollout_t1.npz")
    rollout_tn_path = os.path.join(rollout_dir, "rollout_tn.npz")

    _ensure_dir(plot_dir)

    if os.path.exists(rollout_tn_path):
        loss_rollout_path = rollout_tn_path
    elif os.path.exists(rollout_t1_path):
        loss_rollout_path = rollout_t1_path
    else:
        raise FileNotFoundError("Neither rollout_tn.npz nor rollout_t1.npz found.")

    if os.path.exists(rollout_t1_path):
        vis_rollout_path = rollout_t1_path
    else:
        vis_rollout_path = loss_rollout_path

    plot_train_state_loss(
        stats_path=stats_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
    )

    plot_val_state_loss(
        stats_path=stats_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
    )

    plot_rollout_state_loss(
        rollout_path=loss_rollout_path,
        stats_path=stats_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
    )

    plot_train_reward_loss(
        stats_path=stats_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
    )

    plot_val_reward_loss(
        stats_path=stats_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
    )

    plot_rollout_reward_loss(
        rollout_path=loss_rollout_path,
        stats_path=stats_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
    )

    plot_rollout_state(
        rollout_path=vis_rollout_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
        show_raw=True,
    )

    plot_rollout_reward(
        rollout_path=vis_rollout_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
        show_raw=True,
    )

    plot_rollout_scatter(
        rollout_path=vis_rollout_path,
        out_dir=plot_dir,
    )

    plot_residual_vs_true(
        rollout_path=vis_rollout_path,
        out_dir=plot_dir,
    )

    plot_state_3d_trajectory(
        rollout_path=vis_rollout_path,
        out_dir=plot_dir,
        max_points=300,
    )

    plot_rollout_error_growth(
        rollout_path=vis_rollout_path,
        out_dir=plot_dir,
        smooth=True,
        method="ema",
        alpha=0.15,
        include_general=True,
    )

    print("[PLOT] Done.")