from __future__ import annotations

import os
from typing import Tuple, Dict, Any

import numpy as np
import torch

from simulator_dataset import TransitionData
from train import load_trained_model


# =========================================================
# Helpers
# =========================================================
def split_test_data(
    data: TransitionData,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
):
    if not np.isclose(sum(split), 1.0):
        raise ValueError("split ratios must sum to 1.0")

    T = data.states.shape[0]
    n_train = int(T * split[0])
    n_val = int(T * split[1])

    test_states = data.states[n_train + n_val:]
    test_actions = data.actions[n_train + n_val:]
    test_rewards = data.rewards[n_train + n_val:]
    test_next_states = data.next_states[n_train + n_val:]

    return test_states, test_actions, test_rewards, test_next_states


# =========================================================
# t+1 rollout
# =========================================================
@torch.no_grad()
def rollout_t_plus_1(
    data: TransitionData,
    model_dir: str,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    length: int = 300,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    One-step rollout on the test split:
        input:  (s_t, a_t)
        output: predicted (s_{t+1}, r_t)

    This is teacher-forced one-step prediction, not closed-loop rollout.
    """
    model, cfg, x_scaler, s_scaler, r_scaler = load_trained_model(
        model_dir=model_dir,
        device=device,
    )

    test_states, test_actions, test_rewards, test_next_states = split_test_data(
        data=data,
        split=split,
    )

    L = min(length, test_states.shape[0])

    pred_states = []
    pred_rewards = []

    device_t = torch.device(device)

    for i in range(L):
        s_t = test_states[i:i+1].astype(np.float32)   # (1, D_s)
        a_t = test_actions[i:i+1].astype(np.float32)  # (1, D_a)

        # normalize input together
        x = np.concatenate([s_t, a_t], axis=-1)       # (1, D_s + D_a)
        x_norm = x_scaler.transform(x)

        s_t_norm = x_norm[:, :cfg["state_dim"]]
        a_t_norm = x_norm[:, cfg["state_dim"]:]

        s_t_tensor = torch.tensor(s_t_norm, dtype=torch.float32, device=device_t)
        a_t_tensor = torch.tensor(a_t_norm, dtype=torch.float32, device=device_t)

        s_next_pred_norm, r_pred_norm = model(s_t_tensor, a_t_tensor, h=None)

        s_next_pred = s_scaler.inverse_transform(
            s_next_pred_norm.cpu().numpy()
        )   # (1, D_s)

        r_pred = r_scaler.inverse_transform(
            r_pred_norm.cpu().numpy()
        )   # (1, 1)

        pred_states.append(s_next_pred[0])
        pred_rewards.append(r_pred[0])

    pred_states = np.asarray(pred_states, dtype=np.float32)
    pred_rewards = np.asarray(pred_rewards, dtype=np.float32).reshape(-1, 1)

    result = {
        "mode": "t+1",
        "length": int(L),

        "input_state": test_states[:L].astype(np.float32),
        "input_action": test_actions[:L].astype(np.float32),

        "true_state": test_next_states[:L].astype(np.float32),
        "pred_state": pred_states.astype(np.float32),

        "true_reward": test_rewards[:L].astype(np.float32).reshape(-1, 1),
        "pred_reward": pred_rewards.astype(np.float32),
    }

    return result


# =========================================================
# Save
# =========================================================
def save_rollout_result(result: Dict[str, Any], out_dir: str, filename: str):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, filename)

    np.savez(
        out_path,
        input_state=result["input_state"],
        input_action=result["input_action"],
        true_state=result["true_state"],
        pred_state=result["pred_state"],
        true_reward=result["true_reward"],
        pred_reward=result["pred_reward"],
    )

    print(f"[ROLLOUT] Saved rollout result to {out_path}")


def rollout_t_plus_1_and_save(
    data: TransitionData,
    model_dir: str,
    out_dir: str,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    length: int = 300,
    device: str = "cpu",
):
    result = rollout_t_plus_1(
        data=data,
        model_dir=model_dir,
        split=split,
        length=length,
        device=device,
    )
    save_rollout_result(result, out_dir=out_dir, filename="rollout_t1.npz")
    return result

@torch.no_grad()
def rollout_t_plus_n(
    data: TransitionData,
    model_dir: str,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    length: int = 300,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Closed-loop rollout on the test split.

    Step 0 uses true s_t and true a_t.
    After that, predicted state is fed back as the next input state.
    Actions still come from the recorded test actions.

    Returns:
        input_state:  initial true starting state sequence anchor (here just first state)
        input_action: actions used during rollout
        true_state:   true s_{t+1}, s_{t+2}, ...
        pred_state:   predicted s_{t+1}, s_{t+2}, ...
        true_reward:  true r_t, r_{t+1}, ...
        pred_reward:  predicted reward sequence
    """
    model, cfg, x_scaler, s_scaler, r_scaler = load_trained_model(
        model_dir=model_dir,
        device=device,
    )

    test_states, test_actions, test_rewards, test_next_states = split_test_data(
        data=data,
        split=split,
    )

    L = min(length, test_states.shape[0])
    if L <= 0:
        raise ValueError("No test data available for rollout")

    pred_states = []
    pred_rewards = []

    device_t = torch.device(device)

    # initial input state is the first true test state
    current_state = test_states[0:1].astype(np.float32)   # (1, D_s)

    for i in range(L):
        a_t = test_actions[i:i+1].astype(np.float32)      # (1, D_a)

        x = np.concatenate([current_state, a_t], axis=-1)
        x_norm = x_scaler.transform(x)

        s_t_norm = x_norm[:, :cfg["state_dim"]]
        a_t_norm = x_norm[:, cfg["state_dim"]:]

        s_t_tensor = torch.tensor(s_t_norm, dtype=torch.float32, device=device_t)
        a_t_tensor = torch.tensor(a_t_norm, dtype=torch.float32, device=device_t)

        s_next_pred_norm, r_pred_norm = model(s_t_tensor, a_t_tensor, h=None)

        s_next_pred = s_scaler.inverse_transform(
            s_next_pred_norm.cpu().numpy()
        )   # (1, D_s)

        r_pred = r_scaler.inverse_transform(
            r_pred_norm.cpu().numpy()
        )   # (1, 1)

        pred_states.append(s_next_pred[0])
        pred_rewards.append(r_pred[0])

        # closed-loop: feed predicted state into next step
        current_state = s_next_pred.astype(np.float32)

    pred_states = np.asarray(pred_states, dtype=np.float32)
    pred_rewards = np.asarray(pred_rewards, dtype=np.float32).reshape(-1, 1)

    result = {
        "mode": "t+n",
        "length": int(L),

        "input_state": test_states[:1].astype(np.float32),     # initial anchor
        "input_action": test_actions[:L].astype(np.float32),

        "true_state": test_next_states[:L].astype(np.float32),
        "pred_state": pred_states.astype(np.float32),

        "true_reward": test_rewards[:L].astype(np.float32).reshape(-1, 1),
        "pred_reward": pred_rewards.astype(np.float32),
    }

    return result


def rollout_t_plus_n_and_save(
    data: TransitionData,
    model_dir: str,
    out_dir: str,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    length: int = 300,
    device: str = "cpu",
):
    result = rollout_t_plus_n(
        data=data,
        model_dir=model_dir,
        split=split,
        length=length,
        device=device,
    )
    save_rollout_result(result, out_dir=out_dir, filename="rollout_tn.npz")
    return result
