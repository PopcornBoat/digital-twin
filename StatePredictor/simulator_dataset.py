from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from Simulator.gym_env import NetworkSlicingGymContinuous


# =========================================================
# Raw transition container
# =========================================================
@dataclass
class TransitionData:
    """
    One-step transition dataset:
        (s_t, a_t, r_t, s_{t+1})

    Shapes:
        states:      (T, D_s)
        actions:     (T, D_a)
        rewards:     (T, 1)
        next_states: (T, D_s)
    """
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    meta: Dict[str, Any]


# =========================================================
# PyTorch dataset
# =========================================================
class TransitionDataset(Dataset):
    """
    Dataset returning:
        s_t, a_t, r_t, s_next
    """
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

        if self.states.ndim != 2:
            raise ValueError(f"states must be 2D, got {self.states.shape}")
        if self.actions.ndim != 2:
            raise ValueError(f"actions must be 2D, got {self.actions.shape}")
        if self.rewards.ndim == 1:
            self.rewards = self.rewards.reshape(-1, 1)
        if self.rewards.ndim != 2 or self.rewards.shape[1] != 1:
            raise ValueError(f"rewards must be (T,1) or (T,), got {self.rewards.shape}")
        if self.next_states.ndim != 2:
            raise ValueError(f"next_states must be 2D, got {self.next_states.shape}")

        T = self.states.shape[0]
        if not (
            self.actions.shape[0] == T
            and self.rewards.shape[0] == T
            and self.next_states.shape[0] == T
        ):
            raise ValueError("states/actions/rewards/next_states must have the same length")

    def __len__(self):
        return self.states.shape[0]

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.states[idx]),       # s_t
            torch.from_numpy(self.actions[idx]),      # a_t
            torch.from_numpy(self.rewards[idx]),      # r_t, shape (1,)
            torch.from_numpy(self.next_states[idx]),  # s_{t+1}
        )


# =========================================================
# Builder
# =========================================================
class SimulatorTransitionBuilder:
    """
    Build one-step transition dataset from NetworkSlicingGymContinuous.

    Supports:
      - random policy
      - agent policy (SB3 agent.predict)
    """
    def __init__(
        self,
        num_steps: int,
        seed: int = 0,
        policy: str = "random",   # "random" | "agent"
        agent=None,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.num_steps = int(num_steps)
        self.seed = int(seed)
        self.policy = policy
        self.agent = agent
        self.meta = meta or {}

        if self.num_steps <= 0:
            raise ValueError("num_steps must be > 0")
        if self.policy not in {"random", "agent"}:
            raise ValueError(f"Unsupported policy: {self.policy}")

    def _sample_random_action(self, rng: np.random.Generator, action_dim: int) -> np.ndarray:
        """
        Sample a non-negative action in [0,1].
        Let the env wrapper handle normalization if it wants to.
        """
        a = rng.random(action_dim, dtype=np.float32)
        if float(a.sum()) == 0.0:
            a = np.full((action_dim,), 1.0 / action_dim, dtype=np.float32)
        return a.astype(np.float32)

    def _get_agent_name(self) -> str:
        if self.agent is None:
            return "random policy"
        return self.agent.__class__.__name__

    def build(self) -> TransitionData:
        rng = np.random.default_rng(self.seed)
        env = NetworkSlicingGymContinuous()

        obs, _ = env.reset(seed=self.seed)

        states = []
        actions = []
        rewards = []
        next_states = []

        use_agent = (self.policy == "agent" and self.agent is not None)

        if use_agent:
            print(f"[SimulatorTransitionBuilder] Using {self._get_agent_name()} agent.")
        else:
            print("[SimulatorTransitionBuilder] No agent provided, using random policy.")

        action_dim = env.action_space.shape[0]

        for _ in range(self.num_steps):
            s_t = np.asarray(obs, dtype=np.float32).reshape(-1)

            if use_agent:
                a_t, _ = self.agent.predict(obs, deterministic=True)
                a_t = np.asarray(a_t, dtype=np.float32).reshape(-1)
            else:
                a_t = self._sample_random_action(rng, action_dim=action_dim)

            next_obs, r_t, term, trunc, info = env.step(a_t)
            s_next = np.asarray(next_obs, dtype=np.float32).reshape(-1)

            states.append(s_t)
            actions.append(a_t)
            rewards.append(np.float32(r_t))
            next_states.append(s_next)

            obs = next_obs

            if term or trunc:
                obs, _ = env.reset()

        states = np.stack(states, axis=0).astype(np.float32)
        actions = np.stack(actions, axis=0).astype(np.float32)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1, 1)
        next_states = np.stack(next_states, axis=0).astype(np.float32)

        return TransitionData(
            states=states,
            actions=actions,
            rewards=rewards,
            next_states=next_states,
            meta={
                "source": "network_slicing_simulator",
                "policy": "agent" if use_agent else "random",
                "agent_name": self._get_agent_name(),
                "num_steps": self.num_steps,
                "seed": self.seed,
                **self.meta,
            },
        )


# =========================================================
# Save / Load
# =========================================================
def save_transition_data(data: TransitionData, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    np.savez(
        os.path.join(out_dir, "transitions.npz"),
        states=data.states.astype(np.float32),
        actions=data.actions.astype(np.float32),
        rewards=data.rewards.astype(np.float32),
        next_states=data.next_states.astype(np.float32),
    )

    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(data.meta, f, indent=2, ensure_ascii=False)


def load_saved_dataset(out_dir: str) -> TransitionData:
    data_path = os.path.join(out_dir, "transitions.npz")
    meta_path = os.path.join(out_dir, "meta.json")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file not found: {data_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Dataset meta not found: {meta_path}")

    d = np.load(data_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return TransitionData(
        states=d["states"].astype(np.float32),
        actions=d["actions"].astype(np.float32),
        rewards=d["rewards"].astype(np.float32),
        next_states=d["next_states"].astype(np.float32),
        meta=meta,
    )


def build_and_save_dataset(
    out_dir: str,
    num_steps: int,
    seed: int = 0,
    policy: str = "random",
    agent=None,
    meta: Optional[Dict[str, Any]] = None,
) -> TransitionData:
    builder = SimulatorTransitionBuilder(
        num_steps=num_steps,
        seed=seed,
        policy=policy,
        agent=agent,
        meta=meta,
    )
    data = builder.build()
    save_transition_data(data, out_dir)
    return data


# =========================================================
# Split / Dataloader
# =========================================================
def split_transition_data(
    data: TransitionData,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
):
    if not np.isclose(sum(split), 1.0):
        raise ValueError("split ratios must sum to 1.0")

    T = data.states.shape[0]
    n_train = int(T * split[0])
    n_val = int(T * split[1])

    train_data = TransitionData(
        states=data.states[:n_train],
        actions=data.actions[:n_train],
        rewards=data.rewards[:n_train],
        next_states=data.next_states[:n_train],
        meta={**data.meta, "split_name": "train"},
    )

    val_data = TransitionData(
        states=data.states[n_train:n_train + n_val],
        actions=data.actions[n_train:n_train + n_val],
        rewards=data.rewards[n_train:n_train + n_val],
        next_states=data.next_states[n_train:n_train + n_val],
        meta={**data.meta, "split_name": "val"},
    )

    test_data = TransitionData(
        states=data.states[n_train + n_val:],
        actions=data.actions[n_train + n_val:],
        rewards=data.rewards[n_train + n_val:],
        next_states=data.next_states[n_train + n_val:],
        meta={**data.meta, "split_name": "test"},
    )

    return train_data, val_data, test_data


def make_dataloaders(
    data: TransitionData,
    batch_size: int,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
):
    train_data, val_data, test_data = split_transition_data(data, split)

    train_ds = TransitionDataset(
        train_data.states,
        train_data.actions,
        train_data.rewards,
        train_data.next_states,
    )
    val_ds = TransitionDataset(
        val_data.states,
        val_data.actions,
        val_data.rewards,
        val_data.next_states,
    )
    test_ds = TransitionDataset(
        test_data.states,
        test_data.actions,
        test_data.rewards,
        test_data.next_states,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader