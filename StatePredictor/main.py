from __future__ import annotations

import os

import torch

from StatePredictor.metrics import metric_report
from simulator_dataset import build_and_save_dataset, load_saved_dataset
from train import train_and_save
from rollout import rollout_t_plus_1_and_save, rollout_t_plus_n_and_save
from plot import plot_all

MODE = "metrics"   # "build" | "train" | "rollout" | "plot" | "metrics" | "all"

DATA_DIR = "./artifacts/dataset"
MODEL_DIR = "./artifacts/model"
ROLLOUT_DIR = "./artifacts/rollout"
PLOT_DIR = "./artifacts/plots"

NUM_STEPS = 20000
SEED = 0

# train config
BATCH_SIZE = 128
EPOCHS = 5000
LR = 1e-3
HIDDEN_DIM = 16
NUM_LAYERS = 4

# rollout config
ROLLOUT_LENGTH = 3000

if torch.cuda.is_available():
    DEVICE = "cuda"
    print(f"[INFO] Using device: {DEVICE}")
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = "cpu"
    print(f"[INFO] Using device: {DEVICE}")

def build_main():
    build_and_save_dataset(
        out_dir=DATA_DIR,
        num_steps=NUM_STEPS,
        seed=SEED,
        policy="random",
        agent=None,
    )


def train_main():
    data = load_saved_dataset(DATA_DIR)
    train_and_save(
        data=data,
        out_dir=MODEL_DIR,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        lr=LR,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        seed=SEED,
        device=DEVICE,
    )


def rollout_main():
    data = load_saved_dataset(DATA_DIR)
    rollout_t_plus_1_and_save(
        data=data,
        model_dir=MODEL_DIR,
        out_dir=ROLLOUT_DIR,
        length=ROLLOUT_LENGTH,
        device=DEVICE,
    )

    rollout_t_plus_n_and_save(data=data, model_dir=MODEL_DIR, out_dir=ROLLOUT_DIR, device=DEVICE,)


if __name__ == "__main__":
    if MODE == "build":
        build_main()
    elif MODE == "train":
        train_main()
    elif MODE == "rollout":
        rollout_main()
    elif MODE == "plot":
        plot_all(MODEL_DIR, ROLLOUT_DIR, PLOT_DIR)
    elif MODE == "metrics":
        report = metric_report(ROLLOUT_DIR)
    elif MODE == "all":
        build_main()
        train_main()
        rollout_main()
        plot_all(MODEL_DIR, ROLLOUT_DIR, PLOT_DIR)
        report = metric_report(ROLLOUT_DIR)
    else:
        raise ValueError(f"Unknown MODE: {MODE}")