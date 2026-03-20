from __future__ import annotations

from simulator_dataset import build_and_save_dataset, load_saved_dataset
from train import train_and_save
from rollout import rollout_t_plus_1_and_save
from plot import plot_train_stats, plot_rollout_state, plot_rollout_reward

MODE = "plot"   # "build" | "train" | "rollout" | "plot" | "all"

DATA_DIR = "./artifacts/dataset"
MODEL_DIR = "./artifacts/model"
ROLLOUT_DIR = "./artifacts/rollout"
PLOT_DIR = "./artifacts/plots"

NUM_STEPS = 10000
SEED = 0

# train config
BATCH_SIZE = 128
EPOCHS = 5000
LR = 1e-3
HIDDEN_DIM = 64
NUM_LAYERS = 1

# rollout config
ROLLOUT_LENGTH = 3000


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
    )


def rollout_main():
    data = load_saved_dataset(DATA_DIR)
    rollout_t_plus_1_and_save(
        data=data,
        model_dir=MODEL_DIR,
        out_dir=ROLLOUT_DIR,
        length=ROLLOUT_LENGTH,
    )


def plot_main():
    plot_train_stats(
        stats_path=f"{MODEL_DIR}/train_stats.json",
        out_dir=PLOT_DIR,
    )
    plot_rollout_state(
        rollout_path=f"{ROLLOUT_DIR}/rollout_t1.npz",
        out_dir=PLOT_DIR,
    )
    plot_rollout_reward(
        rollout_path=f"{ROLLOUT_DIR}/rollout_t1.npz",
        out_dir=PLOT_DIR,
    )


if __name__ == "__main__":
    if MODE == "build":
        build_main()
    elif MODE == "train":
        train_main()
    elif MODE == "rollout":
        rollout_main()
    elif MODE == "plot":
        plot_main()
    elif MODE == "all":
        build_main()
        train_main()
        rollout_main()
        plot_main()
    else:
        raise ValueError(f"Unknown MODE: {MODE}")