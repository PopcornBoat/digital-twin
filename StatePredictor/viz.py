import os
import matplotlib
matplotlib.use("TkAgg")  # 或者 "Qt5Agg"
from matplotlib import pyplot as plt


class TrainHistory:
    def __init__(self):
        self.train_mse = []
        self.val_mse = []
        self.best_mse = []   # best-so-far

    def add(self, train_mse: float, val_mse: float):
        self.train_mse.append(float(train_mse))
        self.val_mse.append(float(val_mse))
        best_so_far = min(self.val_mse)
        self.best_mse.append(float(best_so_far))

    def plot_mse(self, out_path="plots/mse_curves.png", show=True, title="MSE Curves"):
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

        plt.figure(figsize=(10,4))
        plt.plot(self.train_mse, label="train")
        plt.plot(self.val_mse, label="val")
        plt.plot(self.best_mse, label="best (val)")
        plt.xlabel("epoch")
        plt.ylabel("MSE")
        plt.title(title)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        if show:
            plt.show()
        plt.close()
