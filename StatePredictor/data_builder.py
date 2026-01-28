import os
import json
import math
from dataclasses import dataclass, asdict
from typing import Optional, Sequence, Literal, Dict, Tuple

import numpy as np
import pandas as pd


TrigMode = Literal["sin", "cos", "both"]


@dataclass
class TrigDatasetMeta:
    T: int
    dt: float
    n_inputs: int
    mode: TrigMode
    omegas_rad_per_step: list
    phis_rad: list
    amps: list
    noise_std: float
    seed: int
    split_train: float
    split_val: float
    split_test: float
    columns: list


class TrigonometricThreeInputDatasetBuilder:
    """
    Build a synthetic 3-input time-series dataset using trig operators.

    Each input i is parameterized by amplitude A_i, angular frequency omega_i,
    and phase shift phi_i. Depending on `mode`, columns are:

      mode="sin":  x1, x2, x3 where x_i = A_i * sin(omega_i * t * dt + phi_i) + noise
      mode="cos":  x1, x2, x3 where x_i = A_i * cos(omega_i * t * dt + phi_i) + noise
      mode="both": x1_sin, x1_cos, x2_sin, x2_cos, x3_sin, x3_cos
                  where sin/cos share the same (A_i, omega_i, phi_i)

    After generation, the dataset is split in time order into train/val/test.

    If autosave=True, saves:
      - full dataset CSV
      - train/val/test CSVs
      - meta JSON (includes all parameters & column names)

    Defaults are chosen to be sensible and aligned with the professor's example:
      - 3 inputs
      - different frequencies and phase shifts
      - sine/cosine generation (mode selectable)
    """

    def __init__(
        self,
        T: int = 5000,
        dt: float = 1.0,
        mode: TrigMode = "both",
        omegas: Optional[Sequence[float]] = None,  # rad/step, len=3
        phis: Optional[Sequence[float]] = None,    # rad, len=3
        amps: Optional[Sequence[float]] = None,    # len=3
        noise_std: float = 0.02,
        seed: int = 42,
        # split ratios (time-ordered)
        split_train: float = 0.7,
        split_val: float = 0.15,
        # split_test is implied = 1 - train - val
        autosave: bool = False,
        save_dir: Optional[str] = None,
        basename: str = "trig_3input",
    ):
        # ---- validate ----
        if T < 10:
            raise ValueError("T must be >= 10")
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if split_train <= 0 or split_train >= 1:
            raise ValueError("split_train must be in (0,1)")
        if split_val < 0 or split_val >= 1:
            raise ValueError("split_val must be in [0,1)")
        if split_train + split_val >= 1:
            raise ValueError("split_train + split_val must be < 1")

        self.T = int(T)
        self.dt = float(dt)
        self.mode = mode
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self.split_train = float(split_train)
        self.split_val = float(split_val)
        self.split_test = float(1.0 - split_train - split_val)

        self.autosave = bool(autosave)
        self.save_dir = save_dir if save_dir is not None else os.getcwd()
        self.basename = basename

        self.rng = np.random.RandomState(self.seed)

        # Default omegas: choose different periods in steps to ensure distinct frequencies.
        if omegas is None:
            periods = np.array([50.0, 120.0, 300.0], dtype=np.float64)
            omegas = 2.0 * math.pi / periods
        if phis is None:
            phis = self.rng.uniform(0, 2 * math.pi, size=3)
        if amps is None:
            amps = np.ones(3, dtype=np.float64)

        self.omegas = np.asarray(omegas, dtype=np.float64)
        self.phis = np.asarray(phis, dtype=np.float64)
        self.amps = np.asarray(amps, dtype=np.float64)

        if self.omegas.shape != (3,) or self.phis.shape != (3,) or self.amps.shape != (3,):
            raise ValueError("omegas/phis/amps must all be length-3 sequences")

    def _signal(self, omega: float, phi: float, amp: float, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (sin_wave, cos_wave) WITHOUT noise for a single input dimension.
        """
        phase = omega * t * self.dt + phi
        sin_wave = amp * np.sin(phase)
        cos_wave = amp * np.cos(phase)
        return sin_wave, cos_wave

    def build(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """
        Generate full dataset + split into (train, val, test) DataFrames.
        Returns: (train_df, val_df, test_df, meta_dict)
        """
        t = np.arange(self.T, dtype=np.float64)  # integer time steps

        cols = {}
        for i in range(3):
            sin_wave, cos_wave = self._signal(self.omegas[i], self.phis[i], self.amps[i], t)

            if self.mode == "sin":
                x = sin_wave
                if self.noise_std > 0:
                    x = x + self.rng.normal(0.0, self.noise_std, size=self.T)
                cols[f"x{i+1}"] = x.astype(np.float32)

            elif self.mode == "cos":
                x = cos_wave
                if self.noise_std > 0:
                    x = x + self.rng.normal(0.0, self.noise_std, size=self.T)
                cols[f"x{i+1}"] = x.astype(np.float32)

            elif self.mode == "both":
                xs = sin_wave
                xc = cos_wave
                if self.noise_std > 0:
                    xs = xs + self.rng.normal(0.0, self.noise_std, size=self.T)
                    xc = xc + self.rng.normal(0.0, self.noise_std, size=self.T)
                cols[f"x{i+1}_sin"] = xs.astype(np.float32)
                cols[f"x{i+1}_cos"] = xc.astype(np.float32)
            else:
                raise ValueError("mode must be one of: 'sin', 'cos', 'both'")

        df = pd.DataFrame(cols)
        df.insert(0, "t", np.arange(self.T, dtype=int))

        # time-ordered split
        n = len(df)
        n_train = int(n * self.split_train)
        n_val = int(n * self.split_val)

        train_df = df.iloc[:n_train].reset_index(drop=True)
        val_df = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
        test_df = df.iloc[n_train + n_val:].reset_index(drop=True)

        meta = TrigDatasetMeta(
            T=self.T,
            dt=self.dt,
            n_inputs=3,
            mode=self.mode,
            omegas_rad_per_step=[float(x) for x in self.omegas],
            phis_rad=[float(x) for x in self.phis],
            amps=[float(x) for x in self.amps],
            noise_std=self.noise_std,
            seed=self.seed,
            split_train=self.split_train,
            split_val=self.split_val,
            split_test=self.split_test,
            columns=list(df.columns),
        )
        meta_dict = asdict(meta)

        if self.autosave:
            self._save_all(df, train_df, val_df, test_df, meta_dict)

        return train_df, val_df, test_df, meta_dict

    def _save_all(
        self,
        full_df: pd.DataFrame,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        meta: Dict,
    ) -> None:
        os.makedirs(self.save_dir, exist_ok=True)

        full_path = os.path.join(self.save_dir, f"{self.basename}.csv")
        train_path = os.path.join(self.save_dir, f"{self.basename}.train.csv")
        val_path = os.path.join(self.save_dir, f"{self.basename}.val.csv")
        test_path = os.path.join(self.save_dir, f"{self.basename}.test.csv")
        meta_path = os.path.join(self.save_dir, f"{self.basename}.meta.json")

        full_df.to_csv(full_path, index=False)
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        # also store the paths in meta for convenience (not required, but handy)
        meta["saved_files"] = {
            "full": full_path,
            "train": train_path,
            "val": val_path,
            "test": test_path,
            "meta": meta_path,
        }

    # Optional convenience method if you want just the full DF without splitting
    def build_full(self) -> Tuple[pd.DataFrame, Dict]:
        train_df, val_df, test_df, meta = self.build()
        # Reconstruct full by concatenation of splits (time-ordered)
        full_df = pd.concat([train_df, val_df, test_df], axis=0, ignore_index=True)
        return full_df, meta
