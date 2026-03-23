from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np


PathLike = Union[str, Path]


# =========================================================
# Internal helpers
# =========================================================
def _to_1d(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _to_2d(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape={arr.shape}")
    return arr


def _safe_std(x: np.ndarray, eps: float = 1e-12) -> float:
    s = float(np.std(x))
    return s if s > eps else eps


def _safe_corrcoef(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    if np.std(x) < eps or np.std(y) < eps:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _best_lag_correlation(
    true: np.ndarray,
    pred: np.ndarray,
    max_lag: int = 20,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    best_corr = -np.inf
    best_lag = 0

    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            t = true[-lag:]
            p = pred[: len(pred) + lag]
        elif lag > 0:
            t = true[:-lag]
            p = pred[lag:]
        else:
            t = true
            p = pred

        if len(t) < 2 or len(p) < 2:
            continue

        corr = _safe_corrcoef(t, p, eps=eps)
        if np.isnan(corr):
            continue

        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    if best_corr == -np.inf:
        return {"best_lag_corr": float("nan"), "best_lag": 0}

    return {
        "best_lag_corr": float(best_corr),
        "best_lag": int(best_lag),
    }


def _series_metrics(
    true: np.ndarray,
    pred: np.ndarray,
    max_lag: int = 20,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    true = _to_1d(true)
    pred = _to_1d(pred)

    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: true={true.shape}, pred={pred.shape}")

    err = pred - true

    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))

    true_mean = float(np.mean(true))
    pred_mean = float(np.mean(pred))
    true_std = float(np.std(true))
    pred_std = float(np.std(pred))

    denom_std = _safe_std(true, eps=eps)
    denom_range = max(float(np.max(true) - np.min(true)), eps)
    denom_mean_abs = max(float(np.mean(np.abs(true))), eps)

    pearson_corr = _safe_corrcoef(true, pred, eps=eps)
    lag_info = _best_lag_correlation(true, pred, max_lag=max_lag, eps=eps)

    return {
        "count": int(len(true)),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "true_mean": true_mean,
        "pred_mean": pred_mean,
        "true_std": true_std,
        "pred_std": pred_std,
        "nrmse_std": rmse / denom_std,
        "nrmse_range": rmse / denom_range,
        "mape_like_meanabs": mae / denom_mean_abs,
        "amp_ratio": pred_std / denom_std,
        "pearson_corr": pearson_corr,
        **lag_info,
    }


def _matrix_metrics(
    true: np.ndarray,
    pred: np.ndarray,
    max_lag: int = 20,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    true = _to_2d(true)
    pred = _to_2d(pred)

    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: true={true.shape}, pred={pred.shape}")

    result = {
        "overall": _series_metrics(
            true.reshape(-1),
            pred.reshape(-1),
            max_lag=max_lag,
            eps=eps,
        ),
        "per_dim": {},
    }

    for i in range(true.shape[1]):
        result["per_dim"][f"dim{i}"] = _series_metrics(
            true[:, i],
            pred[:, i],
            max_lag=max_lag,
            eps=eps,
        )

    return result


def _normalize_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _normalize_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_normalize_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    return obj


def _load_rollout_npz(path: PathLike) -> Dict[str, np.ndarray]:
    path = Path(path)
    if path.is_dir():
        raise ValueError(f"Expected rollout file, got directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Rollout file not found: {path}")

    d = np.load(str(path))
    return {
        "true_state": np.asarray(d["true_state"], dtype=np.float64),
        "pred_state": np.asarray(d["pred_state"], dtype=np.float64),
        "true_reward": np.asarray(d["true_reward"], dtype=np.float64),
        "pred_reward": np.asarray(d["pred_reward"], dtype=np.float64),
    }


def _rollout_report(path: PathLike, name: str, max_lag: int, eps: float) -> Dict[str, Any]:
    d = _load_rollout_npz(path)
    report = {
        "name": name,
        "path": str(path),
        "state": _matrix_metrics(d["true_state"], d["pred_state"], max_lag=max_lag, eps=eps),
        "reward": _matrix_metrics(d["true_reward"], d["pred_reward"], max_lag=max_lag, eps=eps),
    }
    return report


def _short_summary(section: Dict[str, Any]) -> Dict[str, Any]:
    out = {"overall": {}}
    keep = ["pearson_corr", "best_lag_corr", "best_lag", "amp_ratio", "bias", "nrmse_std", "rmse", "mae"]
    for k in keep:
        out["overall"][k] = section["overall"].get(k)

    out["per_dim"] = {}
    for dim_name, dim_metrics in section["per_dim"].items():
        out["per_dim"][dim_name] = {k: dim_metrics.get(k) for k in keep}
    return out

def _print_summary(report: dict):
    print("\n" + "=" * 60)
    print("[METRIC REPORT]")
    print("=" * 60)

    for name, block in report["summary"].items():
        print(f"\n--- {name.upper()} ---")

        print("\n[STATE]")
        for dim, m in block["state"]["per_dim"].items():
            print(
                f"{dim:>5} | "
                f"corr={m['pearson_corr']:.4f} | "
                f"best_corr={m['best_lag_corr']:.4f} | "
                f"lag={m['best_lag']:>3} | "
                f"amp={m['amp_ratio']:.3f} | "
                f"bias={m['bias']:.3f} | "
                f"nrmse={m['nrmse_std']:.3f}"
            )

        r = block["reward"]["overall"]
        print("\n[REWARD]")
        print(
            f"      | "
            f"corr={r['pearson_corr']:.4f} | "
            f"best_corr={r['best_lag_corr']:.4f} | "
            f"lag={r['best_lag']:>3} | "
            f"amp={r['amp_ratio']:.3f} | "
            f"bias={r['bias']:.3f} | "
            f"nrmse={r['nrmse_std']:.3f}"
        )

    print("\n" + "=" * 60 + "\n")
# =========================================================
# Public API
# Only one external interface
# =========================================================
def metric_report(
    rollout_dir: PathLike,
    save_path: Optional[PathLike] = None,
    max_lag: int = 20,
    eps: float = 1e-12,
    print_summary: bool = True,
) -> Dict[str, Any]:
    """
    Single public interface.

    Input:
        rollout_dir: directory containing rollout_t1.npz and/or rollout_tn.npz

    Output:
        one complete report dict containing every available rollout report,
        plus a compact summary.

    Example:
        report = metric_report("./artifacts/rollout")
    """
    rollout_dir = Path(rollout_dir)
    if not rollout_dir.exists():
        raise FileNotFoundError(f"Rollout directory not found: {rollout_dir}")
    if not rollout_dir.is_dir():
        raise ValueError(f"Expected rollout directory, got file: {rollout_dir}")

    t1_path = rollout_dir / "rollout_t1.npz"
    tn_path = rollout_dir / "rollout_tn.npz"

    available = {}
    if t1_path.exists():
        available["rollout_t1"] = _rollout_report(t1_path, "rollout_t1", max_lag=max_lag, eps=eps)
    if tn_path.exists():
        available["rollout_tn"] = _rollout_report(tn_path, "rollout_tn", max_lag=max_lag, eps=eps)

    if not available:
        raise FileNotFoundError(
            f"No rollout files found in {rollout_dir}. "
            f"Expected rollout_t1.npz and/or rollout_tn.npz."
        )

    report = {
        "config": {
            "rollout_dir": str(rollout_dir),
            "max_lag": int(max_lag),
            "eps": float(eps),
        },
        "reports": available,
        "summary": {},
    }

    for name, rep in available.items():
        report["summary"][name] = {
            "state": _short_summary(rep["state"]),
            "reward": _short_summary(rep["reward"]),
        }

    report = _normalize_json_safe(report)

    if print_summary:
        _print_summary(report)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return report