import numpy as np
import json
import pandas as pd
from pathlib import Path


def npz_to_readable(npz_path, output_dir="output", max_rows=10):
    """
    将 npz 转换为人可读格式（打印 + JSON + CSV）

    Args:
        npz_path: npz 文件路径
        output_dir: 输出目录
        max_rows: 打印前几行
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(npz_path, allow_pickle=True)

    print(f"\n📦 Loaded NPZ: {npz_path}")
    print(f"Keys: {list(data.keys())}\n")

    for key in data.files:
        arr = data[key]

        print(f"🔹 Key: {key}")
        print(f"   Shape: {arr.shape}")
        print(f"   Dtype: {arr.dtype}")

        # ===== 打印前几行 =====
        try:
            print("   Sample:")
            print(arr[:max_rows])
        except:
            print("   (Cannot slice)")

        # ===== 保存 JSON（适合小数据）=====
        try:
            json_path = output_dir / f"{key}.json"
            with open(json_path, "w") as f:
                json.dump(arr.tolist(), f, indent=2)
        except Exception as e:
            print(f"   ⚠️ JSON failed: {e}")

        # ===== 保存 CSV（适合2D数据）=====
        if arr.ndim == 2:
            try:
                df = pd.DataFrame(arr)
                csv_path = output_dir / f"{key}.csv"
                df.to_csv(csv_path, index=False)
            except Exception as e:
                print(f"   ⚠️ CSV failed: {e}")

        print()

    print(f"✅ Saved to: {output_dir}")


def npz_to_transition_table(npz_path, save_csv=True):
    data = np.load(npz_path, allow_pickle=True)

    states = data["states"]
    actions = data["actions"]
    rewards = data["rewards"]
    next_states = data["next_states"]

    N = len(states)

    rows = []
    for i in range(N):
        rows.append({
            "t": i,
            "state": states[i].tolist(),
            "action": actions[i].tolist(),
            "reward": float(rewards[i]),
            "next_state": next_states[i].tolist(),
        })

    df = pd.DataFrame(rows)

    print(df.head())

    if save_csv:
        df.to_csv("transitions.csv", index=False)
        print("✅ Saved transitions.csv")

    return df


def npz_to_flat_dataframe(npz_path):
    data = np.load(npz_path, allow_pickle=True)

    result = {}

    for key in data.files:
        arr = data[key]

        if arr.ndim == 1:
            result[key] = arr

        elif arr.ndim == 2:
            for i in range(arr.shape[1]):
                result[f"{key}_{i}"] = arr[:, i]

        else:
            print(f"⚠️ Skip {key}, ndim={arr.ndim}")

    df = pd.DataFrame(result)

    print(df.head())
    return df


npz_path = "artifacts/dataset/transitions.npz"

# 1️⃣ 通用查看
npz_to_readable(npz_path)

# 2️⃣ transition结构
npz_to_transition_table(npz_path)

# 3️⃣ ML友好格式
df = npz_to_flat_dataframe(npz_path)
df.to_csv("flat.csv", index=False)