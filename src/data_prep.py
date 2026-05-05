"""Data loading and preparation for predictive maintenance."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_STATE = 42


def generate_sensor_data(n: int = 10000, save_path=None) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    types = rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1])
    air_temp = rng.normal(300, 2, n)
    process_temp = air_temp + 10 + rng.normal(0, 1, n)
    rot_speed = rng.normal(1500, 200, n).clip(1000, 2500)
    torque = (40 - 0.01 * (rot_speed - 1500) + rng.normal(0, 5, n)).clip(3, 80)
    tool_wear = rng.uniform(0, 253, n)
    power_w = torque * rot_speed * (2 * np.pi / 60)

    type_thresh = np.where(types == "L", 11000, np.where(types == "M", 12000, 13000))
    twf = ((tool_wear > 200) & (torque > 40)).astype(int)
    hdf = ((process_temp - air_temp < 8.6) & (rot_speed < 1380)).astype(int)
    pwf = ((power_w < 3500) | (power_w > 9000)).astype(int)
    osf = ((tool_wear * torque) > type_thresh).astype(int)
    rnf = (rng.uniform(0, 1, n) < 0.001).astype(int)
    failure = np.clip(twf + hdf + pwf + osf + rnf, 0, 1)

    df = pd.DataFrame({
        "udi": range(1, n + 1),
        "product_id": [f"{t}{i:04d}" for t, i in zip(types, range(1, n + 1))],
        "type": types,
        "air_temperature_k": air_temp,
        "process_temperature_k": process_temp,
        "rotational_speed_rpm": rot_speed,
        "torque_nm": torque,
        "tool_wear_min": tool_wear,
        "power_w": power_w,
        "twf": twf, "hdf": hdf, "pwf": pwf, "osf": osf, "rnf": rnf,
        "machine_failure": failure,
    })
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


def build_dataset(raw_path=None, save_path=None, n=10000) -> pd.DataFrame:
    if raw_path and Path(raw_path).exists():
        df = pd.read_csv(raw_path)
    else:
        rp = raw_path or (RAW_DIR / "ai4i2020.csv")
        df = generate_sensor_data(n=n, save_path=rp)

    type_map = {"L": 0, "M": 1, "H": 2}
    df["type_encoded"] = df["type"].map(type_map).fillna(0).astype(int)

    if "power_w" not in df.columns:
        df["power_w"] = df["torque_nm"] * df["rotational_speed_rpm"] * (2 * np.pi / 60)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    df = build_dataset(
        raw_path=RAW_DIR / "ai4i2020.csv",
        save_path=PROCESSED_DIR / "ai4i_processed.csv",
    )
    print(f"Dataset built: {len(df)} rows, failure rate: {df['machine_failure'].mean():.2%}")
