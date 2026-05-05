"""Feature engineering for predictive maintenance."""
import pandas as pd
import numpy as np


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_diff"] = df["process_temperature_k"] - df["air_temperature_k"]
    df["tool_wear_pct"] = df["tool_wear_min"] / 253.0
    df["torque_speed_ratio"] = df["torque_nm"] / df["rotational_speed_rpm"]
    df["high_wear"] = (df["tool_wear_min"] > 180).astype(int)
    df["temp_anomaly"] = (df["temp_diff"] < 8.6).astype(int)
    if "power_w" not in df.columns:
        df["power_w"] = df["torque_nm"] * df["rotational_speed_rpm"] * (2 * 3.14159 / 60)
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=get_feature_columns(df)).reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
        "air_temperature_k", "process_temperature_k", "rotational_speed_rpm",
        "torque_nm", "tool_wear_min", "type_encoded", "power_w",
        "temp_diff", "tool_wear_pct", "torque_speed_ratio", "high_wear", "temp_anomaly",
    ]
    return [c for c in preferred if c in df.columns]
