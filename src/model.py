"""Model training for predictive maintenance classification."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from .feature_engineering import create_features, get_feature_columns
    from .data_prep import build_dataset
except ImportError:
    from feature_engineering import create_features, get_feature_columns
    from data_prep import build_dataset

RANDOM_STATE = 42


@dataclass
class ModelResult:
    name: str
    model: Any
    roc_auc: float
    f1: float
    precision: float
    recall: float
    predictions: np.ndarray
    probabilities: np.ndarray
    actual: np.ndarray
    test_index: np.ndarray


def _metrics(actual, preds, probs):
    return dict(
        roc_auc=roc_auc_score(actual, probs),
        f1=f1_score(actual, preds, zero_division=0),
        precision=precision_score(actual, preds, zero_division=0),
        recall=recall_score(actual, preds, zero_division=0),
    )


def _fit_lgbm(X_train, y_train, X_test, y_test, test_index):
    if LGBMClassifier is None:
        return None
    model = LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > 0.5).astype(int)
    m = _metrics(y_test, preds, probs)
    return ModelResult("lightgbm", model, **m, predictions=preds, probabilities=probs, actual=y_test, test_index=test_index)


def _fit_rf(X_train, y_train, X_test, y_test, test_index):
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > 0.5).astype(int)
    m = _metrics(y_test, preds, probs)
    return ModelResult("random_forest", model, **m, predictions=preds, probabilities=probs, actual=y_test, test_index=test_index)


def _fit_mlp(X_train, y_train, X_test, y_test, test_index):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                               max_iter=200, random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > 0.5).astype(int)
    m = _metrics(y_test, preds, probs)
    return ModelResult("neural_net", model, **m, predictions=preds, probabilities=probs, actual=y_test, test_index=test_index)


def train_all_models(df, feature_columns=None, target_col="machine_failure", test_size=0.2):
    feature_columns = feature_columns or get_feature_columns(df)
    X = df[feature_columns].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)), test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    results = {}
    for fn in [_fit_lgbm, _fit_rf, _fit_mlp]:
        r = fn(X_train, y_train, X_test, y_test, idx_test)
        if r is not None:
            results[r.name] = r
    metrics = {name: r.roc_auc for name, r in results.items()}
    best_name = max(metrics, key=metrics.get)
    return {"results": results, "metrics": metrics, "best_model_name": best_name, "feature_columns": feature_columns}
