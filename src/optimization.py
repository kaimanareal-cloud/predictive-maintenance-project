"""Maintenance optimization from failure probability predictions."""
import numpy as np
import pandas as pd


def optimize_maintenance(failure_probabilities, inspection_cost=50, repair_cost=500,
                          downtime_cost=2000, threshold=0.3):
    probs = np.asarray(failure_probabilities, dtype=float)
    actions = ["maintain" if p > threshold else "monitor" for p in probs]
    expected_cost = sum(
        inspection_cost + repair_cost * p if a == "maintain" else downtime_cost * p
        for p, a in zip(probs, actions)
    )
    reactive_cost = float(np.sum(probs * downtime_cost))
    cost_savings = reactive_cost - expected_cost
    maintenance_count = actions.count("maintain")
    return {
        "recommended_actions": actions,
        "expected_cost": float(expected_cost),
        "reactive_cost": float(reactive_cost),
        "cost_savings": float(cost_savings),
        "maintenance_count": maintenance_count,
        "threshold_used": threshold,
    }


def sensitivity_analysis(failure_probabilities, thresholds=None):
    probs = np.asarray(failure_probabilities, dtype=float)
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)
    rows = []
    for t in thresholds:
        result = optimize_maintenance(probs, threshold=float(t))
        rows.append({"threshold": round(float(t), 2), "expected_cost": result["expected_cost"],
                     "maintenance_count": result["maintenance_count"]})
    return pd.DataFrame(rows)
