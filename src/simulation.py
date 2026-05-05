"""Maintenance decision simulation."""
import numpy as np


def simulate_maintenance(actual_failures, failure_probs, threshold=0.3,
                          inspection_cost=50, repair_cost=500, downtime_cost=2000):
    actual = np.asarray(actual_failures, dtype=int)
    probs = np.asarray(failure_probs, dtype=float)
    total_cost = 0.0
    caught = missed = false_alarms = 0
    cost_trace = []

    for a, p in zip(actual, probs):
        if p > threshold:
            total_cost += inspection_cost
            if a == 1:
                total_cost += repair_cost
                caught += 1
            else:
                false_alarms += 1
        else:
            if a == 1:
                total_cost += downtime_cost
                missed += 1
        cost_trace.append(total_cost)

    reactive_cost = float(np.sum(actual) * downtime_cost)
    return {
        "total_cost": total_cost,
        "caught_failures": caught,
        "missed_failures": missed,
        "false_alarms": false_alarms,
        "cost_trace": cost_trace,
        "reactive_cost": reactive_cost,
        "cost_savings": reactive_cost - total_cost,
    }
