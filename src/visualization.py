"""Visualization utilities for predictive maintenance."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix


def plot_roc_curves(results_dict, save_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    for (name, result), color in zip(results_dict.items(), colors):
        fpr, tpr, _ = roc_curve(result.actual, result.probabilities)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={result.roc_auc:.3f})")
    ax.plot([0,1],[0,1],"k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models"); ax.legend(); ax.grid(alpha=0.3)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_confusion_matrix(model_result, save_path):
    cm = confusion_matrix(model_result.actual, model_result.predictions)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["No Failure","Failure"]); ax.set_yticklabels(["No Failure","Failure"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_result.name}")
    fig.colorbar(im); fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_feature_importance(model_result, feature_columns, save_path):
    if hasattr(model_result.model, "feature_importances_"):
        importances = model_result.model.feature_importances_
    elif hasattr(model_result.model, "named_steps"):
        importances = model_result.model.named_steps.get(
            list(model_result.model.named_steps.keys())[-1], None)
        if importances is None or not hasattr(importances, "feature_importances_"):
            return
        importances = importances.feature_importances_
    else:
        return
    idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feature_columns[i] for i in idx], importances[idx], color="#2196F3")
    ax.set_title(f"Feature Importance — {model_result.name}"); ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.3); fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_cost_simulation(sim_result, save_path):
    trace = sim_result["cost_trace"]
    steps = list(range(len(trace)))
    reactive = [sim_result["reactive_cost"] / len(trace) * (i+1) for i in steps]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, trace, color="#2196F3", lw=2, label=f"ML-Guided (${sim_result['total_cost']:,.0f})")
    ax.plot(steps, reactive, color="#F44336", lw=2, linestyle="--",
            label=f"Reactive (${sim_result['reactive_cost']:,.0f})")
    ax.fill_between(steps, trace, reactive, alpha=0.1, color="#4CAF50")
    ax.set_xlabel("Time Step"); ax.set_ylabel("Cumulative Cost ($)")
    ax.set_title(f"Cumulative Cost: ML-Guided vs Reactive Maintenance\nSavings: ${sim_result['cost_savings']:,.0f}")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_failure_distribution(df, save_path):
    cols = [c for c in ["twf","hdf","pwf","osf","rnf","machine_failure"] if c in df.columns]
    counts = {c: int(df[c].sum()) for c in cols}
    labels = {"twf":"Tool Wear","hdf":"Heat Dissipation","pwf":"Power","osf":"Overstrain","rnf":"Random","machine_failure":"Any Failure"}
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#FF9800","#F44336","#9C27B0","#2196F3","#607D8B","#4CAF50"]
    ax.bar([labels.get(c,c) for c in cols], [counts[c] for c in cols], color=colors[:len(cols)])
    ax.set_title("Failure Type Distribution"); ax.set_ylabel("Count"); ax.grid(axis="y", alpha=0.3)
    for i, (c, v) in enumerate(zip(cols, [counts[c] for c in cols])):
        ax.text(i, v+5, str(v), ha="center", fontsize=10)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_threshold_sensitivity(sensitivity_df, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sensitivity_df["threshold"], sensitivity_df["expected_cost"], color="#2196F3", lw=2, marker="o", markersize=4)
    best_idx = sensitivity_df["expected_cost"].idxmin()
    best = sensitivity_df.loc[best_idx]
    ax.axvline(best["threshold"], color="#4CAF50", linestyle="--", label=f"Optimal: {best['threshold']:.2f}")
    ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Expected Cost ($)")
    ax.set_title("Maintenance Cost vs. Decision Threshold\n(Lower threshold = more proactive)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
