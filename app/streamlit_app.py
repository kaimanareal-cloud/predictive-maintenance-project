"""Streamlit app for predictive maintenance."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_prep import build_dataset
from src.feature_engineering import create_features, get_feature_columns
from src.model import train_all_models
from src.optimization import optimize_maintenance, sensitivity_analysis
from src.simulation import simulate_maintenance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "ai4i_processed.csv"

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")
st.title("⚙️ Predictive Maintenance — Failure Forecasting & Cost Optimization")

# Sidebar
with st.sidebar:
    st.header("⚙️ Parameters")
    n_samples = st.slider("Number of samples", 1000, 10000, 5000, step=500)
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.30, step=0.05,
        help="If failure probability > threshold → recommend maintenance")
    inspection_cost = st.number_input("Inspection cost ($)", value=50, min_value=1)
    repair_cost = st.number_input("Repair cost ($)", value=500, min_value=1)
    downtime_cost = st.number_input("Downtime cost ($)", value=2000, min_value=1)
    run = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

@st.cache_resource
def run_pipeline(n):
    df = build_dataset(raw_path=RAW_PATH, save_path=PROCESSED_PATH, n=n)
    features = create_features(df)
    feat_cols = get_feature_columns(features)
    training = train_all_models(features, feat_cols)
    return df, features, feat_cols, training

if run:
    with st.spinner("Training models on sensor data…"):
        df, features, feat_cols, training = run_pipeline(n_samples)

    best_name = training["best_model_name"]
    best = training["results"][best_name]

    opt = optimize_maintenance(best.probabilities, inspection_cost=inspection_cost,
                                repair_cost=repair_cost, downtime_cost=downtime_cost,
                                threshold=threshold)
    sim = simulate_maintenance(best.actual, best.probabilities, threshold=threshold,
                                inspection_cost=inspection_cost, repair_cost=repair_cost,
                                downtime_cost=downtime_cost)
    sens = sensitivity_analysis(best.probabilities)

    # Explanation block
    st.info(
        "**What this system does:** Uses LightGBM (a gradient-boosted decision tree model) trained on "
        "machine sensor readings — temperature, torque, rotational speed, and tool wear — to predict "
        "the **probability that a machine will fail**. Those probabilities drive maintenance decisions "
        "that can cut costs by 50–70% compared to waiting for breakdowns.\n\n"
        f"**Decision threshold ({threshold:.2f}):** When failure probability exceeds this value, the system "
        "recommends proactive maintenance. Lower = more cautious (more inspections, fewer missed failures). "
        "Higher = more selective (fewer inspections, risk of missing failures).\n\n"
        "**Costs explained:** Inspection ($" + str(inspection_cost) + ") is cheap and catches failures early. "
        "Repair ($" + str(repair_cost) + ") fixes a caught failure. Downtime ($" + str(downtime_cost) + ") is "
        "what you pay when a failure is missed and the machine breaks unexpectedly."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Model Performance", "🔥 Failure Analysis",
        "🎯 Feature Importance", "🔧 Maintenance Decisions", "💰 Cost Analysis"
    ])

    with tab1:
        st.subheader("Model Comparison")
        rows = []
        for name, r in training["results"].items():
            rows.append({"Model": name, "ROC-AUC": round(r.roc_auc, 4),
                         "F1": round(r.f1, 4), "Precision": round(r.precision, 4),
                         "Recall": round(r.recall, 4)})
        metrics_df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
        st.dataframe(metrics_df.style.highlight_max(subset=["ROC-AUC","F1"], color="#d4edda"), use_container_width=True)

        fig = px.bar(metrics_df, x="Model", y="ROC-AUC", color="Model",
                     title="ROC-AUC by Model (higher = better)", text="ROC-AUC")
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Failure Type Breakdown")
        fail_cols = [c for c in ["twf","hdf","pwf","osf","rnf","machine_failure"] if c in df.columns]
        labels = {"twf":"Tool Wear","hdf":"Heat Dissipation","pwf":"Power Failure",
                  "osf":"Overstrain","rnf":"Random","machine_failure":"Any Failure"}
        counts = {labels.get(c,c): int(df[c].sum()) for c in fail_cols}
        fig = px.bar(x=list(counts.keys()), y=list(counts.values()),
                     labels={"x":"Failure Type","y":"Count"},
                     title=f"Failure Counts (n={len(df):,} machines, {df['machine_failure'].mean():.1%} failure rate)",
                     color=list(counts.keys()))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Machine failure = any of the five failure modes triggered. Most failures are multi-cause.")

    with tab3:
        st.subheader(f"Feature Importance — {best_name}")
        if hasattr(best.model, "feature_importances_"):
            imp = best.model.feature_importances_
            feat_imp_df = pd.DataFrame({"Feature": feat_cols, "Importance": imp}).sort_values("Importance", ascending=True).tail(12)
            fig = px.bar(feat_imp_df, x="Importance", y="Feature", orientation="h",
                         title="Top Features Driving Failure Predictions")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")

    with tab4:
        st.subheader("Maintenance Recommendations")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("✅ Caught Failures", sim["caught_failures"])
        c2.metric("❌ Missed Failures", sim["missed_failures"])
        c3.metric("⚠️ False Alarms", sim["false_alarms"])
        c4.metric("💰 Cost Savings", f"${sim['cost_savings']:,.0f}")

        # Annotated cost chart
        trace = sim["cost_trace"]
        steps = list(range(len(trace)))
        reactive_trace = [sim["reactive_cost"] / len(trace) * (i+1) for i in steps]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=steps, y=reactive_trace, name=f"Reactive (${sim['reactive_cost']:,.0f})",
                                  line=dict(color="#F44336", dash="dash")))
        fig.add_trace(go.Scatter(x=steps, y=trace, name=f"ML-Guided (${sim['total_cost']:,.0f})",
                                  line=dict(color="#2196F3"), fill="tonexty",
                                  fillcolor="rgba(76,175,80,0.15)"))
        fig.update_layout(title="Cumulative Cost: ML-Guided vs Reactive Maintenance",
                          xaxis_title="Machine Readings (time)", yaxis_title="Cumulative Cost ($)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "**How to read this chart:** The red dashed line shows what maintenance costs if you wait for machines "
            "to break (reactive). The blue line shows costs using ML predictions to act early. The green shaded "
            "area is your savings. Steeper spikes in the blue line = expensive missed failures."
        )

    with tab5:
        st.subheader("Threshold Sensitivity Analysis")
        st.caption("Find the optimal threshold that minimizes your expected maintenance cost.")
        fig = px.line(sens, x="threshold", y="expected_cost",
                      title="Expected Cost vs. Decision Threshold",
                      labels={"threshold":"Decision Threshold","expected_cost":"Expected Cost ($)"})
        best_t = sens.loc[sens["expected_cost"].idxmin()]
        fig.add_vline(x=best_t["threshold"], line_dash="dash", line_color="green",
                      annotation_text=f"Optimal: {best_t['threshold']:.2f}", annotation_position="top right")
        fig.add_vline(x=threshold, line_dash="dot", line_color="blue",
                      annotation_text=f"Current: {threshold:.2f}", annotation_position="bottom right")
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        col1.metric("Current Threshold", f"{threshold:.2f}")
        col2.metric("Optimal Threshold", f"{best_t['threshold']:.2f}",
                    delta=f"${best_t['expected_cost'] - opt['expected_cost']:,.0f} vs current")
else:
    st.info("👈 Set your parameters in the sidebar and click **Run Analysis** to start.")
