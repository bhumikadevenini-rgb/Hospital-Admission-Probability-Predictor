"""
Hospital Admission Probability Predictor
----------------------------------------
An interactive Streamlit application that estimates the probability of inpatient
hospital admission for Emergency Department (ED) patients using triage vitals,
demographics, arrival mode, and medical history.

Features:
- Single-patient real-time admission probability & risk band prediction
- Batch CSV prediction with downloadable results
- Multi-model benchmark comparison (Logistic Regression, Random Forest, Gradient Boosting)
- Interactive exploratory data insights and feature importance charts
"""

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.generate_data import generate_hospital_data
from src.model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    classify_risk,
    get_feature_importance,
    train_and_evaluate,
)

# Page configuration
st.set_page_config(
    page_title="Hospital Admission Probability Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = os.path.join("data", "hospital_er_admissions.csv")


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load sample CSV dataset or generate it automatically if missing."""
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    df = generate_hospital_data(n_samples=2500, seed=42)
    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


@st.cache_resource
def get_trained_models(df: pd.DataFrame):
    """Train and cache scikit-learn pipelines and evaluation metrics."""
    return train_and_evaluate(df)


def render_gauge(probability: float, risk_label: str, color: str) -> go.Figure:
    """Build a Plotly gauge chart displaying admission probability."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100, 1),
            number={"suffix": "%", "font": {"size": 40, "color": color}},
            title={"text": f"Admission Probability ({risk_label})", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "#dcfce7"},
                    {"range": [40, 70], "color": "#fef3c7"},
                    {"range": [70, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.75,
                    "value": round(probability * 100, 1),
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def main():
    st.title("🏥 Hospital Admission Probability Predictor")
    st.caption(
        "Predict Emergency Department (ED) inpatient admission likelihood using "
        "open-source machine learning (scikit-learn + Streamlit). "
        "Note: Uses synthetic data for educational/portfolio demonstration only."
    )

    df = load_dataset()
    pipelines, metrics_df, diagnostics = get_trained_models(df)

    # Sidebar controls
    st.sidebar.header("⚙️ Model Settings")
    default_model = metrics_df.iloc[0]["Model"]
    selected_model_name = st.sidebar.selectbox(
        "Active Prediction Model",
        options=metrics_df["Model"].tolist(),
        index=0,
    )
    active_pipeline = pipelines[selected_model_name]

    st.sidebar.markdown("---")
    st.sidebar.subheader("Dataset Summary")
    st.sidebar.metric("Total ED Visits", f"{len(df):,}")
    st.sidebar.metric("Admission Rate", f"{df['admitted'].mean() * 100:.1f}%")
    st.sidebar.metric("Best ROC-AUC", f"{metrics_df.iloc[0]['ROC-AUC']:.3f} ({default_model})")

    # Main navigation tabs
    tab_predict, tab_batch, tab_perf, tab_eda = st.tabs(
        ["🩺 Single Patient Predictor", "📂 Batch CSV Prediction", "📊 Model Performance", "🔍 Data Explorer"]
    )

    # --- TAB 1: Single Patient Predictor ---
    with tab_predict:
        st.subheader("Enter Patient Triage & Vital Signs")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age (years)", 1, 95, 62)
            gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            arrival_mode = st.selectbox("Arrival Mode", ["Walk-in", "Ambulance", "Transfer"], index=1)
            chief_complaint = st.selectbox(
                "Chief Complaint",
                [
                    "Chest Pain",
                    "Shortness of Breath",
                    "Abdominal Pain",
                    "Fever/Infection",
                    "Minor Injury",
                    "Neurological",
                    "Other",
                ],
                index=0,
            )
            triage_level = st.selectbox(
                "ESI Triage Level (1 = Critical, 5 = Non-urgent)",
                [1, 2, 3, 4, 5],
                index=1,
            )

        with col2:
            systolic_bp = st.number_input("Systolic BP (mmHg)", 70, 220, 145)
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", 40, 130, 90)
            heart_rate = st.number_input("Heart Rate (bpm)", 40, 180, 108)
            respiratory_rate = st.number_input("Respiratory Rate (/min)", 10, 42, 22)
            spo2 = st.slider("Oxygen Saturation SpO2 (%)", 72.0, 100.0, 93.5, 0.5)

        with col3:
            temperature_c = st.slider("Temperature (°C)", 35.0, 41.5, 37.8, 0.1)
            pain_score = st.slider("Pain Score (0–10)", 0, 10, 7)
            prior_er_visits_6m = st.number_input("Prior ED Visits (last 6 months)", 0, 15, 2)
            chronic_conditions_count = st.number_input("Chronic Conditions Count", 0, 10, 3)
            insurance_type = st.selectbox("Insurance Type", ["Public", "Private", "Uninsured"])
            shift_time = st.selectbox("Arrival Shift", ["Day", "Evening", "Night"])

        patient_df = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "arrival_mode": arrival_mode,
            "chief_complaint": chief_complaint,
            "triage_level": triage_level,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "heart_rate": heart_rate,
            "respiratory_rate": respiratory_rate,
            "spo2": spo2,
            "temperature_c": temperature_c,
            "pain_score": pain_score,
            "prior_er_visits_6m": prior_er_visits_6m,
            "chronic_conditions_count": chronic_conditions_count,
            "insurance_type": insurance_type,
            "shift_time": shift_time,
        }])

        prob = float(active_pipeline.predict_proba(patient_df)[0, 1])
        risk_label, color = classify_risk(prob)

        st.markdown("---")
        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            st.plotly_chart(render_gauge(prob, risk_label, color), use_container_width=True)

        with res_col2:
            st.markdown(f"### Assessment: :{ 'red' if risk_label=='High Risk' else 'orange' if risk_label=='Moderate Risk' else 'green' }[{risk_label}]")
            if risk_label == "High Risk":
                st.write(
                    "The patient profile indicates a **high likelihood of inpatient admission**. "
                    "Consider prioritizing bed management alerts and early specialist consultation."
                )
            elif risk_label == "Moderate Risk":
                st.write(
                    "The patient falls into an **intermediate risk band**. "
                    "Monitor vital sign trends closely and reassess following initial stabilization/diagnostics."
                )
            else:
                st.write(
                    "The patient shows a **low likelihood of admission**. "
                    "Standard ED evaluation and outpatient discharge planning may be appropriate."
                )

            # Highlight notable clinical risk triggers
            flags = []
            if triage_level <= 2:
                flags.append(f"High acuity triage level ({triage_level})")
            if spo2 < 93:
                flags.append(f"Low SpO2 ({spo2}%)")
            if heart_rate > 110:
                flags.append(f"Elevated heart rate ({heart_rate} bpm)")
            if systolic_bp < 95 or systolic_bp > 180:
                flags.append(f"Abnormal systolic BP ({systolic_bp} mmHg)")
            if temperature_c > 38.5:
                flags.append(f"Fever ({temperature_c}°C)")
            if arrival_mode in ("Ambulance", "Transfer"):
                flags.append(f"Arrival via {arrival_mode}")
            if flags:
                st.markdown("**Notable Risk Triggers:**")
                for fl in flags:
                    st.markdown(f"- {fl}")

    # --- TAB 2: Batch CSV Prediction ---
    with tab_batch:
        st.subheader("Batch Admission Prediction")
        st.write(
            "Upload a CSV file containing the required patient columns to score multiple ED visits at once. "
            "If you don't have a file handy, download the sample template below."
        )
        required_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        sample_template = df[required_cols].head(20)
        st.download_button(
            label="📥 Download Sample Input CSV (20 rows)",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="sample_patients_input.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload Patient CSV", type=["csv"])
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            missing = [c for c in required_cols if c not in batch_df.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                probs = active_pipeline.predict_proba(batch_df[required_cols])[:, 1]
                out_df = batch_df.copy()
                out_df["admission_probability"] = (probs * 100).round(2)
                out_df["risk_band"] = [classify_risk(p)[0] for p in probs]
                st.success(f"Successfully scored {len(out_df)} patient records using {selected_model_name}.")
                st.dataframe(out_df.head(50), use_container_width=True)
                st.download_button(
                    label="📤 Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="admission_predictions.csv",
                    mime="text/csv",
                )

    # --- TAB 3: Model Performance ---
    with tab_perf:
        st.subheader("Model Benchmark Comparison (80/20 Stratified Hold-out)")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            fig_roc = go.Figure()
            for name, diag in diagnostics.items():
                auc_val = metrics_df.loc[metrics_df["Model"] == name, "ROC-AUC"].values[0]
                fig_roc.add_trace(
                    go.Scatter(x=diag["fpr"], y=diag["tpr"], mode="lines", name=f"{name} (AUC={auc_val:.3f})")
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random")
            )
            fig_roc.update_layout(
                title="ROC Curves",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=380,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with p_col2:
            cm = diagnostics[selected_model_name]["confusion_matrix"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["Discharged", "Admitted"],
                y=["Discharged", "Admitted"],
                title=f"Confusion Matrix — {selected_model_name}",
            )
            fig_cm.update_layout(height=380)
            st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader(f"Top Feature Drivers — {selected_model_name}")
        imp_df = get_feature_importance(active_pipeline, top_n=12)
        fig_imp = px.bar(
            imp_df.sort_values("Importance", ascending=True),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 12 Predictive Features",
            color="Importance",
            color_continuous_scale="Teal",
        )
        fig_imp.update_layout(height=420)
        st.plotly_chart(fig_imp, use_container_width=True)

    # --- TAB 4: Data Explorer ---
    with tab_eda:
        st.subheader("Exploratory Data Insights")
        e_col1, e_col2 = st.columns(2)
        with e_col1:
            triage_rate = df.groupby("triage_level")["admitted"].mean().reset_index()
            triage_rate["admitted"] = triage_rate["admitted"] * 100
            fig_t = px.bar(
                triage_rate,
                x="triage_level",
                y="admitted",
                title="Admission Rate (%) by ESI Triage Level",
                labels={"triage_level": "ESI Triage Level (1=Critical)", "admitted": "Admission Rate (%)"},
                color="admitted",
                color_continuous_scale="Reds",
            )
            st.plotly_chart(fig_t, use_container_width=True)

        with e_col2:
            comp_rate = df.groupby("chief_complaint")["admitted"].mean().sort_values(ascending=True).reset_index()
            comp_rate["admitted"] = comp_rate["admitted"] * 100
            fig_c = px.bar(
                comp_rate,
                x="admitted",
                y="chief_complaint",
                orientation="h",
                title="Admission Rate (%) by Chief Complaint",
                labels={"chief_complaint": "Chief Complaint", "admitted": "Admission Rate (%)"},
                color="admitted",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_c, use_container_width=True)

        st.markdown("**Sample Dataset Records**")
        st.dataframe(df.head(15), use_container_width=True)


if __name__ == "__main__":
    main()
