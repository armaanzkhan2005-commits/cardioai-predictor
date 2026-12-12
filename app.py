from UI.report_page import report_page
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
import shap
import streamlit_shap

from UI.login_page import login_page
from UI.dashboard import dashboard
from UI.predictor_ui import predictor_ui
from UI.result_page import result_page
from auth_system import init_db

# --- Initialize Database ---
init_db()

# --- Page Configuration ---
st.set_page_config(
    page_title="OnePersonAI - Heart Disease Predictor",
    page_icon="🫀",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --- Session State Initialization ---
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if "username" not in st.session_state:
    st.session_state["username"] = ""

if "page" not in st.session_state:
    st.session_state["page"] = "login"

if "prediction" not in st.session_state:
    st.session_state["prediction"] = None

if "run_prediction" not in st.session_state:
    st.session_state["run_prediction"] = False


# --- Model Loading ---
@st.cache_resource
def load_models():
    try:
        model                 = joblib.load('heart_disease_model.pkl')
        scaler                = joblib.load('scaler.pkl')
        X_train_scaled_sample = joblib.load('X_train_scaled_sample.pkl')
        return model, scaler, X_train_scaled_sample, True

    except FileNotFoundError:
        np.random.seed(42)

        feature_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
        ]

        n_samples = 500
        X_sample  = np.random.randn(n_samples, len(feature_names))
        y_sample  = (
            (X_sample[:, 0] > 0) &
            (X_sample[:, 4] > 0) &
            (X_sample[:, 7] < 0)
        ).astype(int)

        model  = RandomForestClassifier(n_estimators=100, random_state=42)
        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X_sample)
        model.fit(X_scaled, y_sample)

        X_train_scaled_sample = X_scaled[
            np.random.choice(
                X_scaled.shape[0],
                min(100, X_scaled.shape[0]),
                replace=False
            )
        ]

        return model, scaler, X_train_scaled_sample, False


# --- Metrics Loading ---
@st.cache_data
def load_metrics():
    try:
        return joblib.load('metrics.pkl')
    except FileNotFoundError:
        return None


# --- Model Evaluation Display ---
def display_model_evaluation():
    metrics = load_metrics()

    st.markdown("---")
    st.markdown("## 📊 Model Evaluation")

    if metrics is None:
        st.warning(
            "⚠️ `metrics.pkl` not found. "
            "Please run `train_and_save_model.py` first to generate evaluation metrics."
        )
        return

    # --- Metric Cards ---
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        label="✅ Accuracy",
        value=f"{metrics['accuracy'] * 100:.2f}%"
    )
    col2.metric(
        label="🎯 Precision",
        value=f"{metrics['precision'] * 100:.2f}%"
    )
    col3.metric(
        label="🔍 Recall",
        value=f"{metrics['recall'] * 100:.2f}%"
    )
    col4.metric(
        label="⚖️ F1 Score",
        value=f"{metrics['f1'] * 100:.2f}%"
    )
    col5.metric(
        label="📈 ROC-AUC",
        value=f"{metrics['roc_auc']:.4f}"
    )

    # --- Confusion Matrix ---
    if "confusion_matrix" in metrics and metrics["confusion_matrix"] is not None:
        st.markdown("#### 🔢 Confusion Matrix")

        cm = np.array(metrics["confusion_matrix"])

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"],
            linewidths=0.5,
            linecolor="gray"
        )
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("Actual Label", fontsize=11)
        ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
        plt.tight_layout()

        col_left, col_center, col_right = st.columns([1, 2, 1])
        with col_center:
            st.pyplot(fig)

        plt.close(fig)

    st.markdown("---")


# --- Navigation Helper ---
def navigate_to(page: str):
    st.session_state["page"] = page
    st.rerun()


# --- Page Router ---
current_page = st.session_state["page"]

# --- Force login if not authenticated ---
if not st.session_state["logged_in"]:
    st.session_state["page"] = "login"
    current_page = "login"

model, scaler, X_train_scaled_sample, is_pretrained = load_models()


# -----------------------------------------------------
# LOGIN PAGE
# -----------------------------------------------------
if current_page == "login":

    login_page()

    if st.session_state.get("logged_in"):
        navigate_to("predictor")


# -----------------------------------------------------
# DASHBOARD PAGE
# -----------------------------------------------------
elif current_page == "dashboard":

    dashboard()

    display_model_evaluation()

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        if st.button(
            "🫀 Go to Heart Disease Predictor",
            use_container_width=True,
            key="dash_to_pred"
        ):
            navigate_to("predictor")


# -----------------------------------------------------
# PREDICTOR PAGE
# -----------------------------------------------------
elif current_page == "predictor":

    predictor_ui()

    if st.session_state.get("run_prediction"):
        prediction_value = st.session_state.get("prediction_value", 0)
        st.session_state["prediction"]     = prediction_value
        st.session_state["run_prediction"] = False
        navigate_to("result")

    st.markdown("<br>", unsafe_allow_html=True)

    col_back, col_mid, col_pred = st.columns([1, 2, 1])

    with col_back:
        if st.button(
            "← Dashboard",
            use_container_width=True,
            key="pred_to_dash"
        ):
            navigate_to("dashboard")

    with col_pred:
        if st.button(
            "✅ Demo Safe Result",
            use_container_width=True,
            key="demo_safe"
        ):
            st.session_state["prediction"] = 0
            navigate_to("result")

        if st.button(
            "⚠️ Demo Risk Result",
            use_container_width=True,
            key="demo_risk"
        ):
            st.session_state["prediction"] = 1
            navigate_to("result")


# -----------------------------------------------------
# RESULT PAGE
# -----------------------------------------------------
elif current_page == "result":

    prediction = st.session_state.get("prediction", 0)

    result_page(prediction)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:
        if st.button(
            "← New Prediction",
            use_container_width=True,
            key="result_to_pred"
        ):
            navigate_to("predictor")

    with col3:
        if st.button(
            "🏠 Dashboard",
            use_container_width=True,
            key="result_to_dash"
        ):
            navigate_to("dashboard")


# -----------------------------------------------------
# REPORT PAGE
# -----------------------------------------------------
elif current_page == "report":

    report_page()


# -----------------------------------------------------
# FALLBACK
# -----------------------------------------------------
else:

    st.session_state["page"] = "login"
    st.rerun()