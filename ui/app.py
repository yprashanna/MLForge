"""
MLForge Streamlit Dashboard — the main UI for the whole platform.

Upload CSV → Profile → Train → Evaluate → Deploy → Monitor
All in one page, all free.
"""
import io
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st

# add project root to path so relative imports work when streamlit runs from ui/
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import API_HOST, API_PORT, DEFAULT_TARGET_COLUMN, MODEL_DIR
from monitoring.drift_monitor import (
    get_prediction_volume_by_day,
    get_recent_drift_checks,
    init_db,
    run_drift_check,
    store_reference_data,
)
from monitoring.alerts import send_drift_alert
from pipeline.drift_detector import summarize_drift
from pipeline.evaluator import results_to_dataframe
from pipeline.feature_engineering import FeatureEngineer
from pipeline.ingestion import infer_column_types, load_csv, split_features_target
from pipeline.profiler import profile_dataset
from pipeline.trainer import train_all_models
from pipeline.evaluator import evaluate_models
from sklearn.model_selection import train_test_split
from validation.data_validator import build_default_rules, validate

# try to import mlflow — warn if not running
try:
    from registry.mlflow_manager import log_all_runs, setup_mlflow
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- Page Config ----------
st.set_page_config(
    page_title="MLForge — MLOps Platform",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Custom CSS ----------
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .metric-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #313244;
    }
    .status-ok { color: #a6e3a1; font-weight: bold; }
    .status-warn { color: #f9e2af; font-weight: bold; }
    .status-err { color: #f38ba8; font-weight: bold; }
    .step-badge {
        background: #313244;
        border-radius: 50%;
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        margin-right: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ---------- Session State ----------
def init_session():
    defaults = {
        "raw_df": None,
        "profile": None,
        "feature_engineer": None,
        "eval_results": None,
        "trained_models": None,
        "best_model": None,
        "best_model_name": None,
        "X_test": None,
        "y_test": None,
        "target_col": DEFAULT_TARGET_COLUMN,
        "training_done": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session()
init_db()

# ---------- Sidebar ----------
st.sidebar.markdown("## ⚙️ MLForge")
st.sidebar.markdown("*End-to-end MLOps platform*")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Data Profiling", "🔧 Train Models", "📈 Evaluate", "🚀 Deploy & Predict", "🔍 Monitor Drift"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.markdown("**Free Stack**")
st.sidebar.markdown("- MLflow (local)")
st.sidebar.markdown("- FastAPI serving")
st.sidebar.markdown("- SQLite metadata")
st.sidebar.markdown("- No paid APIs")

# ---------- Home ----------
if page == "🏠 Home":
    st.markdown('<div class="main-header">⚙️ MLForge</div>', unsafe_allow_html=True)
    st.markdown("**End-to-end MLOps platform — 100% free, runs locally**")
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Models Supported", "4", "LR · RF · XGB · LGBM")
    with col2:
        st.metric("Cost", "$0", "100% free stack")
    with col3:
        st.metric("Drift Tests", "2", "KS-test + PSI")
    with col4:
        st.metric("Storage", "SQLite", "No cloud DB")

    st.divider()
    st.subheader("Pipeline Overview")
    st.code("""
Upload CSV → Validate → Profile → Feature Engineering → Train 4 Models
    → Evaluate (Acc, F1, AUC) → Register Best in MLflow → Deploy FastAPI
    → Monitor for Data Drift (KS-test + PSI) → Alert on Drift Detected
    """, language="text")

    st.subheader("Quick Start")
    st.markdown("1. Upload your CSV in **Data Profiling**")
    st.markdown("2. Train models in **Train Models**")
    st.markdown("3. Check results in **Evaluate**")
    st.markdown("4. Send predictions in **Deploy & Predict**")
    st.markdown("5. Watch for drift in **Monitor Drift**")

    if HAS_MLFLOW:
        st.info("MLflow: Navigate to http://localhost:5000 to see experiment tracking UI")
    else:
        st.warning("MLflow not found. Run: `pip install mlflow && mlflow server`")


# ---------- Data Profiling ----------
elif page == "📊 Data Profiling":
    st.header("📊 Data Profiling")

    upload_col, cfg_col = st.columns([3, 1])
    with upload_col:
        uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
    with cfg_col:
        target_col = st.text_input("Target column", value=DEFAULT_TARGET_COLUMN)
        st.session_state.target_col = target_col

    # also let them use the sample data
    use_sample = st.checkbox("Use built-in sample dataset (credit scoring, 1000 rows)")

    if use_sample:
        sample_path = Path(__file__).parent.parent / "data" / "sample.csv"
        if sample_path.exists():
            st.session_state.raw_df = pd.read_csv(sample_path)
            st.success(f"Loaded sample.csv ({len(st.session_state.raw_df)} rows)")
        else:
            st.error("sample.csv not found — run `make data` to generate it")
    elif uploaded:
        try:
            st.session_state.raw_df = pd.read_csv(uploaded)
            st.success(f"Loaded {len(st.session_state.raw_df)} rows × {len(st.session_state.raw_df.columns)} columns")
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

    if st.session_state.raw_df is not None:
        df = st.session_state.raw_df

        # run validation before profiling — catch bad data early
        st.subheader("Data Validation")
        if target_col in df.columns:
            rules = build_default_rules(df, target_col)
            report = validate(df, rules)

            vcol1, vcol2, vcol3 = st.columns(3)
            vcol1.metric("Rules Passed", f"{report.passed}/{report.total_rules}")
            vcol2.metric("Errors", report.failed_errors, delta_color="inverse")
            vcol3.metric("Warnings", report.failed_warnings, delta_color="inverse")

            if not report.is_valid:
                st.error("Validation errors found — check your data before training")
            elif report.failed_warnings > 0:
                st.warning("Validation warnings — training will proceed but review the data")
            else:
                st.success("All validation checks passed ✓")

            with st.expander("View validation details"):
                vdf = pd.DataFrame([
                    {"Rule": r.rule_name, "Column": r.column or "—", "Status": "✓" if r.passed else "✗", "Severity": r.severity, "Message": r.message}
                    for r in report.results
                ])
                st.dataframe(vdf, use_container_width=True)

        st.divider()
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

        col_info = infer_column_types(df)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{col_info['n_rows']:,}")
        c2.metric("Columns", col_info["n_cols"])
        c3.metric("Numerical", len(col_info["numerical"]))
        c4.metric("Categorical", len(col_info["categorical"]))

        if st.button("🔍 Run Full Profile", type="primary"):
            with st.spinner("Profiling dataset..."):
                profile = profile_dataset(df)
                st.session_state.profile = profile

        if st.session_state.profile:
            profile = st.session_state.profile
            st.subheader("Missing Values")
            if profile["missing"]:
                miss_df = pd.DataFrame([
                    {"Column": col, "Missing Count": v["count"], "Missing %": v["pct"]}
                    for col, v in profile["missing"].items()
                ])
                st.dataframe(miss_df, use_container_width=True)
                st.bar_chart(miss_df.set_index("Column")["Missing %"])
            else:
                st.success("No missing values ✓")

            st.subheader("Column Statistics")
            num_cols = [c for c in profile["columns"] if "mean" in profile["columns"][c]]
            if num_cols:
                stats_rows = []
                for col in num_cols:
                    s = profile["columns"][col]
                    stats_rows.append({
                        "Column": col,
                        "Mean": s.get("mean"),
                        "Std": s.get("std"),
                        "Min": s.get("min"),
                        "Max": s.get("max"),
                        "Skewness": s.get("skewness"),
                        "Outliers (IQR)": s.get("n_outliers_iqr"),
                    })
                st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)

            if "high_correlation_pairs" in profile and profile["high_correlation_pairs"]:
                st.subheader("⚠️ Highly Correlated Feature Pairs (>0.85)")
                st.dataframe(pd.DataFrame(profile["high_correlation_pairs"]), use_container_width=True)

            if "correlation_matrix" in profile:
                with st.expander("Correlation Matrix"):
                    corr_df = pd.DataFrame(profile["correlation_matrix"])
                    st.dataframe(corr_df.style.background_gradient(cmap="coolwarm"), use_container_width=True)


# ---------- Train Models ----------
elif page == "🔧 Train Models":
    st.header("🔧 Train Models")

    if st.session_state.raw_df is None:
        st.warning("Upload a dataset in Data Profiling first")
        st.stop()

    df = st.session_state.raw_df
    target_col = st.session_state.target_col

    if target_col not in df.columns:
        st.error(f"Target column '{target_col}' not found. Set it in Data Profiling tab.")
        st.stop()

    # check class distribution
    st.subheader("Target Distribution")
    vc = df[target_col].value_counts()
    st.bar_chart(vc)
    if df[target_col].nunique() > 2:
        st.warning("Target column has >2 unique values — this pipeline is for binary classification. Multi-class support: TODO")

    col1, col2, col3 = st.columns(3)
    with col1:
        test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
    with col2:
        cv_folds = st.selectbox("CV folds", [3, 5, 10], index=1)
    with col3:
        scale_method = st.selectbox("Scaling", ["standard", "minmax"])

    if st.button("🚀 Start Training", type="primary"):
        with st.spinner("Running full pipeline..."):
            progress = st.progress(0, "Splitting data...")
            X, y = split_features_target(df, target_col)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            progress.progress(15, "Engineering features...")

            fe = FeatureEngineer(target_col=target_col, scale_method=scale_method)
            X_train_t = fe.fit_transform(X_train, y_train)
            X_test_t = fe.transform(X_test)

            st.session_state.feature_engineer = fe
            st.session_state.X_test = X_test_t
            st.session_state.y_test = y_test

            progress.progress(30, "Training models...")
            trained = train_all_models(X_train_t, y_train, cv_folds=cv_folds)

            progress.progress(70, "Evaluating models...")
            eval_results, best_tm = evaluate_models(trained, X_test_t, y_test)

            st.session_state.eval_results = eval_results
            st.session_state.trained_models = {tm.name: tm.model for tm in trained}
            st.session_state.best_model = best_tm.model
            st.session_state.best_model_name = best_tm.name
            st.session_state.training_done = True

            # store reference distribution for drift detection
            progress.progress(85, "Storing reference data for drift detection...")
            store_reference_data(X_train)

            # save best model locally as fallback
            import pickle
            model_path = MODEL_DIR / f"best_model_{best_tm.name.lower()}.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(best_tm.model, f)
            fe.save(MODEL_DIR / "feature_engineer.pkl")

            # log to MLflow if available
            progress.progress(90, "Logging to MLflow...")
            if HAS_MLFLOW:
                try:
                    profile = profile_dataset(df)
                    log_all_runs(eval_results, st.session_state.trained_models, fe, profile)
                    st.info("Runs logged to MLflow → http://localhost:5000")
                except Exception as e:
                    st.warning(f"MLflow logging failed (server running?): {e}")

            progress.progress(100, "Done!")
            time.sleep(0.5)

        st.success(f"✅ Training complete! Best model: **{best_tm.name}**")
        st.balloons()

    if st.session_state.training_done and st.session_state.feature_engineer:
        fe = st.session_state.feature_engineer
        st.subheader("Feature Engineering Summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Numerical columns", len(fe._num_cols))
        c2.metric("OHE categorical", len(fe._cat_ohe_cols))
        c3.metric("Selected features", len(fe._selected_features or []))
        if fe._selected_features:
            st.write("**Selected features:**", ", ".join(fe._selected_features[:10]),
                     ("..." if len(fe._selected_features) > 10 else ""))


# ---------- Evaluate ----------
elif page == "📈 Evaluate":
    st.header("📈 Model Evaluation")

    if not st.session_state.training_done:
        st.warning("Train models first")
        st.stop()

    eval_results = st.session_state.eval_results
    results_df = results_to_dataframe(eval_results)

    st.subheader("Model Comparison")
    st.dataframe(
        results_df.style.highlight_max(subset=["ROC-AUC", "F1 Score", "Accuracy"], color="#2ecc71"),
        use_container_width=True,
    )

    best = next(r for r in eval_results if r.is_best)
    st.success(f"🏆 Best Model: **{best.model_name}** (ROC-AUC: {best.roc_auc:.4f})")

    # metrics charts
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("ROC-AUC Comparison")
        chart_data = pd.DataFrame(
            {"ROC-AUC": [r.roc_auc for r in eval_results]},
            index=[r.model_name for r in eval_results]
        )
        st.bar_chart(chart_data)

    with c2:
        st.subheader("F1 Score Comparison")
        chart_data2 = pd.DataFrame(
            {"F1": [r.f1 for r in eval_results]},
            index=[r.model_name for r in eval_results]
        )
        st.bar_chart(chart_data2)

    # confusion matrix for the best model
    st.subheader(f"Confusion Matrix — {best.model_name}")
    cm = best.confusion_matrix
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )
    st.dataframe(cm_df, use_container_width=False)

    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True Negative", tn)
    c2.metric("False Positive", fp)
    c3.metric("False Negative", fn)
    c4.metric("True Positive", tp)

    # CV scores
    st.subheader("Cross-Validation AUC")
    cv_data = pd.DataFrame([
        {"Model": r.model_name, "CV AUC Mean": r.cv_auc_mean, "CV AUC Std": r.cv_auc_std}
        for r in eval_results
    ])
    st.dataframe(cv_data, use_container_width=True)


# ---------- Deploy & Predict ----------
elif page == "🚀 Deploy & Predict":
    st.header("🚀 Deploy & Predict")

    if not st.session_state.training_done:
        st.warning("Train a model first")
        st.stop()

    api_url = st.text_input(
        "FastAPI endpoint URL",
        value=f"http://{API_HOST}:{API_PORT}",
        help="Start the API with: make serve"
    )

    # check if API is alive
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("Check API Health"):
            try:
                r = requests.get(f"{api_url}/health", timeout=3)
                if r.status_code == 200:
                    data = r.json()
                    if data["model_loaded"]:
                        st.success("API online — model loaded ✓")
                    else:
                        st.warning("API online but no model loaded yet")
                else:
                    st.error(f"API returned {r.status_code}")
            except Exception:
                st.error("API unreachable — run `make serve` in another terminal")

    st.divider()
    st.subheader("Test Prediction")
    st.markdown("Paste JSON or use the form below. Column names must match training data.")

    # show example payload
    if st.session_state.raw_df is not None:
        sample_row = st.session_state.raw_df.drop(columns=[st.session_state.target_col], errors="ignore").head(1).to_dict(orient="records")[0]
        with st.expander("Example payload"):
            st.json({"data": [sample_row]})

    payload_text = st.text_area(
        "Request payload (JSON)",
        value=json.dumps({
            "data": [{
                "age": 35, "annual_income": 65000, "loan_amount": 12000,
                "loan_term_months": 36, "credit_score": 720,
                "num_credit_lines": 5, "debt_to_income_ratio": 0.25,
                "employment_years": 7.5, "num_late_payments": 0,
                "num_inquiries": 2, "home_ownership": "MORTGAGE",
                "employment_status": "EMPLOYED",
                "loan_purpose": "DEBT_CONSOLIDATION", "has_cosigner": 0,
            }]
        }, indent=2),
        height=250,
    )

    if st.button("🎯 Send Prediction", type="primary"):
        try:
            payload = json.loads(payload_text)
            r = requests.post(f"{api_url}/predict", json=payload, timeout=10)
            if r.status_code == 200:
                result = r.json()
                st.success("Prediction received!")
                c1, c2, c3 = st.columns(3)
                c1.metric("Prediction", result["predictions"][0])
                c2.metric("Probability", f"{result['probabilities'][0]:.4f}")
                c3.metric("Latency", f"{result['latency_ms']} ms")
                st.json(result)
            else:
                st.error(f"Error {r.status_code}: {r.text}")
        except json.JSONDecodeError:
            st.error("Invalid JSON payload")
        except Exception as e:
            st.error(f"Request failed: {e}")

    st.divider()
    st.subheader("Local Prediction (no API needed)")
    st.markdown("Use the in-memory model directly — no FastAPI required.")

    if st.session_state.best_model and st.session_state.feature_engineer:
        if st.button("Run prediction on test set sample"):
            X_test = st.session_state.X_test
            y_test = st.session_state.y_test
            sample = X_test.head(5)
            preds = st.session_state.best_model.predict(sample)
            probs = st.session_state.best_model.predict_proba(sample)[:, 1] if hasattr(st.session_state.best_model, "predict_proba") else preds

            out = sample.copy()
            out["prediction"] = preds
            out["probability"] = [round(p, 4) for p in probs]
            out["actual"] = y_test.head(5).values
            st.dataframe(out, use_container_width=True)


# ---------- Monitor Drift ----------
elif page == "🔍 Monitor Drift":
    st.header("🔍 Monitor Data Drift")

    st.markdown("""
    **How it works:**
    Upload a sample of recent production data and compare it against the training distribution.
    We use two tests:
    - **KS-test** (Kolmogorov-Smirnov): compares cumulative distributions — p < 0.05 = drift
    - **PSI** (Population Stability Index): industry standard — PSI > 0.2 = significant drift
    """)

    drift_file = st.file_uploader("Upload production data sample (CSV)", type=["csv"], key="drift_upload")

    if drift_file:
        prod_df = pd.read_csv(drift_file)
        st.success(f"Loaded {len(prod_df)} rows of production data")
        st.dataframe(prod_df.head(5), use_container_width=True)

        if st.button("🔍 Run Drift Check", type="primary"):
            with st.spinner("Running KS-test and PSI..."):
                result = run_drift_check(prod_df)

            if "error" in result:
                st.error(result["error"])
                st.info("Store training data first by completing the training pipeline")
            else:
                overall = result["overall_drift"]
                n_drifted = result["n_features_drifted"]
                n_total = result["n_features_checked"]

                if overall:
                    st.error(f"🚨 DRIFT DETECTED: {n_drifted}/{n_total} features show significant drift!")
                    # fire alerts
                    drifted_names = [r.feature for r in result["results"] if r.drift_detected]
                    send_drift_alert(n_drifted, n_total, drifted_names)
                    st.warning("Retraining recommended. Go to Train Models tab and retrain with updated data.")
                else:
                    st.success(f"✅ No significant drift detected ({n_drifted}/{n_total} features flagged)")

                c1, c2, c3 = st.columns(3)
                c1.metric("Features Checked", n_total)
                c2.metric("Features Drifted", n_drifted, delta_color="inverse")
                c3.metric("Drift Ratio", f"{n_drifted/n_total:.0%}" if n_total > 0 else "N/A")

                st.subheader("Per-Feature Results")
                summary_df = result["summary_df"]
                st.dataframe(summary_df, use_container_width=True)

                # highlight the most drifted features
                if n_drifted > 0:
                    drifted_df = summary_df[summary_df["Overall"] == "🚨 DRIFT"]
                    st.subheader("Drifted Features Detail")
                    st.dataframe(drifted_df, use_container_width=True)

    st.divider()
    st.subheader("Drift Check History")
    history = get_recent_drift_checks(10)
    if history:
        hist_df = pd.DataFrame(history)[["checked_at", "n_features_checked", "n_features_drifted", "overall_drift"]]
        hist_df["overall_drift"] = hist_df["overall_drift"].map({0: "✓ OK", 1: "🚨 DRIFT"})
        st.dataframe(hist_df, use_container_width=True)
    else:
        st.info("No drift checks run yet")

    st.subheader("Prediction Volume")
    vol_df = get_prediction_volume_by_day()
    if not vol_df.empty:
        st.line_chart(vol_df.set_index("day")["count"])
    else:
        st.info("No predictions logged yet")
