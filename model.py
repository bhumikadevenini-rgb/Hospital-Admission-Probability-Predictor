"""
Machine Learning Pipeline for Hospital Admission Probability Prediction.
Builds, trains, and evaluates Logistic Regression, Random Forest,
and Gradient Boosting classifiers using scikit-learn.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "age",
    "triage_level",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "respiratory_rate",
    "spo2",
    "temperature_c",
    "pain_score",
    "prior_er_visits_6m",
    "chronic_conditions_count",
]

CATEGORICAL_FEATURES = [
    "gender",
    "arrival_mode",
    "chief_complaint",
    "insurance_type",
    "shift_time",
]

TARGET_COL = "admitted"


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def get_models() -> Dict[str, Any]:
    """Return dictionary of candidate open-source classifiers."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }


def train_and_evaluate(df: pd.DataFrame) -> Tuple[Dict[str, Pipeline], pd.DataFrame, Dict[str, Any]]:
    """Train all models and compute hold-out test metrics and ROC data."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    fitted_pipelines: Dict[str, Pipeline] = {}
    metrics_rows = []
    diagnostics: Dict[str, Any] = {}

    for name, estimator in get_models().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        metrics_rows.append({
            "Model": name,
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "F1 Score": round(f1_score(y_test, y_pred), 4),
        })

        fitted_pipelines[name] = pipe
        diagnostics[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "confusion_matrix": cm,
        }

    metrics_df = pd.DataFrame(metrics_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    return fitted_pipelines, metrics_df, diagnostics


def get_feature_importance(pipeline: Pipeline, top_n: int = 12) -> pd.DataFrame:
    """Extract top feature importances or absolute coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    feature_names = np.concatenate([NUMERIC_FEATURES, cat_names])

    if hasattr(clf, "feature_importances_"):
        scores = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        scores = np.abs(clf.coef_[0])
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": scores})
    imp_df["Feature"] = imp_df["Feature"].str.replace("_", " ").str.title()
    return imp_df.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)


def classify_risk(probability: float) -> Tuple[str, str]:
    """Map admission probability to a human-readable triage risk band and color."""
    if probability >= 0.70:
        return "High Risk", "#dc2626"
    if probability >= 0.40:
        return "Moderate Risk", "#d97706"
    return "Low Risk", "#16a34a"
