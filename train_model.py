"""Train and evaluate Logistic Regression loan approval risk model."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from generate_data import DATA_PATH, generate_loan_dataset

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "loan_model.pkl"
METRICS_PATH = BASE_DIR / "reports" / "evaluation_metrics.json"
CHARTS_DIR = BASE_DIR / "static" / "charts"

NUMERIC_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "TotalIncome",
    "LoanToIncomeRatio",
    "EstimatedEMI",
    "LogTotalIncome",
    "LogLoanAmount",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific financial ratios while keeping missing values safe."""
    out = df.copy()
    app_inc = pd.to_numeric(out["ApplicantIncome"], errors="coerce").fillna(0.0)
    co_inc = pd.to_numeric(out["CoapplicantIncome"], errors="coerce").fillna(0.0)
    loan_amt = pd.to_numeric(out["LoanAmount"], errors="coerce")
    term = pd.to_numeric(out["Loan_Amount_Term"], errors="coerce").fillna(360.0)

    total_inc = app_inc + co_inc
    loan_filled = loan_amt.fillna(loan_amt.median() if not loan_amt.dropna().empty else 130.0)

    out["TotalIncome"] = total_inc
    out["LoanToIncomeRatio"] = (loan_filled * 1000.0) / (total_inc * 12.0 + 1.0)
    out["EstimatedEMI"] = (loan_filled * 1000.0) / np.maximum(term, 12.0)
    out["LogTotalIncome"] = np.log1p(np.maximum(total_inc, 0.0))
    out["LogLoanAmount"] = np.log1p(np.maximum(loan_filled, 0.0))
    return out


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]
    )


def save_evaluation_charts(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    feature_names: list[str],
    coefs: np.ndarray,
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": "#16191f",
        "axes.facecolor": "#16191f",
        "axes.edgecolor": "#2e3440",
        "axes.labelcolor": "#94a3b8",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f1f5f9",
    })

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Rejected (N)", "Approved (Y)"],
        yticklabels=["Rejected (N)", "Approved (Y)"],
        ax=ax,
    )
    ax.set_title("Confusion matrix (test set)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(fpr, tpr, color="#10b981", linewidth=2.0, label=f"Logistic Regression (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#475569", linewidth=1)
    ax.set_title("ROC curve")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(color="#262b35", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "roc_curve.png", dpi=140)
    plt.close(fig)

    # 3. Top Logistic Regression Coefficients
    coef_df = (
        pd.DataFrame({"feature": feature_names, "coef": coefs})
        .assign(abs_coef=lambda d: d["coef"].abs())
        .sort_values("abs_coef", ascending=True)
        .tail(12)
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    colors = ["#ef4444" if c < 0 else "#10b981" for c in coef_df["coef"]]
    ax.barh(coef_df["feature"], coef_df["coef"], color=colors)
    ax.axvline(0, color="#64748b", linewidth=0.9)
    ax.set_title("Logistic regression feature weights")
    ax.set_xlabel("Log-odds coefficient")
    ax.grid(axis="x", color="#262b35", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "feature_importance.png", dpi=140)
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_loan_dataset().to_csv(DATA_PATH, index=False)

    raw_df = pd.read_csv(DATA_PATH)
    df = engineer_features(raw_df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df["Loan_Status"] == "Y").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    cat_names = list(
        preprocessor.named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(CATEGORICAL_FEATURES)
    )
    feature_names = NUMERIC_FEATURES + cat_names
    coefs = clf.coef_[0]

    save_evaluation_charts(y_test, y_pred, y_prob, feature_names, coefs)

    top_weights = (
        pd.DataFrame({"feature": feature_names, "coefficient": np.round(coefs, 4)})
        .assign(abs_val=lambda d: d["coefficient"].abs())
        .sort_values("abs_val", ascending=False)
        .head(10)[["feature", "coefficient"]]
        .to_dict(orient="records")
    )

    metrics: dict[str, Any] = {
        "model_type": "Logistic Regression (Scikit-Learn Pipeline)",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "approval_rate_pct": round(float(y.mean() * 100), 2),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "cv_5fold_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_5fold_std": round(float(cv_scores.std()), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, target_names=["Rejected", "Approved"], output_dict=True),
        "top_feature_weights": top_weights,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    report = train_and_evaluate()
    print("Training complete:")
    print(json.dumps({k: v for k, v in report.items() if k != "classification_report"}, indent=2))
