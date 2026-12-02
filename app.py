"""Multi-page Credit Risk & Loan Underwriting Platform (Port 5002)."""

from __future__ import annotations

import csv
import io
import json
import os
import pickle
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from train_model import (
    CATEGORICAL_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    engineer_features,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
HISTORY_DB = BASE_DIR / "data" / "loan_history.db"
SAMPLE_DATA = BASE_DIR / "data" / "loan_applicants.csv"


def read_csv_flexible(raw_bytes: bytes) -> pd.DataFrame:
    """Parse CSV bytes safely across UTF-8, UTF-8-SIG, CP1252, Latin-1, and UTF-16."""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1", "utf-16"):
        try:
            text = raw_bytes.decode(enc)
            sample = text[:4096]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                sep = dialect.delimiter
            except csv.Error:
                sep = ","
            return pd.read_csv(io.StringIO(text), sep=sep)
        except Exception as exc:
            last_err = exc
            continue
    raise ValueError(f"Could not decode CSV file: {last_err}")


def init_history_db() -> None:
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(HISTORY_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                applicant_name TEXT NOT NULL,
                gender TEXT NOT NULL,
                married TEXT NOT NULL,
                dependents TEXT NOT NULL,
                education TEXT NOT NULL,
                self_employed TEXT NOT NULL,
                property_area TEXT NOT NULL,
                applicant_income REAL NOT NULL,
                coapplicant_income REAL NOT NULL,
                loan_amount REAL NOT NULL,
                loan_term REAL NOT NULL,
                credit_history REAL NOT NULL,
                approved INTEGER NOT NULL,
                status_label TEXT NOT NULL,
                probability REAL NOT NULL,
                risk_tier TEXT NOT NULL,
                estimated_emi REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cnt = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        if cnt == 0:
            seeds = [
                ("Arjun Mehta", "Male", "Yes", "1", "Graduate", "No", "Semiurban", 6800, 2100, 140, 360, 1.0, 1, "Approved (Y)", 86.4, "Low Risk (Strong Approval)", 388.89, "2026-11-28 10:15"),
                ("Priya Nair", "Female", "Yes", "0", "Graduate", "No", "Urban", 5400, 1600, 115, 360, 1.0, 1, "Approved (Y)", 81.2, "Low Risk (Strong Approval)", 319.44, "2026-11-29 14:40"),
                ("Karthik Verma", "Male", "No", "2", "Not Graduate", "Yes", "Rural", 2400, 0, 260, 360, 0.0, 0, "Rejected (N)", 14.8, "High Risk (Decline Recommended)", 722.22, "2026-11-30 09:20"),
                ("Sneha Kulkarni", "Female", "No", "0", "Graduate", "No", "Semiurban", 4900, 1200, 125, 240, 1.0, 1, "Approved (Y)", 74.5, "Low Risk (Strong Approval)", 520.83, "2026-12-01 16:05"),
                ("Rahul Sharma", "Male", "Yes", "3+", "Not Graduate", "No", "Rural", 3100, 500, 210, 360, 0.0, 0, "Rejected (N)", 22.1, "High Risk (Decline Recommended)", 583.33, "2026-12-02 11:30"),
            ]
            conn.executemany(
                """
                INSERT INTO applications (
                    applicant_name, gender, married, dependents, education, self_employed, property_area,
                    applicant_income, coapplicant_income, loan_amount, loan_term, credit_history,
                    approved, status_label, probability, risk_tier, estimated_emi, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seeds,
            )


def load_artifacts():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_evaluate()
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, metrics


def assess_risk_factors(row: dict[str, Any], prob: float) -> tuple[str, list[str]]:
    if prob >= 0.72:
        tier = "Low Risk (Strong Approval)"
    elif prob >= 0.50:
        tier = "Moderate Risk (Eligible)"
    else:
        tier = "High Risk (Decline Recommended)"

    notes: list[str] = []
    if float(row.get("Credit_History", 1.0)) == 1.0:
        notes.append("Positive credit history strongly supports repayment reliability.")
    else:
        notes.append("No/poor credit history is the primary negative risk driver.")

    total_inc = float(row.get("ApplicantIncome", 0)) + float(row.get("CoapplicantIncome", 0))
    loan_amt = float(row.get("LoanAmount", 0)) * 1000.0
    annual_ratio = loan_amt / (total_inc * 12.0 + 1.0)
    if annual_ratio > 3.0:
        notes.append(f"Loan-to-annual-income ratio ({annual_ratio:.2f}x) is elevated.")
    else:
        notes.append(f"Loan-to-annual-income ratio ({annual_ratio:.2f}x) is within healthy limits.")

    if row.get("Property_Area") == "Semiurban":
        notes.append("Semiurban property segment historically shows higher approval stability.")
    if row.get("Education") == "Graduate":
        notes.append("Graduate qualification contributes positively to income stability score.")
    return tier, notes


def normalize_batch_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common user CSV column aliases onto expected model schema with safe defaults."""
    col_lookup = {c.strip().lower().replace(" ", "_"): c for c in df.columns}
    aliases = {
        "Gender": ["gender", "sex"],
        "Married": ["married", "marital_status"],
        "Dependents": ["dependents", "num_dependents"],
        "Education": ["education", "qualification"],
        "Self_Employed": ["self_employed", "selfemployed", "employment_type"],
        "ApplicantIncome": ["applicantincome", "applicant_income", "income", "monthly_income"],
        "CoapplicantIncome": ["coapplicantincome", "coapplicant_income", "co_income"],
        "LoanAmount": ["loanamount", "loan_amount", "amount"],
        "Loan_Amount_Term": ["loan_amount_term", "loan_term", "term"],
        "Credit_History": ["credit_history", "credit_score", "credit"],
        "Property_Area": ["property_area", "area", "location"],
    }
    defaults: dict[str, Any] = {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 0,
        "LoanAmount": 140,
        "Loan_Amount_Term": 360,
        "Credit_History": 1.0,
        "Property_Area": "Semiurban",
    }
    out = df.copy()
    for target, cand_list in aliases.items():
        if target in out.columns:
            continue
        matched = next((col_lookup[c] for c in cand_list if c in col_lookup), None)
        if matched:
            out[target] = out[matched]
        else:
            out[target] = defaults[target]
    return out


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    init_history_db()
    state: dict[str, Any] = {}
    state["model"], state["metrics"] = load_artifacts()

    # ---------- Multi-page Views ----------
    @app.get("/")
    def dashboard_page():
        return render_template("dashboard.html", active_page="dashboard", page_title="Executive Risk Dashboard", metrics=state["metrics"])

    @app.get("/evaluate")
    def evaluate_page():
        return render_template("evaluate.html", active_page="evaluate", page_title="Single Applicant Underwriting", metrics=state["metrics"])

    @app.get("/batch")
    def batch_page():
        return render_template("batch.html", active_page="batch", page_title="Batch Portfolio Scoring", metrics=state["metrics"])

    @app.get("/history")
    def history_page():
        return render_template("history.html", active_page="history", page_title="Application Audit Log", metrics=state["metrics"])

    @app.get("/model-insights")
    def model_insights_page():
        return render_template("model_insights.html", active_page="insights", page_title="Model Performance & Explainability", metrics=state["metrics"])

    # ---------- API Endpoints ----------
    @app.get("/api/metrics")
    def get_metrics():
        return jsonify(state["metrics"])

    @app.post("/api/retrain")
    def retrain():
        state["metrics"] = train_and_evaluate()
        with open(MODEL_PATH, "rb") as f:
            state["model"] = pickle.load(f)
        return jsonify({"retrained": True, "metrics": state["metrics"]})

    @app.get("/api/history")
    def get_history():
        status_filter = request.args.get("status", "").strip().lower()
        q = request.args.get("q", "").strip().lower()
        with sqlite3.connect(HISTORY_DB) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute("SELECT * FROM applications ORDER BY id DESC").fetchall()]

        if status_filter == "approved":
            rows = [r for r in rows if r["approved"] == 1]
        elif status_filter == "rejected":
            rows = [r for r in rows if r["approved"] == 0]
        if q:
            rows = [r for r in rows if q in r["applicant_name"].lower() or q in r["property_area"].lower()]

        total = len(rows)
        approved_cnt = sum(1 for r in rows if r["approved"] == 1)
        avg_prob = round(sum(r["probability"] for r in rows) / total, 1) if total else 0.0
        return jsonify({"records": rows, "summary": {"total": total, "approved": approved_cnt, "rejected": total - approved_cnt, "avg_probability": avg_prob}})

    @app.delete("/api/history/<int:record_id>")
    def delete_history_item(record_id: int):
        with sqlite3.connect(HISTORY_DB) as conn:
            conn.execute("DELETE FROM applications WHERE id = ?", (record_id,))
        return jsonify({"deleted": True, "id": record_id})

    @app.get("/api/export-history")
    def export_history_csv():
        with sqlite3.connect(HISTORY_DB) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute("SELECT * FROM applications ORDER BY id DESC").fetchall()]
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=loan_underwriting_log.csv"})

    @app.get("/api/sample-csv")
    def download_sample_csv():
        if SAMPLE_DATA.exists():
            df = pd.read_csv(SAMPLE_DATA).head(25)
            return Response(df.to_csv(index=False), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=sample_loan_applicants.csv"})
        return jsonify({"error": "Sample dataset unavailable."}), 404

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True) or {}
        applicant_name = str(payload.get("ApplicantName", "")).strip() or "Walk-In Applicant"
        save_history = bool(payload.get("save_history", True))
        try:
            record = {
                "Gender": str(payload.get("Gender", "Male")),
                "Married": str(payload.get("Married", "Yes")),
                "Dependents": str(payload.get("Dependents", "0")),
                "Education": str(payload.get("Education", "Graduate")),
                "Self_Employed": str(payload.get("Self_Employed", "No")),
                "ApplicantIncome": float(payload.get("ApplicantIncome", 5000)),
                "CoapplicantIncome": float(payload.get("CoapplicantIncome", 0)),
                "LoanAmount": float(payload.get("LoanAmount", 140)),
                "Loan_Amount_Term": float(payload.get("Loan_Amount_Term", 360)),
                "Credit_History": float(payload.get("Credit_History", 1.0)),
                "Property_Area": str(payload.get("Property_Area", "Semiurban")),
            }
        except (TypeError, ValueError) as exc:
            return jsonify({"error": f"Invalid numeric field: {exc}"}), 400

        if record["ApplicantIncome"] < 0 or record["LoanAmount"] <= 0:
            return jsonify({"error": "Applicant income must be >= 0 and LoanAmount > 0."}), 400

        df = engineer_features(pd.DataFrame([record]))
        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        prob = float(state["model"].predict_proba(X)[0, 1])
        approved = prob >= 0.50
        tier, notes = assess_risk_factors(record, prob)
        est_emi = round(float(df["EstimatedEMI"].iloc[0]), 2)
        prob_pct = round(prob * 100, 2)
        status_label = "Approved (Y)" if approved else "Rejected (N)"

        if save_history:
            with sqlite3.connect(HISTORY_DB) as conn:
                conn.execute(
                    """
                    INSERT INTO applications (
                        applicant_name, gender, married, dependents, education, self_employed, property_area,
                        applicant_income, coapplicant_income, loan_amount, loan_term, credit_history,
                        approved, status_label, probability, risk_tier, estimated_emi, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        applicant_name, record["Gender"], record["Married"], record["Dependents"],
                        record["Education"], record["Self_Employed"], record["Property_Area"],
                        record["ApplicantIncome"], record["CoapplicantIncome"], record["LoanAmount"],
                        record["Loan_Amount_Term"], record["Credit_History"], int(approved),
                        status_label, prob_pct, tier, est_emi, datetime.now().strftime("%Y-%m-%d %H:%M"),
                    ),
                )

        return jsonify(
            {
                "applicant_name": applicant_name,
                "approved": approved,
                "status_label": status_label,
                "approval_probability": prob_pct,
                "risk_tier": tier,
                "estimated_emi": est_emi,
                "loan_to_income_ratio": round(float(df["LoanToIncomeRatio"].iloc[0]), 2),
                "factors": notes,
            }
        )

    @app.post("/api/predict-batch")
    def predict_batch():
        if "file" not in request.files:
            return jsonify({"error": "Upload a CSV file in form field 'file'."}), 400
        file = request.files["file"]
        try:
            raw_df = read_csv_flexible(file.read())
            if raw_df.empty:
                return jsonify({"error": "Uploaded CSV has no rows."}), 400
            norm_df = normalize_batch_columns(raw_df)
            df = engineer_features(norm_df)
            X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
            probs = state["model"].predict_proba(X)[:, 1]
        except Exception as exc:
            return jsonify({"error": f"Could not score CSV: {exc}"}), 400

        results = []
        for idx, p in enumerate(probs):
            row = norm_df.iloc[idx]
            loan_id = str(raw_df.iloc[idx].get("Loan_ID") or raw_df.iloc[idx].get("Name") or f"APP-{idx+1:03d}")
            results.append(
                {
                    "loan_id": loan_id,
                    "applicant_income": float(pd.to_numeric(row.get("ApplicantIncome", 0), errors="coerce") or 0),
                    "loan_amount": float(pd.to_numeric(row.get("LoanAmount", 0), errors="coerce") or 0),
                    "credit_history": float(pd.to_numeric(row.get("Credit_History", 1), errors="coerce") or 0),
                    "predicted_status": "Approved (Y)" if p >= 0.5 else "Rejected (N)",
                    "approval_probability": round(float(p) * 100, 2),
                }
            )
        approved_cnt = sum(1 for r in results if r["predicted_status"].startswith("Approved"))
        return jsonify({"count": len(results), "approved_count": approved_cnt, "rejected_count": len(results) - approved_cnt, "predictions": results[:200]})

    return app


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5002"))
    application = create_app()
    application.run(host="127.0.0.1", port=port, debug=False)
