"""Tests for multi-page Customer Loan Prediction platform."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

_spec = importlib.util.spec_from_file_location("loan_app", PROJECT_DIR / "app.py")
_loan_app = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_loan_app)
create_app = _loan_app.create_app
train_and_evaluate = _loan_app.train_and_evaluate


def test_training_metrics() -> None:
    metrics = train_and_evaluate()
    assert metrics["accuracy"] >= 0.78
    assert metrics["roc_auc"] >= 0.80


def test_multipage_routes_and_predict_history() -> None:
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    for route in ["/", "/evaluate", "/batch", "/history", "/model-insights"]:
        assert client.get(route).status_code == 200, f"Failed on {route}"

    good = client.post(
        "/api/predict",
        json={
            "ApplicantName": "Test Applicant",
            "Gender": "Male",
            "Married": "Yes",
            "Dependents": "1",
            "Education": "Graduate",
            "Self_Employed": "No",
            "ApplicantIncome": 7500,
            "CoapplicantIncome": 2200,
            "LoanAmount": 130,
            "Loan_Amount_Term": 360,
            "Credit_History": 1.0,
            "Property_Area": "Semiurban",
            "save_history": False,
        },
    )
    assert good.status_code == 200
    assert good.get_json()["approved"] is True

    # Batch scoring with cp1252 encoding
    csv_bytes = "Name;ApplicantIncome;LoanAmount;Credit_History\nJörg;6200;120;1\nSita;1800;400;0".encode("cp1252")
    batch_res = client.post("/api/predict-batch", data={"file": (io.BytesIO(csv_bytes), "batch.csv")}, content_type="multipart/form-data")
    assert batch_res.status_code == 200
    assert batch_res.get_json()["count"] == 2
