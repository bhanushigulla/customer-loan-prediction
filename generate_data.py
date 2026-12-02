"""Generate a realistic historical loan applicant dataset with realistic missing values."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loan_applicants.csv"


def generate_loan_dataset(n_samples: int = 650, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    genders = rng.choice(["Male", "Female"], size=n_samples, p=[0.78, 0.22])
    married = rng.choice(["Yes", "No"], size=n_samples, p=[0.65, 0.35])
    dependents = rng.choice(["0", "1", "2", "3+"], size=n_samples, p=[0.56, 0.18, 0.17, 0.09])
    education = rng.choice(["Graduate", "Not Graduate"], size=n_samples, p=[0.77, 0.23])
    self_employed = rng.choice(["No", "Yes"], size=n_samples, p=[0.84, 0.16])
    property_area = rng.choice(["Urban", "Semiurban", "Rural"], size=n_samples, p=[0.34, 0.38, 0.28])

    applicant_income = np.round(rng.lognormal(mean=8.45, sigma=0.52, size=n_samples), 0)
    has_coapplicant = rng.random(n_samples) < 0.56
    coapplicant_income = np.where(
        has_coapplicant,
        np.round(rng.lognormal(mean=7.65, sigma=0.48, size=n_samples), 0),
        0.0,
    )

    total_income = applicant_income + coapplicant_income
    # Loan amount in thousands
    loan_amount = np.round(np.clip((total_income / 1000.0) * rng.uniform(14, 34, n_samples), 35, 650), 0)
    loan_term = rng.choice([120, 180, 240, 300, 360, 480], size=n_samples, p=[0.03, 0.08, 0.05, 0.06, 0.75, 0.03])
    credit_history = rng.choice([1.0, 0.0], size=n_samples, p=[0.84, 0.16])

    # Underlying realistic risk score for supervised label generation
    income_ratio = loan_amount * 1000.0 / (total_income * 12.0 + 1.0)
    logit = (
        -1.35
        + 2.65 * credit_history
        + 0.48 * (education == "Graduate").astype(float)
        + 0.42 * (married == "Yes").astype(float)
        + 0.55 * (property_area == "Semiurban").astype(float)
        + 0.22 * (property_area == "Urban").astype(float)
        - 0.22 * (self_employed == "Yes").astype(float)
        - 0.55 * income_ratio
        + 0.28 * np.log1p(total_income / 5000.0)
        + rng.normal(0, 0.95, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    loan_status = np.where(prob >= 0.62, "Y", "N")

    df = pd.DataFrame(
        {
            "Loan_ID": [f"LP{1000 + i}" for i in range(n_samples)],
            "Gender": genders,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income.astype(int),
            "CoapplicantIncome": coapplicant_income.astype(int),
            "LoanAmount": loan_amount.astype(float),
            "Loan_Amount_Term": loan_term.astype(float),
            "Credit_History": credit_history,
            "Property_Area": property_area,
            "Loan_Status": loan_status,
        }
    )

    # Inject realistic missing values for preprocessing pipeline demonstration
    for col, rate in [("Credit_History", 0.06), ("LoanAmount", 0.04), ("Self_Employed", 0.05), ("Dependents", 0.03), ("Gender", 0.02)]:
        mask = rng.random(n_samples) < rate
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_loan_dataset()
    dataset.to_csv(DATA_PATH, index=False)
    print(f"Generated {len(dataset)} records at {DATA_PATH}")
