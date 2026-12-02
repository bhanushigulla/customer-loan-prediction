# Customer Loan Prediction Analysis (Logistic Regression)

Supervised machine learning classification system to evaluate customer loan applications and estimate approval probability.

## Features
- **Logistic Regression Pipeline** (`scikit-learn`) with median/mode imputation, `StandardScaler`, and `OneHotEncoder`
- **Engineered Financial Ratios**: Total Income, Loan-to-Annual-Income Ratio, Estimated Monthly Principal, and Log-Scaled Amounts
- **Diagnostic Charts**: Confusion Matrix, ROC Curve, and Logistic Regression Feature Coefficients
- **Interactive Web App** on **Port `5002`** supporting single-applicant evaluation & batch CSV scoring
- **Jupyter Notebook** (`notebooks/Customer_Loan_Prediction.ipynb`)

## Run
```bash
python train_model.py
python app.py
# Open http://127.0.0.1:5002
```
