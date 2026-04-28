"""
Quick script to generate sample.csv — run once, then commit the CSV.
Credit scoring dataset: 1000 rows, 15 columns, mix of num + categorical.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

age = np.random.randint(21, 70, n)
income = np.random.normal(55000, 20000, n).clip(15000, 200000).astype(int)
loan_amount = np.random.normal(12000, 8000, n).clip(1000, 50000).astype(int)
loan_term = np.random.choice([12, 24, 36, 48, 60], n)
credit_score = np.random.normal(650, 80, n).clip(300, 850).astype(int)
num_credit_lines = np.random.randint(1, 15, n)
debt_to_income = np.random.uniform(0.05, 0.65, n).round(3)
employment_years = np.random.exponential(5, n).clip(0, 30).round(1)
num_late_payments = np.random.poisson(1.2, n).clip(0, 10)
num_inquiries = np.random.poisson(2, n).clip(0, 10)
home_ownership = np.random.choice(["RENT", "OWN", "MORTGAGE", "OTHER"], n, p=[0.4, 0.2, 0.35, 0.05])
employment_status = np.random.choice(["EMPLOYED", "SELF_EMPLOYED", "UNEMPLOYED", "RETIRED"], n, p=[0.65, 0.15, 0.1, 0.1])
loan_purpose = np.random.choice(["DEBT_CONSOLIDATION", "HOME_IMPROVEMENT", "MEDICAL", "EDUCATION", "OTHER"], n, p=[0.35, 0.2, 0.15, 0.15, 0.15])
has_cosigner = np.random.choice([0, 1], n, p=[0.75, 0.25])

# generate default label — higher risk with low score, high DTI, late payments
logit = (
    -3.5
    + 0.03 * (700 - credit_score) / 100
    + 2.0 * debt_to_income
    + 0.3 * num_late_payments
    - 0.02 * employment_years
    + 0.5 * (employment_status == "UNEMPLOYED").astype(int)
    - 0.3 * has_cosigner
    + np.random.normal(0, 0.5, n)
)
prob_default = 1 / (1 + np.exp(-logit))
default = (np.random.uniform(0, 1, n) < prob_default).astype(int)

df = pd.DataFrame({
    "age": age,
    "annual_income": income,
    "loan_amount": loan_amount,
    "loan_term_months": loan_term,
    "credit_score": credit_score,
    "num_credit_lines": num_credit_lines,
    "debt_to_income_ratio": debt_to_income,
    "employment_years": employment_years,
    "num_late_payments": num_late_payments,
    "num_inquiries": num_inquiries,
    "home_ownership": home_ownership,
    "employment_status": employment_status,
    "loan_purpose": loan_purpose,
    "has_cosigner": has_cosigner,
    "default": default,
})

# sprinkle some missing values — makes it realistic
for col in ["annual_income", "employment_years", "num_inquiries", "home_ownership"]:
    mask = np.random.rand(n) < 0.04
    df.loc[mask, col] = np.nan

df.to_csv("data/sample.csv", index=False)
print(f"Generated sample.csv: {df.shape}, default rate: {df['default'].mean():.2%}")
