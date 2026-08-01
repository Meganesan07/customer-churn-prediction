"""
Customer Churn Dataset Generator
Generates a synthetic Telco-style customer churn dataset with realistic distributions.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_churn_dataset(n_customers: int = 7043, save_path: str = None) -> pd.DataFrame:
    """
    Generate a synthetic customer churn dataset mimicking Telco churn patterns.

    Args:
        n_customers: Number of customer records to generate.
        save_path: If provided, saves the CSV to this path.

    Returns:
        pd.DataFrame: Generated dataset.
    """
    n = n_customers

    # --- Demographics ---
    gender        = np.random.choice(["Male", "Female"], n)
    senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
    partner       = np.random.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents    = np.random.choice(["Yes", "No"], n, p=[0.30, 0.70])

    # --- Account Info ---
    tenure = np.random.randint(1, 73, n)   # 1–72 months

    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n, p=[0.55, 0.21, 0.24]
    )
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.59, 0.41])

    payment_method = np.random.choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    # Monthly charges — Month-to-month customers tend to pay more
    monthly_charges = np.where(
        contract == "Month-to-month",
        np.random.normal(70, 18, n),
        np.where(contract == "One year",
                 np.random.normal(55, 14, n),
                 np.random.normal(45, 12, n))
    ).clip(18, 120)

    # Total charges = tenure × monthly charges + some noise
    total_charges = (tenure * monthly_charges + np.random.normal(0, 50, n)).clip(0)
    # Introduce ~10 missing values (blank) in total_charges like real data
    missing_idx = np.random.choice(n, 10, replace=False)
    total_charges_str = total_charges.astype(str)
    total_charges_str[missing_idx] = " "

    # --- Services ---
    phone_service    = np.random.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multiple_lines   = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], n)
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]
    )

    def internet_addon(no_internet_label="No internet service", p_yes=0.40):
        return np.where(
            internet_service == "No", no_internet_label,
            np.random.choice(["Yes", "No"], n, p=[p_yes, 1 - p_yes])
        )

    online_security   = internet_addon(p_yes=0.29)
    online_backup     = internet_addon(p_yes=0.34)
    device_protection = internet_addon(p_yes=0.34)
    tech_support      = internet_addon(p_yes=0.29)
    streaming_tv      = internet_addon(p_yes=0.38)
    streaming_movies  = internet_addon(p_yes=0.39)

    # --- Churn Label (realistic ~26% churn rate) ---
    # Higher churn probability for: month-to-month, fiber optic, senior, high charges
    churn_prob = (
        0.10
        + 0.25 * (contract == "Month-to-month")
        + 0.10 * (internet_service == "Fiber optic")
        + 0.05 * (senior_citizen == 1)
        + 0.08 * (payment_method == "Electronic check")
        - 0.10 * (tenure > 36)
        - 0.05 * (online_security == "Yes")
        - 0.05 * (tech_support == "Yes")
    ).clip(0.02, 0.90)

    churn_raw = np.random.binomial(1, churn_prob)
    churn     = np.where(churn_raw == 1, "Yes", "No")

    # --- Customer IDs ---
    customer_ids = [f"CUST-{str(i+1).zfill(5)}" for i in range(n)]

    df = pd.DataFrame({
        "customerID"       : customer_ids,
        "gender"           : gender,
        "SeniorCitizen"    : senior_citizen,
        "Partner"          : partner,
        "Dependents"       : dependents,
        "tenure"           : tenure,
        "PhoneService"     : phone_service,
        "MultipleLines"    : multiple_lines,
        "InternetService"  : internet_service,
        "OnlineSecurity"   : online_security,
        "OnlineBackup"     : online_backup,
        "DeviceProtection" : device_protection,
        "TechSupport"      : tech_support,
        "StreamingTV"      : streaming_tv,
        "StreamingMovies"  : streaming_movies,
        "Contract"         : contract,
        "PaperlessBilling" : paperless_billing,
        "PaymentMethod"    : payment_method,
        "MonthlyCharges"   : monthly_charges.round(2),
        "TotalCharges"     : total_charges_str,
        "Churn"            : churn,
    })

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"[OK] Dataset saved -> {save_path}")
        print(f"     Rows: {len(df):,} | Churn rate: {(df['Churn']=='Yes').mean():.1%}")

    return df


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "raw", "telco_churn.csv")
    generate_churn_dataset(save_path=out)
