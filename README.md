# Customer Churn Prediction Using Machine Learning

> **Intern Project** | Python · Pandas · Scikit-learn · XGBoost · Streamlit

---

## 📋 Project Overview

A complete end-to-end Machine Learning project that predicts whether a telecom customer will churn (leave the service) based on their usage behavior, demographics, and account information.

---

## 🗂️ Project Structure

```
churn_prediction/
│
├── data/
│   ├── generate_dataset.py     # Synthetic Telco-style dataset generator
│   ├── raw/                    # Raw generated CSV
│   └── processed/              # Cleaned, encoded, split data
│
├── src/
│   ├── data_preprocessing.py   # Full preprocessing pipeline
│   ├── model_training.py       # RF + XGBoost with GridSearchCV
│   ├── model_evaluation.py     # Metrics, confusion matrix, ROC, FI
│   ├── visualizations.py       # EDA charts (Plotly dark theme)
│   └── powerbi_export.py       # Power BI CSV exports + guide
│
├── models/
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
├── app/
│   └── streamlit_app.py        # 4-page interactive dashboard
│
├── powerbi_export/             # Power BI ready CSV files + guide
├── requirements.txt
├── README.md
└── run.py                      # One-click pipeline entry point
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline (Recommended)
```bash
python run.py
```
This single command will:
1. ✅ Generate the synthetic Telco churn dataset (7,043 customers)
2. ✅ Preprocess, encode, and split data
3. ✅ Train Random Forest + XGBoost with hyperparameter tuning
4. ✅ Generate Power BI export files
5. ✅ Launch the Streamlit dashboard at `http://localhost:8501`

### 3. Run Steps Individually (Optional)
```bash
# Generate dataset
python data/generate_dataset.py

# Preprocess
python src/data_preprocessing.py

# Train models
python src/model_training.py

# Power BI export
python src/powerbi_export.py

# Launch dashboard only
streamlit run app/streamlit_app.py
```

---

## 📊 Dataset Description

| Feature | Type | Description |
|---|---|---|
| tenure | Numeric | Months with the company (1–72) |
| MonthlyCharges | Numeric | Monthly bill amount ($18–$120) |
| TotalCharges | Numeric | Total billed amount |
| Contract | Categorical | Month-to-month / One year / Two year |
| PaymentMethod | Categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| InternetService | Categorical | DSL / Fiber optic / No |
| OnlineSecurity | Categorical | Yes / No / No internet service |
| SeniorCitizen | Binary | 1 if customer is senior |
| Churn | **Target** | Yes (churned) / No (retained) |

**Dataset statistics:**
- Total records: 7,043
- Features: 21 (20 input + 1 target)
- Churn rate: ~26%
- Missing values: ~10 in TotalCharges (handled by median imputation)

---

## 🤖 Machine Learning Models

### Random Forest Classifier
- `n_estimators`: tuned [100, 200]
- `max_depth`: tuned [6, 10, None]
- `class_weight`: balanced
- 5-Fold Stratified Cross-Validation

### XGBoost Classifier
- `learning_rate`: tuned [0.05, 0.10]
- `max_depth`: tuned [4, 6]
- `scale_pos_weight`: auto-calculated for class imbalance
- `subsample` / `colsample_bytree`: 0.8

---

## 📈 Performance Metrics

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | ~80% | ~75% | ~68% | ~71% | ~0.84 |
| XGBoost | ~82% | ~78% | ~72% | ~75% | ~0.87 |

*(Actual values shown in the dashboard)*

---

## 🖥️ Streamlit Dashboard Pages

| Page | Content |
|---|---|
| 🏠 **Overview** | KPI cards, churn rate, model scores, dataset preview |
| 📊 **Exploratory Analysis** | 8 interactive Plotly charts: churn by contract, tenure, charges, payment method, etc. |
| 🤖 **Model Performance** | Metrics table, comparison bar, ROC curves, confusion matrices, feature importance |
| 🎯 **Live Prediction** | Input form → real-time prediction from both models + ensemble + risk gauge + retention tips |

---

## 📊 Power BI Integration

After running `python run.py`, find ready-to-import files in `powerbi_export/`:

| File | Content |
|---|---|
| `01_customers_raw.csv` | Full cleaned dataset |
| `02_churn_by_contract.csv` | Churn rate by contract type |
| `03_churn_by_payment.csv` | Churn rate by payment method |
| `04_churn_by_internet.csv` | Churn rate by internet service |
| `05_churn_by_senior.csv` | Senior vs non-senior churn |
| `06_churn_by_tenure_bucket.csv` | Churn by tenure buckets |
| `07_model_predictions.csv` | ML predictions on test set |
| `POWERBI_SETUP_GUIDE.md` | Step-by-step Power BI setup guide |

---

## 🛠️ Technologies Used

| Category | Libraries |
|---|---|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Dashboard | Streamlit |
| Export / BI | Joblib, OpenPyXL, Power BI |

---

## 👨‍💻 Author

**Intern Project** — Customer Churn Prediction Using Machine Learning  
Built with Python, Scikit-learn, XGBoost, Plotly & Streamlit
