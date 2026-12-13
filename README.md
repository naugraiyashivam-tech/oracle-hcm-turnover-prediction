# Oracle HCM Employee Turnover & Reason Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green)
![Domain](https://img.shields.io/badge/Domain-Oracle%20HCM%20%7C%20People%20Analytics-red)

An end-to-end machine learning pipeline built on **Oracle HCM** workforce data to predict **employee attrition risk** and classify **likely termination reasons**. By identifying employees prone to leaving before they resign, HR and delivery leaders can proactively retain critical talent and **optimize bench strength** to avoid project staffing gaps and reactive hiring costs.

## Business Impact & Use Case
* **Proactive Retention:** Flags at-risk employees early, enabling HR business partners and managers to intervene with compensation adjustments, role rotations, or career-pathing discussions.
* **Bench Strength Optimization:** Forecasting *who* is likely to leave—and *why*—helps workforce planning teams right-size the bench, prioritize cross-skilling, and trigger proactive backfills only where genuine attrition risk exists.
* **Multi-Class Reason Classification:** Moves beyond binary "stay vs. leave" models by predicting specific `TERMINATION_STATUS` categories (filtering out rare classes with fewer than 6 samples for statistical stability).

## Feature Engineering
* **Tenure & Age (`TENURE_MONTHS`, `AGE_MONTHS`):** Derived relative to `TERMINATION_DATE` (for exited employees) or a fixed snapshot `reference_date` (for active employees).
* **Job Mobility (`CHANGE_FREQUENCY`):** Composite count summing `ASSIGNMENT_CHANGE`, `JOB_CHANGE`, and `MANAGER_CHANGE`.
* **Compensation (`COMPA-RATIO`):** Imputed with median values to handle missing salary ratios robustly.
* **Performance (`PERFORMANCE_BAND`):** Ordinally encoded across `Unknown < Below < Average < Top`.
* **Categorical Encoding:** One-hot encoding (with `drop_first=True`) applied to remaining HR attributes, while stripping PII (`PERSON_NUMBER`, `NAME`, `MANAGER_NAME`).

## Modeling Pipeline
1. **Class Imbalance Handling:** Applies **SMOTE** to balance minority termination classes.
2. **Stratified Split & Scaling:** 70/30 stratified train-test split followed by `StandardScaler` normalization.
3. **Model Benchmarking:** Compares Logistic Regression, Random Forest, Gradient Boosting, and XGBoost.
4. **Evaluation & Selection:** Plots One-vs-Rest ROC/AUC curves and automatically selects the best performer by **Weighted F1 Score**.
5. **Artifact Serialization:** Persists the winning model, exact feature schema, and label encoder (`.pkl`) in `models/`.

## Quick Start
```bash
git clone [https://github.com/naugraiyashivam-tech/oracle-hcm-turnover-prediction.git](https://github.com/naugraiyashivam-tech/oracle-hcm-turnover-prediction.git)
cd oracle-hcm-turnover-prediction
pip install -r requirements.txt
# Place your anonymized CSV at: data/ML_TRAINING_DATA_FOR_REASON_Filled.csv
python src/train.py