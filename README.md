# Credit Risk Analysis – Loan Default Prediction

## Objective
Assess the risk of loan default by analyzing customer financial and credit history and generate risk scores for applicants.

## Dataset
- Public credit risk / loan default dataset (e.g., Kaggle Credit Risk Dataset or Loan Default Prediction).
- Target column: `loan_status` (1 = default, 0 = non-default).

## Steps
1. Load and understand loan application dataset.
2. Perform data cleaning and preprocessing.
3. Feature engineering on income, credit history, and loan amount.
4. Split data into train and test sets.
5. Train classification models (Logistic Regression, Random Forest, etc.).
6. Evaluate model using confusion matrix and ROC–AUC.
7. Generate risk scores for applicants.

## Project Structure
- `data/`: Raw and processed data.
- `notebooks/`: Exploratory analysis and experiments.
- `src/`: Reusable pipeline code (data, features, models, visualization).
- `models/`: Trained model artifacts.
- `reports/`: Generated figures and reports.

## How to Run
```bash
pip install -r requirements.txt
# Run EDA
jupyter notebook notebooks/01_eda.ipynb
# Train model and generate scores
python -m src.models.train_model
