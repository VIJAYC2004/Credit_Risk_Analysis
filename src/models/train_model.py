from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.data.load_data import PROCESSED_DATA_DIR
from src.features.build_features import add_domain_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_processed_data() -> pd.DataFrame:
    """
    Load the cleaned credit risk dataset produced by make_dataset.py.
    Expected to contain 'loan_status' as target and the original features
    from credit_risk_dataset.csv. [file:30][web:31]
    """
    path = PROCESSED_DATA_DIR / "credit_risk_clean.csv"
    return pd.read_csv(path)


def build_preprocessor(df: pd.DataFrame, target_col: str = "loan_status"):
    """
    Build a ColumnTransformer that:
    - imputes and scales numeric features
    - imputes and one-hot encodes categorical features. [web:39][web:40]
    """
    feature_cols = [c for c in df.columns if c != target_col]

    numeric_features = df[feature_cols].select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()
    categorical_features = df[feature_cols].select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def train_and_evaluate():
    # 1. Load data and add engineered features
    df = load_processed_data()
    df = add_domain_features(df)  # uses your build_features.py [file:30][web:31]

    target_col = "loan_status"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 2. Train/test split (stratified by default status) [web:39][web:40]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 3. Preprocessor
    preprocessor = build_preprocessor(df, target_col=target_col)

    # ---------------- Logistic Regression ----------------
    log_reg = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",  # handle class imbalance. [web:42]
        n_jobs=-1,
    )

    log_reg_clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", log_reg),
        ]
    )

    log_reg_clf.fit(X_train, y_train)

    y_pred_lr = log_reg_clf.predict(X_test)
    y_proba_lr = log_reg_clf.predict_proba(X_test)[:, 1]

    print("\n=== Logistic Regression ===")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred_lr))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred_lr))
    print("ROC AUC:", roc_auc_score(y_test, y_proba_lr))  # [web:37][web:40]

    # ---------------- Random Forest ----------------
    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )

    rf_clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", rf),
        ]
    )

    rf_clf.fit(X_train, y_train)

    y_pred_rf = rf_clf.predict(X_test)
    y_proba_rf = rf_clf.predict_proba(X_test)[:, 1]

    print("\n=== Random Forest ===")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred_rf))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred_rf))
    print("ROC AUC:", roc_auc_score(y_test, y_proba_rf))  # [web:36][web:42]

    # 4. Save models
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(log_reg_clf, MODELS_DIR / "log_reg_credit_risk.joblib")
    joblib.dump(rf_clf, MODELS_DIR / "rf_credit_risk.joblib")

    # 5. Generate risk scores using the better model (here: Random Forest) [web:35][web:44]
    generate_risk_scores(X_test, y_test, y_proba_rf)


def generate_risk_scores(X_test: pd.DataFrame, y_test, y_proba: np.ndarray):
    """
    Create a table with:
    - input features
    - actual default label
    - predicted probability of default (PD)
    - numeric risk score
    - risk band (low/medium/high). [web:35][web:41]
    """
    scores = 1000 - 600 * y_proba
    risk_band = pd.cut(
        y_proba,
        bins=[0.0, 0.05, 0.2, 1.0],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )

    results = X_test.copy()
    results["actual_default"] = y_test.values
    results["pd_default"] = y_proba
    results["risk_score"] = scores
    results["risk_band"] = risk_band

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(MODELS_DIR / "applicant_risk_scores.csv", index=False)


if __name__ == "__main__":
    train_and_evaluate()
