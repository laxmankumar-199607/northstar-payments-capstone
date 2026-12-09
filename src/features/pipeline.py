import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


class PaySimFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic, leak-free domain feature engineering for PaySim transactions."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["orig_balance_diff"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
        df["dest_balance_diff"] = df["newbalanceDest"] - df["oldbalanceDest"]
        df["amount_to_oldbalance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1.0)
        df["is_zero_after_orig"] = ((df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)).astype(int)
        df["hour_of_day"] = df["step"] % 24
        return df


NUMERIC_FEATURES = [
    "step", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "orig_balance_diff", "dest_balance_diff",
    "amount_to_oldbalance_ratio", "is_zero_after_orig", "hour_of_day"
]
CATEGORICAL_FEATURES = ["type"]


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Builds a scikit-learn preprocessing pipeline. Scaling is enabled for LR/MLP and optional for trees."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("feature_engineering", PaySimFeatureEngineer()),
        ("preprocessor", column_transformer),
    ])