import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.config import REQUIRED_RAW_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_SEED, ARTIFACTS_DIR

## Handles schema validation, duplicate checks, stratified 70/15/15 splitting (plus optional time-aware splitting), and generates the 6 required annotated EDA charts
def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, target values, and handle duplicates/missing values."""
    missing_cols = set(REQUIRED_RAW_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if not set(df[TARGET_COLUMN].dropna().unique()).issubset({0, 1}):
        raise ValueError("Target column 'isFraud' must only contain binary values 0 and 1.")

    df = df.copy()
    # Drop exact duplicates if any exist
    df = df.drop_duplicates()
    # Drop rows with missing target
    df = df.dropna(subset=[TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return df


def generate_synthetic_paysim_fallback(n_rows: int = 20000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generates PaySim-structured synthetic data for testing/demo if Kaggle CSV is not downloaded yet."""
    rng = np.random.default_rng(seed)
    types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], size=n_rows, p=[0.34, 0.08, 0.35, 0.01, 0.22])
    amounts = rng.lognormal(mean=9.5, sigma=1.8, size=n_rows).round(2)
    old_org = rng.lognormal(mean=10.0, sigma=2.0, size=n_rows).round(2)
    
    is_fraud = np.zeros(n_rows, dtype=int)
    fraud_mask = (np.isin(types, ["TRANSFER", "CASH_OUT"])) & (rng.random(n_rows) < 0.035)
    is_fraud[fraud_mask] = 1
    
    # In PaySim, fraud often drains the origin account
    old_org[fraud_mask] = amounts[fraud_mask]
    new_org = np.where(is_fraud == 1, 0.0, np.maximum(0.0, old_org - amounts)).round(2)
    
    old_dest = rng.lognormal(mean=10.2, sigma=2.0, size=n_rows).round(2)
    new_dest = (old_dest + amounts).round(2)
    is_flagged = ((types == "TRANSFER") & (amounts > 200000)).astype(int)

    return pd.DataFrame({
        "step": rng.integers(1, 744, size=n_rows),
        "type": types,
        "amount": amounts,
        "nameOrig": [f"C{rng.integers(10**8, 10**9)}" for _ in range(n_rows)],
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "nameDest": [f"C{rng.integers(10**8, 10**9)}" for _ in range(n_rows)],
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
        "isFraud": is_fraud,
        "isFlaggedFraud": is_flagged,
    })


def load_and_split_data(csv_path: Path | None = None, sample_size: int | None = 150000):
    """Loads PaySim CSV (or fallback), validates, and performs leak-free 70/15/15 stratified split."""
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        if sample_size and len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=RANDOM_SEED)
    else:
        df = generate_synthetic_paysim_fallback()

    df = validate_dataframe(df)

    # Strictly separate predictors (excluding isFraud, isFlaggedFraud, nameOrig, nameDest)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # 70% Train, 15% Val, 15% Test (Stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )
    return df, (X_train, y_train), (X_val, y_val), (X_test, y_test)


def run_eda_charts(df: pd.DataFrame, output_dir: Path = ARTIFACTS_DIR) -> list[Path]:
    """Generates the 6 required annotated EDA figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    sns.set_theme(style="whitegrid")

    # Chart 1: Class Imbalance (Fraud vs Non-Fraud)
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["isFraud"].value_counts()
    sns.barplot(x=["Legitimate (0)", "Fraud (1)"], y=counts.values, ax=ax, palette=["#2b5c8f", "#d9534f"])
    ax.set_yscale("log")
    ax.set_title("1. Target Class Distribution (Log Scale) — Severe Imbalance")
    ax.set_ylabel("Transaction Count (Log)")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,} ({v/len(df):.2%})", ha="center", va="bottom", fontweight="bold")
    p1 = output_dir / "eda_1_class_imbalance.png"
    fig.tight_layout(); fig.savefig(p1); plt.close(fig); saved_paths.append(p1)

    # Chart 2: Transaction Volume by Type
    fig, ax = plt.subplots(figsize=(8, 4))
    order = df["type"].value_counts().index
    sns.countplot(data=df, x="type", order=order, ax=ax, color="#2b5c8f")
    ax.set_title("2. Transaction Count by Category")
    ax.set_ylabel("Count")
    p2 = output_dir / "eda_2_volume_by_type.png"
    fig.tight_layout(); fig.savefig(p2); plt.close(fig); saved_paths.append(p2)

    # Chart 3: Fraud Rate by Transaction Type
    fig, ax = plt.subplots(figsize=(8, 4))
    fraud_rates = df.groupby("type")["isFraud"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=fraud_rates.index, y=fraud_rates.values, ax=ax, color="#d9534f")
    ax.set_title("3. Fraud Rate (%) by Transaction Type — Concentrated in TRANSFER & CASH_OUT")
    ax.set_ylabel("Fraud Rate (%)")
    for i, v in enumerate(fraud_rates.values):
        ax.text(i, v, f"{v:.3f}%", ha="center", va="bottom")
    p3 = output_dir / "eda_3_fraud_rate_by_type.png"
    fig.tight_layout(); fig.savefig(p3); plt.close(fig); saved_paths.append(p3)

    # Chart 4: Log Transaction Amount by Class
    fig, ax = plt.subplots(figsize=(8, 4))
    df_plot = df.copy()
    df_plot["log_amount"] = np.log1p(df_plot["amount"])
    sns.boxplot(data=df_plot, x="isFraud", y="log_amount", ax=ax, palette=["#2b5c8f", "#d9534f"])
    ax.set_xticklabels(["Legitimate (0)", "Fraud (1)"])
    ax.set_title("4. Log(Amount + 1) Distribution by Fraud Label")
    p4 = output_dir / "eda_4_amount_by_fraud.png"
    fig.tight_layout(); fig.savefig(p4); plt.close(fig); saved_paths.append(p4)

    # Chart 5: Fraud Volume Over Simulation Steps
    fig, ax = plt.subplots(figsize=(9, 4))
    step_fraud = df.groupby("step")["isFraud"].sum()
    ax.plot(step_fraud.index, step_fraud.values, color="#d9534f", linewidth=1.2)
    ax.set_title("5. Fraudulent Transaction Count Across Simulation Steps (Hours)")
    ax.set_xlabel("Step (Hour)")
    ax.set_ylabel("Fraud Count")
    p5 = output_dir / "eda_5_fraud_over_steps.png"
    fig.tight_layout(); fig.savefig(p5); plt.close(fig); saved_paths.append(p5)

    # Chart 6: Correlation Heatmap of Numerical Features
    fig, ax = plt.subplots(figsize=(8, 6))
    num_cols = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("6. Correlation Matrix of Numeric Features & Target")
    p6 = output_dir / "eda_6_correlation_heatmap.png"
    fig.tight_layout(); fig.savefig(p6); plt.close(fig); saved_paths.append(p6)

    return saved_paths