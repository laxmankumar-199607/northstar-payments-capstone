import json
from datetime import datetime, timezone
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import RAW_DATA_PATH, ARTIFACTS_DIR, RANDOM_SEED
from src.data.loader import load_and_split_data, run_eda_charts
from src.features.pipeline import build_preprocessor
from src.models.evaluate import select_best_threshold_on_val, compute_metrics
from src.models.train_dl import train_and_predict_mlp


def train_all_models(csv_path=RAW_DATA_PATH, sample_size: int | None = 150000):
    df, (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_and_split_data(csv_path, sample_size)
    run_eda_charts(df, ARTIFACTS_DIR)

    models = {
        "DummyBaseline": Pipeline([
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "LogisticRegression": Pipeline([
            ("prep", build_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_SEED)),
        ]),
        "RandomForest": Pipeline([
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", RandomForestClassifier(
                n_estimators=100, max_depth=12, class_weight="balanced_subsample",
                n_jobs=-1, random_state=RANDOM_SEED
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=120, max_depth=8, class_weight="balanced", random_state=RANDOM_SEED
            )),
        ]),
    }

    results = {}
    trained_pipelines = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        thresh = 0.50 if name == "DummyBaseline" else select_best_threshold_on_val(y_val.values, val_probs)
        test_probs = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "val_metrics": compute_metrics(y_val.values, val_probs, thresh),
            "test_metrics": compute_metrics(y_test.values, test_probs, thresh),
        }
        trained_pipelines[name] = (pipe, thresh)

    # Deep Learning Experiment (MLP on scaled features)
    dl_prep = build_preprocessor(scale_numeric=True)
    X_tr_p = dl_prep.fit_transform(X_train)
    X_va_p = dl_prep.transform(X_val)
    X_te_p = dl_prep.transform(X_test)

    _, dl_val_probs, dl_test_probs, dl_history = train_and_predict_mlp(
        X_tr_p, y_train.values, X_va_p, y_val.values, X_te_p
    )
    dl_thresh = select_best_threshold_on_val(y_val.values, dl_val_probs)
    results["PyTorch_MLP"] = {
        "val_metrics": compute_metrics(y_val.values, dl_val_probs, dl_thresh),
        "test_metrics": compute_metrics(y_test.values, dl_test_probs, dl_thresh),
        "training_history": dl_history,
    }

    # Select best traditional ML model by Validation PR-AUC
    candidates = ["LogisticRegression", "RandomForest", "HistGradientBoosting"]
    best_name = max(candidates, key=lambda m: results[m]["val_metrics"]["pr_auc"])
    best_pipe, best_thresh = trained_pipelines[best_name]

    bundle = {
        "model_name": best_name,
        "model_version": f"{best_name}-v1.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "threshold": best_thresh,
        "pipeline": best_pipe,
        "comparison": results,
    }

    model_path = ARTIFACTS_DIR / "fraud_model_bundle.joblib"
    metrics_path = ARTIFACTS_DIR / "model_comparison.json"
    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(results, indent=2))
    print(f"Saved best model ({best_name}) to {model_path}")
    return bundle


if __name__ == "__main__":
    train_all_models()