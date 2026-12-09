import pandas as pd
import pytest
from src.data.loader import generate_synthetic_paysim_fallback, validate_dataframe, load_and_split_data
from src.features.pipeline import build_preprocessor
from src.models.train_ml import train_all_models
from src.agent.tools.fraud_tools import score_transaction


def test_1_schema_validation_passes():
    df = generate_synthetic_paysim_fallback(n_rows=200)
    clean = validate_dataframe(df)
    assert len(clean) == 200
    assert set(clean["isFraud"].unique()).issubset({0, 1})


def test_2_missing_column_raises():
    df = generate_synthetic_paysim_fallback(n_rows=50).drop(columns=["amount"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataframe(df)


def test_3_target_and_simulator_flag_excluded_from_predictors():
    _, (X_train, _), (X_val, _), (X_test, _) = load_and_split_data(csv_path=None)
    for split in (X_train, X_val, X_test):
        assert "isFraud" not in split.columns
        assert "isFlaggedFraud" not in split.columns
        assert "nameOrig" not in split.columns
        assert "nameDest" not in split.columns


def test_4_split_reproducibility():
    _, (X1, y1), _, _ = load_and_split_data(csv_path=None)
    _, (X2, y2), _, _ = load_and_split_data(csv_path=None)
    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)


def test_5_preprocessor_no_test_leakage_shape():
    _, (X_train, _), _, (X_test, _) = load_and_split_data(csv_path=None)
    prep = build_preprocessor(scale_numeric=True)
    X_tr_t = prep.fit_transform(X_train)
    X_te_t = prep.transform(X_test)
    assert X_tr_t.shape[1] == X_te_t.shape[1]


def test_6_training_pipeline_and_bundle_save(tmp_path, monkeypatch):
    monkeypatch.setattr("src.models.train_ml.ARTIFACTS_DIR", tmp_path)
    bundle = train_all_models(csv_path=None, sample_size=2000)
    assert (tmp_path / "fraud_model_bundle.joblib").exists()
    assert "PyTorch_MLP" in bundle["comparison"]
    assert "DummyBaseline" in bundle["comparison"]


def test_7_scoring_tool_returns_valid_probability(tmp_path, monkeypatch):
    monkeypatch.setattr("src.models.train_ml.ARTIFACTS_DIR", tmp_path)
    train_all_models(csv_path=None, sample_size=2000)
    res = score_transaction(
        {
            "step": 100, "type": "TRANSFER", "amount": 50000.0,
            "oldbalanceOrg": 50000.0, "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
        },
        bundle_path=tmp_path / "fraud_model_bundle.joblib",
    )
    assert 0.0 <= res["model_score"] <= 1.0
    assert res["risk_level"] in {"low", "medium", "high"}