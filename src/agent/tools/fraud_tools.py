import json
from pathlib import Path
import joblib
import pandas as pd
from src.config import ARTIFACTS_DIR, EVIDENCE_STORE_PATH, FEATURE_COLUMNS
from src.audit.logger import AuditLogger
from src.agent.validators.output_validator import validate_draft_dict

MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "fraud_model_bundle.joblib"


def score_transaction(transaction: dict, bundle_path: Path = MODEL_BUNDLE_PATH) -> dict:
    """Callable Tool 1: Loads saved ML pipeline and scores a validated transaction."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Trained model bundle not found at {bundle_path}. Run training first.")

    missing = set(FEATURE_COLUMNS) - set(transaction.keys())
    if missing:
        raise ValueError(f"Transaction missing required features: {missing}")

    bundle = joblib.load(bundle_path)
    pipeline = bundle["pipeline"]
    threshold = float(bundle["threshold"])

    row_df = pd.DataFrame([{k: transaction[k] for k in FEATURE_COLUMNS}])
    score = round(float(pipeline.predict_proba(row_df)[:, 1][0]), 4)

    if score >= max(threshold, 0.75):
        risk_level = "high"
    elif score >= threshold * 0.6:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "model_score": score,
        "threshold": threshold,
        "risk_level": risk_level,
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
        "trained_at": bundle["trained_at"],
    }


def retrieve_case_evidence(case_id: str, store_path: Path = EVIDENCE_STORE_PATH) -> dict:
    """Callable Tool 2: Retrieves approved synthetic evidence items from local store."""
    if not store_path.exists():
        raise FileNotFoundError(f"Evidence store missing at {store_path}")

    store = json.loads(store_path.read_text(encoding="utf-8"))
    if case_id not in store:
        raise KeyError(f"Unknown synthetic case_id: {case_id}")

    record = store[case_id]
    return {
        "case_id": case_id,
        "transaction": record["transaction"],
        "evidence": record.get("evidence", []),
    }


def validate_investigation_json(
    raw_draft: str | dict,
    expected_case_id: str,
    official_score: float,
    expected_risk_level: str,
    approved_source_ids: list[str],
) -> tuple[bool, list[str], dict | None]:
    """Callable Tool 3: Deterministic independent validation of the LLM draft."""
    return validate_draft_dict(
        raw_draft=raw_draft,
        expected_case_id=expected_case_id,
        official_score=official_score,
        expected_risk_level=expected_risk_level,
        approved_source_ids=approved_source_ids,
    )


def write_audit_event(
    logger: AuditLogger, case_id: str, state: str, actor: str, action: str, result: str, details: dict | None = None
) -> dict:
    """Callable Tool 4: Appends structured audit event."""
    return logger.log(case_id=case_id, state=state, actor=actor, action=action, result=result, details=details)