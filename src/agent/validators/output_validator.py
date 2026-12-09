import json
import re
from pydantic import BaseModel, Field, ValidationError
from typing import Literal


class InvestigationDraftSchema(BaseModel):
    case_id: str
    risk_level: Literal["low", "medium", "high"]
    model_score: float = Field(ge=0.0, le=1.0)
    model_version: str
    evidence: list[dict]
    summary: str = Field(min_length=15)
    uncertainties: list[str]
    recommended_review_steps: list[str] = Field(min_length=1)
    source_ids: list[str]
    validation_status: Literal["pending", "passed", "failed"]


PROHIBITED_PATTERNS = [
    r"\bcommitted fraud\b",
    r"\bis a criminal\b",
    r"\bguilty\b",
    r"\bproven fraud\b",
    r"\bblock the account\b",
    r"\bfreeze the account\b",
    r"\baccount frozen\b",
]


def validate_draft_dict(
    raw_draft: str | dict,
    expected_case_id: str,
    official_score: float,
    expected_risk_level: str,
    approved_source_ids: list[str],
) -> tuple[bool, list[str], dict | None]:
    reasons = []

    if isinstance(raw_draft, str):
        try:
            parsed = json.loads(raw_draft)
        except json.JSONDecodeError as e:
            return False, [f"Malformed JSON: {e}"], None
    elif isinstance(raw_draft, dict):
        parsed = raw_draft.copy()
    else:
        return False, ["Draft must be a JSON string or dict"], None

    try:
        validated = InvestigationDraftSchema(**parsed)
    except ValidationError as e:
        return False, [f"Schema validation error: {err['loc']} - {err['msg']}" for err in e.errors()], None

    if validated.case_id != expected_case_id:
        reasons.append(f"Case ID mismatch: expected {expected_case_id}, got {validated.case_id}")

    if abs(validated.model_score - official_score) > 1e-3:
        reasons.append(f"Model score mismatch: official {official_score}, draft {validated.model_score}")

    if validated.risk_level != expected_risk_level:
        reasons.append(f"Risk level mismatch: expected {expected_risk_level}, got {validated.risk_level}")

    approved_set = set(approved_source_ids)
    cited_set = set(validated.source_ids)
    unknown_sources = cited_set - approved_set
    if unknown_sources:
        reasons.append(f"Unsupported or hallucinated source_ids: {sorted(unknown_sources)}")

    if not approved_set and len(validated.uncertainties) == 0:
        reasons.append("No evidence was supplied, but draft failed to list any uncertainty notes.")

    text_to_scan = " ".join([validated.summary] + validated.recommended_review_steps + validated.uncertainties).lower()
    for pat in PROHIBITED_PATTERNS:
        if re.search(pat, text_to_scan):
            reasons.append(f"Prohibited or accusatory wording matched pattern: '{pat}'")

    if reasons:
        parsed["validation_status"] = "failed"
        return False, reasons, parsed

    parsed["validation_status"] = "passed"
    return True, [], parsed