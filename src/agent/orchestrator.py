from enum import Enum
from dataclasses import dataclass, field
from pathlib import Path
from src.audit.logger import AuditLogger
from src.agent.llm_client import BaseLLMClient, get_llm_client
from src.agent.tools.fraud_tools import (
    MODEL_BUNDLE_PATH,
    EVIDENCE_STORE_PATH,
    score_transaction,
    retrieve_case_evidence,
    validate_investigation_json,
    write_audit_event,
)


class CaseState(str, Enum):
    RECEIVED = "RECEIVED"
    SCORED = "SCORED"
    EVIDENCE_READY = "EVIDENCE_READY"
    DRAFTED = "DRAFTED"
    VALIDATED = "VALIDATED"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    CLOSED = "CLOSED"
    ESCALATED = "ESCALATED"
    NEEDS_MORE_INFORMATION = "NEEDS_MORE_INFORMATION"
    FAILED = "FAILED"
    VALIDATION_REJECTED = "VALIDATION_REJECTED"


ALLOWED_TRANSITIONS: dict[CaseState, set[CaseState]] = {
    CaseState.RECEIVED: {CaseState.SCORED, CaseState.FAILED},
    CaseState.SCORED: {CaseState.EVIDENCE_READY, CaseState.FAILED},
    CaseState.EVIDENCE_READY: {CaseState.DRAFTED, CaseState.FAILED},
    CaseState.DRAFTED: {CaseState.VALIDATED, CaseState.VALIDATION_REJECTED, CaseState.FAILED},
    CaseState.VALIDATED: {CaseState.HUMAN_REVIEW, CaseState.FAILED},
    CaseState.HUMAN_REVIEW: {
        CaseState.CLOSED,
        CaseState.ESCALATED,
        CaseState.NEEDS_MORE_INFORMATION,
    },
    CaseState.CLOSED: set(),
    CaseState.ESCALATED: set(),
    CaseState.NEEDS_MORE_INFORMATION: set(),
    CaseState.FAILED: set(),
    CaseState.VALIDATION_REJECTED: set(),
}


class InvalidStateTransitionError(Exception):
    pass


@dataclass
class CaseRecord:
    case_id: str
    state: CaseState = CaseState.RECEIVED
    transaction: dict = field(default_factory=dict)
    scoring: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    draft: dict | None = None
    validation_errors: list[str] = field(default_factory=list)
    error_message: str | None = None
    reviewer_decision: dict | None = None
    completed_steps: set[str] = field(default_factory=set)


class FraudInvestigationOrchestrator:
    def __init__(
        self,
        llm_client: BaseLLMClient | None = None,
        audit_logger: AuditLogger | None = None,
        bundle_path: Path = MODEL_BUNDLE_PATH,
        store_path: Path = EVIDENCE_STORE_PATH,
        max_retries: int = 2,
    ):
        self.llm = llm_client or get_llm_client()
        self.audit = audit_logger or AuditLogger()
        self.bundle_path = bundle_path
        self.store_path = store_path
        self.max_retries = max_retries

    def transition(self, record: CaseRecord, target_state: CaseState, actor: str, action: str, details: dict | None = None):
        if target_state not in ALLOWED_TRANSITIONS[record.state]:
            raise InvalidStateTransitionError(
                f"Illegal transition from {record.state.value} to {target_state.value}"
            )
        record.state = target_state
        write_audit_event(
            self.audit,
            case_id=record.case_id,
            state=record.state.value,
            actor=actor,
            action=action,
            result="ok",
            details=details,
        )

    def run_intake_to_review(self, case_id: str, analyst_note: str = "") -> CaseRecord:
        record = CaseRecord(case_id=case_id)
        write_audit_event(self.audit, case_id, record.state.value, "orchestrator", "intake_received", "ok")

        # 1. Retrieve case & approved evidence (idempotent step)
        try:
            case_data = retrieve_case_evidence(case_id, store_path=self.store_path)
            record.transaction = case_data["transaction"]
            record.evidence = case_data["evidence"]
        except Exception as exc:
            record.error_message = f"Intake/Evidence retrieval failed: {exc}"
            self.transition(record, CaseState.FAILED, "tool:retrieve_case_evidence", "retrieve_failed", {"error": str(exc)})
            return record

        # 2. Score transaction with saved ML pipeline
        try:
            record.scoring = score_transaction(record.transaction, bundle_path=self.bundle_path)
            record.completed_steps.add(f"{case_id}:SCORED")
            self.transition(record, CaseState.SCORED, "tool:score_transaction", "transaction_scored", record.scoring)
        except Exception as exc:
            record.error_message = f"ML scoring failed: {exc}"
            self.transition(record, CaseState.FAILED, "tool:score_transaction", "scoring_failed", {"error": str(exc)})
            return record

        # 3. Attach evidence state
        self.transition(
            record,
            CaseState.EVIDENCE_READY,
            "tool:retrieve_case_evidence",
            "evidence_attached",
            {"evidence_count": len(record.evidence)},
        )

        # 4. Bounded LLM drafting + deterministic validation loop
        approved_ids = [e["source_id"] for e in record.evidence]
        llm_context = {
            "case_id": case_id,
            "verified_transaction": record.transaction,
            "model_score": record.scoring["model_score"],
            "threshold": record.scoring["threshold"],
            "risk_level": record.scoring["risk_level"],
            "model_version": record.scoring["model_version"],
            "approved_evidence": record.evidence,
            "untrusted_analyst_note": analyst_note,
        }

        feedback: list[str] | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                raw_output = self.llm.generate_draft(llm_context, feedback=feedback)
            except Exception as exc:
                record.error_message = f"LLM invocation failed on attempt {attempt}: {exc}"
                if attempt == self.max_retries:
                    self.transition(record, CaseState.FAILED, "llm_client", "llm_error", {"error": str(exc)})
                    return record
                continue

            if record.state == CaseState.EVIDENCE_READY:
                self.transition(record, CaseState.DRAFTED, "llm_client", "draft_generated", {"attempt": attempt})

            passed, errors, parsed = validate_investigation_json(
                raw_draft=raw_output,
                expected_case_id=case_id,
                official_score=record.scoring["model_score"],
                expected_risk_level=record.scoring["risk_level"],
                approved_source_ids=approved_ids,
            )
            record.draft = parsed
            record.validation_errors = errors

            if passed:
                self.transition(record, CaseState.VALIDATED, "tool:validate_investigation_json", "validation_passed", {"attempt": attempt})
                self.transition(record, CaseState.HUMAN_REVIEW, "orchestrator", "queued_for_human_review")
                return record

            feedback = errors
            write_audit_event(
                self.audit,
                case_id,
                record.state.value,
                "tool:validate_investigation_json",
                "validation_retry",
                "rejected",
                {"attempt": attempt, "errors": errors},
            )

        self.transition(
            record,
            CaseState.VALIDATION_REJECTED,
            "tool:validate_investigation_json",
            "validation_exhausted",
            {"errors": record.validation_errors},
        )
        return record

    def record_human_decision(self, record: CaseRecord, decision: str, reviewer_name: str, comment: str = "") -> CaseRecord:
        decision_map = {
            "Approve and Close": CaseState.CLOSED,
            "Escalate": CaseState.ESCALATED,
            "Need More Information": CaseState.NEEDS_MORE_INFORMATION,
        }
        if decision not in decision_map:
            raise ValueError(f"Invalid human decision: {decision}")

        target_state = decision_map[decision]
        record.reviewer_decision = {
            "decision": decision,
            "reviewer": reviewer_name,
            "comment": comment,
        }
        self.transition(
            record,
            target_state,
            f"human:{reviewer_name}",
            "human_review_recorded",
            record.reviewer_decision,
        )
        return record