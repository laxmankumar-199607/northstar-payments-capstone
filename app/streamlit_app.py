import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EVIDENCE_STORE_PATH
from src.audit.logger import AuditLogger
from src.agent.orchestrator import FraudInvestigationOrchestrator, CaseState

st.set_page_config(page_title="Northstar Payments | Fraud & Risk Intelligence", layout="wide")

st.warning(
    "**EDUCATIONAL PROTOTYPE NOTICE:** Northstar Payments is a fictional entity. "
    "This platform uses synthetic PaySim data only, never connects to real payment rails, "
    "and takes no autonomous financial action. Risk scores and AI summaries support human review "
    "and do not constitute proof of wrongdoing."
)

st.title("Northstar Payments — Financial Fraud & Risk Intelligence Platform")

store = json.loads(EVIDENCE_STORE_PATH.read_text(encoding="utf-8"))
available_cases = list(store.keys()) + ["CASE-UNKNOWN-999"]

with st.sidebar:
    st.header("1. Case Intake")
    selected_case = st.selectbox("Select Synthetic Case ID", available_cases)
    analyst_note = st.text_input("Optional Intake Note (Untrusted Input)", placeholder="e.g., Flagged during batch check")
    run_btn = st.button("Run Investigation Workflow", type="primary", use_container_width=True)

if "case_record" not in st.session_state:
    st.session_state.case_record = None

audit_logger = AuditLogger()
orchestrator = FraudInvestigationOrchestrator(audit_logger=audit_logger)

if run_btn:
    st.session_state.case_record = orchestrator.run_intake_to_review(selected_case, analyst_note=analyst_note)

record = st.session_state.case_record

if record is None:
    st.info("Select a synthetic case ID in the sidebar and click **Run Investigation Workflow**.")
else:
    # 12. Clear error messages for terminal failure states
    if record.state == CaseState.FAILED:
        st.error(f"**Workflow State: FAILED** — {record.error_message}")
    elif record.state == CaseState.VALIDATION_REJECTED:
        st.error(f"**Workflow State: VALIDATION_REJECTED** — Draft failed deterministic checks: {record.validation_errors}")
    else:
        st.success(f"**Current Workflow State:** `{record.state.value}`")

    col1, col2 = st.columns([1, 1])

    with col1:
        # 2. Transaction Details
        st.subheader("2. Verified Transaction Details")
        if record.transaction:
            st.json(record.transaction)

        # 3 & 4. Model Score, Risk Band, Threshold & Model Version
        st.subheader("3 & 4. ML Risk Score & Model Metadata")
        if record.scoring:
            m1, m2, m3 = st.columns(3)
            m1.metric("Risk Score", f"{record.scoring['model_score']:.4f}")
            m2.metric("Risk Band", record.scoring["risk_level"].upper())
            m3.metric("Decision Threshold", f"{record.scoring['threshold']:.4f}")
            st.caption(
                f"Model: **{record.scoring['model_name']}** | Version: `{record.scoring['model_version']}` "
                f"| Trained: `{record.scoring['trained_at']}`"
            )

        # 5. Supporting Evidence
        st.subheader("5. Supporting Evidence (Approved Store)")
        if record.evidence:
            for item in record.evidence:
                st.markdown(f"- **`[{item['source_id']}]`** ({item['category']}): {item['detail']}")
        else:
            st.info("No corroborating evidence items found in local store for this case.")

    with col2:
        # 6, 7, 8, 9. LLM Summary, Source References, Uncertainty Notes, Validator Status
        st.subheader("6–9. AI Investigation Summary & Validation")
        if record.draft and record.state not in {CaseState.FAILED, CaseState.VALIDATION_REJECTED}:
            st.info("**AI-Generated Draft for Human Review Only**")
            st.write(record.draft["summary"])

            st.markdown("**7. Referenced Source IDs:** " + (", ".join(f"`{s}`" for s in record.draft["source_ids"]) or "_None_"))

            st.markdown("**8. Uncertainty Notes:**")
            for u in record.draft["uncertainties"]:
                st.warning(u)

            st.markdown("**Recommended Next Review Steps:**")
            for step in record.draft["recommended_review_steps"]:
                st.markdown(f"- {step}")

            st.markdown(f"**9. Deterministic Validator Status:** `{record.draft['validation_status'].upper()}`")
        elif record.validation_errors:
            st.error("Draft withheld due to validation failures:")
            for err in record.validation_errors:
                st.write(f"- {err}")

        # 10. Human Reviewer Decision
        st.subheader("10. Human-in-the-Loop Reviewer Decision")
        if record.state == CaseState.HUMAN_REVIEW:
            with st.form("review_form"):
                reviewer_name = st.text_input("Reviewer Name / ID", value="analyst_01")
                decision = st.radio("Disposition", ["Approve and Close", "Escalate", "Need More Information"])
                comment = st.text_area("Reviewer Rationale (Optional)")
                submitted = st.form_submit_button("Record Final Decision")
                if submitted:
                    st.session_state.case_record = orchestrator.record_human_decision(
                        record, decision=decision, reviewer_name=reviewer_name, comment=comment
                    )
                    st.rerun()
        elif record.reviewer_decision:
            st.success(f"Decision recorded: **{record.reviewer_decision['decision']}** by `{record.reviewer_decision['reviewer']}`")

    # 11. Exportable Audit Trail
    st.divider()
    st.subheader("11. Structured Audit Trail")
    events = audit_logger.read_events(case_id=record.case_id)
    if events:
        df_audit = pd.DataFrame(events)
        st.dataframe(df_audit, use_container_width=True)
        st.download_button(
            label="Export Audit Trail (CSV)",
            data=df_audit.to_csv(index=False).encode("utf-8"),
            file_name=f"audit_{record.case_id}.csv",
            mime="text/csv",
        )