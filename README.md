# Northstar Payments — AI-Powered Financial Fraud & Risk Intelligence Platform

**Educational Prototype Notice:** This software is an educational decision-support prototype built on synthetic mobile-money transaction data (PaySim). It is **not** intended for autonomous financial blocking, live customer surveillance, or production compliance adjudication. Every investigation draft requires human-in-the-loop review before any operational disposition is recorded.


**Project Overview & Architecture Summary:**

Briefly explain how the 4 parts work together: ML/Deep Learning risk scoring, exact evidence retrieval, Gemini JSON drafting, and deterministic validation with human review.

**Folder & File Structure:**

Show a clean directory tree (app/, src/, data/, artifacts/, tests/, reports/, presentation/) so a reviewer knows where everything lives.

**Prerequisites & Environment Setup:**

Mention the Python version (3.10+), virtual environment creation/activation commands (python -m venv .venv), and pip install -r requirements.txt.

**Environment Variables (.env):**

List LLM_PROVIDER, GEMINI_API_KEY, GEMINI_MODEL, and RANDOM_SEED, noting that leaving the key blank safely falls back to MockLLMClient for offline testing.

**Dataset Download & Placement Instructions:**

Explain where to download the Kaggle PaySim CSV (ealaxi/paysim1), the exact path where it must be placed (data/raw/PS_20174392719_1491204439457_log.csv), and link to data/README.md.

**Exact Execution Commands:**

Training & EDA: python -m src.models.train_ml

Testing: python -m pytest -v

Web App: python -m streamlit run app/streamlit_app.py

**Demo Cases Guide:**

List the built-in test cases (CASE-1001, CASE-1002, CASE-1003, CASE-UNKNOWN-999) and what scenario each demonstrates in the Streamlit app.

**Known Limitations & Safety Guardrails:**

Note synthetic data limits, excluded account IDs (nameOrig, nameDest), static local evidence store, and the mandatory human-in-the-loop rule.

## Repository Structure

```text
capstone-project-1/
├── app/
│   └── streamlit_app.py              # Human-in-the-loop investigator workbench
├── artifacts/                        # Saved model bundles, comparison JSON, and EDA PNGs
├── data/
│   ├── raw/                          # Place Kaggle PaySim CSV here (gitignored)
│   └── evidence_store.json           # Approved synthetic case evidence records
├── presentation/                     # Slide deck and demo video artifacts
├── reports/                          # Technical report, test evidence, contribution statement
├── src/
│   ├── agent/
│   │   ├── orchestrator.py           # Bounded workflow state machine & retry loop
│   │   ├── llm_client.py             # GeminiLLMClient (google-genai) & MockLLMClient
│   │   ├── tools/
│   │   │   └── fraud_tools.py        # Callable ML scoring, evidence, validation & audit tools
│   │   └── validators/
│   │       └── output_validator.py   # Independent deterministic Pydantic & rule validator
│   ├── audit/
│   │   └── logger.py                 # Append-only JSONL audit trail & CSV export
│   ├── data/
│   │   └── loader.py                 # Schema validation, stratified split & 6 EDA charts
│   ├── features/
│   │   └── pipeline.py               # Leak-free ColumnTransformer & domain feature engineering
│   ├── models/
│   │   ├── train_ml.py               # Traditional ML & PyTorch MLP training + threshold tuning
│   │   └── evaluate.py               # Imbalance-aware metrics (PR-AUC, ROC-AUC, F1, CM)
│   └── config.py                     # Central paths, seeds, state definitions & env loading
├── tests/
│   └── test_suite.py                 # 16 deterministic offline unit & integration tests
├── .env.example                      # Template for environment variables
├── .gitignore                        # Excludes .env, raw CSVs, caches, and runtime logs
├── requirements.txt                  # Python dependencies
└── README.md                         # Project setup and execution guide