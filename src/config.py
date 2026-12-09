import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "PS_20174392719_1491204439457_log.csv"
EVIDENCE_STORE_PATH = DATA_DIR / "evidence_store.json"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
AUDIT_LOG_PATH = ARTIFACTS_DIR / "audit_trail.jsonl"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
# LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
# OPENAI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# OPENAI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

# Schema definitions (Excludes isFraud target and isFlaggedFraud simulator rule)
REQUIRED_RAW_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg",
    "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud"
]

FEATURE_COLUMNS = [
    "step", "type", "amount", "oldbalanceOrg",
    "newbalanceOrig", "oldbalanceDest", "newbalanceDest"
]
TARGET_COLUMN = "isFraud"