import json
from datetime import datetime, timezone
from pathlib import Path
from src.config import AUDIT_LOG_PATH


class AuditLogger:
    def __init__(self, log_path: Path = AUDIT_LOG_PATH):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, case_id: str, state: str, actor: str, action: str, result: str, details: dict | None = None) -> dict:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "state": state,
            "actor": actor,
            "action": action,
            "result": result,
            "details": details or {},
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        return event

    def read_events(self, case_id: str | None = None) -> list[dict]:
        if not self.log_path.exists():
            return []
        events = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ev = json.loads(line)
                    if case_id is None or ev.get("case_id") == case_id:
                        events.append(ev)
        return events