from __future__ import annotations

from dataclasses import asdict, dataclass

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}
CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass
class Finding:
    rule: str
    severity: str
    path: str
    line: int
    title: str
    evidence: str
    fix: str
    confidence: str = "high"
    trace: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
