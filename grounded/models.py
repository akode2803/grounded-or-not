from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    OFF_TOPIC = "OFF_TOPIC"


class OverallVerdict(str, Enum):
    GROUNDED = "GROUNDED"
    PARTIALLY_GROUNDED = "PARTIALLY_GROUNDED"
    UNGROUNDED = "UNGROUNDED"
    CONTRADICTED = "CONTRADICTED"
    OFF_TOPIC = "OFF_TOPIC"


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    verdict: Verdict
    confidence: float
    evidence: list[str]
    evidence_indices: list[int]
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "confidence", round(max(0.0, min(1.0, self.confidence)), 2))


@dataclass(frozen=True)
class MissingFact:
    fact: str
    source: str
    source_index: int | None
    reason: str


@dataclass(frozen=True)
class CheckResult:
    overall_verdict: OverallVerdict
    claims: list[ClaimVerdict]
    missing_required_facts: list[MissingFact]
    summary: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "overall_verdict": self.overall_verdict.value,
            "claims": [dict(asdict(c), verdict=c.verdict.value) for c in self.claims],
            "missing_required_facts": [asdict(f) for f in self.missing_required_facts],
            "summary": self.summary.copy(),
        }
