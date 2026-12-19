from __future__ import annotations

from .checker import check_answer
from .models import CheckResult, ClaimVerdict, MissingFact, OverallVerdict, Verdict

__all__ = ["check_answer", "CheckResult", "ClaimVerdict", "MissingFact", "OverallVerdict", "Verdict"]
