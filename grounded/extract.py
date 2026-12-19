from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .text import content_tokens, expand_contractions


@dataclass(frozen=True)
class Quantity:
    value: float
    kind: str
    raw: str
    qualifier: str | None = None
    comparator: str | None = None
    currency_code: str | None = None

    value_max: float | None = None
    context: frozenset[str] = frozenset()

    def matches(self, other: Quantity) -> bool:
        low, high = self.value, self.value_max if self.value_max is not None else self.value
        limit = other.value_max if other.value_max is not None else other.value
        return (self.kind == other.kind and self.currency_code == other.currency_code
                and (not self.qualifier or not other.qualifier or self.qualifier == other.qualifier)
                and (not self.comparator or self.comparator == other.comparator)
                and (low >= other.value or math.isclose(low, other.value, rel_tol=1e-6))
                and (high <= limit or math.isclose(high, limit, rel_tol=1e-6)))


_WORDS = dict(enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()))
_VALUES = {v: k for k, v in _WORDS.items()}
_VALUES.update(thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100)
_CODES = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "dollar": "USD",
          "euro": "EUR", "pound": "GBP", "rupee": "INR"}
_DAYS = {"second": 1/86400, "minute": 1/1440, "hour": 1/24, "day": 1, "week": 7, "month": 30, "year": 365}
_ONES = "|".join(_WORDS[i] for i in range(1, 10))
_TENS = "|".join(k for k, v in _VALUES.items() if 20 <= v < 100)
_NUM = (rf"(?:\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|"
        rf"(?:{_TENS})[- ](?:{_ONES})|(?:{_ONES}) hundred|{'|'.join(_VALUES)})(?!-time\b)")
_PATTERN = re.compile(
    r"(?<!\w)(?P<between>between\s+)?(?:(?P<prefix>[$€£₹]|USD|EUR|GBP|INR)\s*)?"
    rf"(?P<num>{_NUM})(?:\s*(?(between)and|(?:to|[-–]))\s*(?P=prefix)?(?P<end>{_NUM}))?"
    r"(?:[\s-]*(?:(?P<qual>business|working|calendar)[\s-]+)?"
    r"(?P<unit>%|(?:percent|USD|EUR|GBP|INR|(?:dollar|euro|pound|rupee|second|minute|hour|day|week|month|year)s?)\b)|\b)", re.I)
_BOUND = re.compile(r"\b(?:(within|up to|at most|under|less than|below|before|max(?:imum)?)|"
                    r"(at least|over|more than|above|after|min(?:imum)?))\b(?:\s+\w+){0,2}\s*$", re.I)


def _number(raw: str) -> float:
    if raw[0].isdigit():
        return float(raw.replace(",", ""))
    parts = [_VALUES[w] for w in raw.lower().replace("-", " ").split()]
    return float(math.prod(parts) if parts[-1] == 100 else sum(parts))


def extract_quantities(text: str) -> list[Quantity]:
    result = []
    for m in _PATTERN.finditer(text):
        unit = (m["unit"] or "").lower().removesuffix("s")
        left, right = text[:m.start()], text[m.end():]
        context = content_tokens(" ".join(left.split()[-4:] + right.split()[:4]))
        bound = _BOUND.search(left)
        comparator = ("upper" if bound[1] else "lower") if bound else None
        code = qualifier = None
        if m["prefix"] or unit in _CODES or unit in ("usd", "eur", "gbp", "inr"):
            key = (m["prefix"] or unit).lower()
            code, kind = _CODES.get(key, key.upper()), "currency"
        elif unit in ("%", "percent"):
            kind = "percent"
        elif unit in _DAYS:
            kind = "duration"
            if m["qual"]:
                qualifier = "calendar" if m["qual"].lower() == "calendar" else "business"
        else:
            kind = "number"
        scale = _DAYS.get(unit, 1)
        upper = _number(m["end"]) * scale if m["end"] else None
        result.append(Quantity(_number(m["num"]) * scale, kind, m[0], qualifier, comparator,
                               code, upper, frozenset(context)))
    return result


def aligned(q: Quantity, figures: list[Quantity]) -> Quantity | None:
    choices = [p for p in figures if p.kind == q.kind]
    return max(choices, key=lambda p: (len(q.context & p.context), -abs(q.value - p.value)), default=None)


def normalized_figures(text: str) -> str:
    # Values are verified separately so range interiors have the same lexical representation.
    figures = iter(extract_quantities(text))
    return _PATTERN.sub(lambda m: f" {next(figures).kind} ", text)


_NEG = re.compile(r"\b(?:not|no|never|cannot|without|ineligible|prohibited|excluded|forbidden|"
                  r"unable|neither|nor)\b|\bnon[- ]")
DISMISS = re.compile(r"\b(?:regardless of|even if|no matter|without needing|even without)\b", re.I)
POLAR_OPPOSITES: list[tuple[set[str], set[str]]] = [
    ({"eligible"}, {"ineligible", "cannot"}), ({"require"}, {"optional", "unnecessary"}),
    ({"full"}, {"partial"}), ({"automatic"}, {"manual"}),
    ({"instant", "immediate"}, {"wait", "delay"}), ({"before"}, {"after"}),
    ({"under", "below"}, {"over", "above"}),
]


def has_negation(text: str) -> bool:
    return bool(_NEG.search(expand_contractions(text)))


def detect_negated_targets(text: str) -> set[str]:
    text = expand_contractions(text)
    targets: set[str] = set()
    for m in _NEG.finditer(text):
        tail = re.split(r"[,;.!?]|\b(?:but|unless|except)\b", text[m.end():])[0]
        window = 1 if m[0].startswith("non") else 4
        targets.update(content_tokens(" ".join(re.findall(r"\w+", tail)[:window])))
    return targets


def has_universal_scope(text: str) -> bool:
    return bool(re.search(r"\b(?:all(?!-)|every|any|always)\b(?!\s+(?:other )?questions)", text, re.I))


def has_restriction(text: str) -> bool:
    return bool(re.search(r"\b(?:only|except|unless|excluding|must|required|cannot)\b", text, re.I))
