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

    def matches(self, other: Quantity) -> bool:
        return (self.kind == other.kind and self.currency_code == other.currency_code
                and math.isclose(self.value, other.value, rel_tol=1e-6)
                and compatible(self.qualifier, other.qualifier)
                and compatible(self.comparator, other.comparator))


def compatible(left: str | None, right: str | None) -> bool:
    return not left or not right or left == right


_WORDS = dict(enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()))
_VALUES = {v: k for k, v in _WORDS.items()}
_VALUES.update(thirty=30, forty=40, fifty=50, sixty=60, ninety=90, hundred=100)
_CODES = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "dollar": "USD",
          "euro": "EUR", "pound": "GBP", "rupee": "INR"}
_DAYS = {"hour": 1/24, "day": 1, "week": 7, "month": 30, "year": 365}
_PATTERN = re.compile(
    r"(?<!\w)(?:(?P<prefix>[$€£₹]|USD|EUR|GBP|INR)\s*)?"
    rf"(?P<num>\d+(?:\.\d+)?|one hundred|{'|'.join(_VALUES)})"
    r"(?:[\s-]*(?:(?P<qual>business|working|calendar)[\s-]+)?"
    r"(?P<unit>%|(?:percent|USD|EUR|GBP|INR|(?:dollar|euro|pound|rupee|hour|day|week|month|year)s?)\b)|\b)", re.I)
_BOUND = re.compile(r"\b(?:(within|up to|at most|under|less than|below|before|max(?:imum)?)|"
                    r"(at least|over|more than|above|after|min(?:imum)?))\b(?:\s+\w+){0,2}\s*$", re.I)


def extract_quantities(text: str) -> list[Quantity]:
    result = []
    matches = list(_PATTERN.finditer(text))
    for i, m in enumerate(matches):
        number = m["num"].lower()
        value = float(number) if number[0].isdigit() else float(_VALUES.get(number, 100))
        # In "5 to 7 business days" both endpoints inherit the trailing unit.
        suffix = m
        if not m["unit"] and not m["prefix"] and i + 1 < len(matches):
            following = matches[i + 1]
            if text[m.end():following.start()].strip() in {"to", "-", "–"} and following["unit"]:
                suffix = following
        unit = (suffix["unit"] or "").lower().removesuffix("s")
        bound = _BOUND.search(text[:m.start()])
        comparator = ("upper" if bound[1] else "lower") if bound else None
        code = qualifier = None
        if m["prefix"] or unit in _CODES or unit in ("usd", "eur", "gbp", "inr"):
            key = (m["prefix"] or unit).lower()
            code, kind = _CODES.get(key, key.upper()), "currency"
        elif unit in ("%", "percent"):
            kind = "percent"
        elif unit in _DAYS:
            kind = "duration"
            value *= _DAYS[unit]
            if suffix["qual"]:
                qualifier = "calendar" if suffix["qual"].lower() == "calendar" else "business"
        else:
            kind = "number"
        result.append(Quantity(value, kind, m[0], qualifier, comparator, code))
    return result


def normalized_figures(text: str) -> str:
    """Use comparable values for retrieval while retaining the original units for verification."""
    figures = iter(extract_quantities(text))
    def replace(m: re.Match[str]) -> str:
        q = next(figures)
        return f" {q.value:.12g} {q.kind if q.kind != 'number' else ''} "
    return _PATTERN.sub(replace, text)


_NEG = re.compile(r"\b(?:not|no|never|cannot|without|ineligible|prohibited|excluded|forbidden|"
                  r"unable|neither|nor|final sale)\b|\bnon[- ]")
DISMISS = re.compile(r"\b(?:regardless of|even if|no matter|without needing|even without)\b", re.I)
POLAR_OPPOSITES: list[tuple[set[str], set[str]]] = [
    ({"free", "complimentary", "waive", "no fee", "no charge"}, {"fee", "charge", "cost", "paid", "pay"}),
    ({"eligible", "allow", "permit", "can", "may", "refundable"},
     {"ineligible", "prohibit", "exclude", "cannot", "non-refundable"}),
    ({"require", "mandatory", "must"}, {"optional", "not require", "unnecessary"}),
    ({"full"}, {"partial"}), ({"automatic", "automatically"}, {"manual", "manually"}),
    ({"instant", "immediate", "immediately"}, {"business day", "wait", "delay"}),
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
    return bool(re.search(r"\b(?:all|every|any|always)\b(?!\s+(?:other )?questions)", text, re.I))


def has_restriction(text: str) -> bool:
    return bool(re.search(r"\b(?:only|except|unless|excluding|must|required|cannot)\b", text, re.I))


def modifiers(text: str) -> set[str]:
    words = content_tokens(text)
    result = words & {"standard", "express", "domestic", "international", "annual", "basic", "enterprise"}
    for phrase in ("monthly", "full-price", "final sale"):
        if re.search(r"\b" + phrase.replace("-", "[- ]") + r"\b", text, re.I):
            result.add("month" if phrase == "monthly" else phrase)
    return result
