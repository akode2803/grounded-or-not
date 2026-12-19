"""Similarity retrieves candidate evidence; deterministic verification decides the verdict.
When uncertain, fail closed to UNSUPPORTED rather than falsely validating a claim.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .extract import (DISMISS, POLAR_OPPOSITES, Quantity, detect_negated_targets,
                      extract_quantities, has_negation, has_universal_scope, modifiers,
                      normalized_figures)
from .models import CheckResult, ClaimVerdict, OverallVerdict, Verdict
from .omissions import find_missing_required_facts
from .text import (content_tokens, expand_contractions, is_pleasantry, split_claims,
                   split_sentences, tokens)

_GENERIC = set("""only any all every always no never cannot not free fee pay require eligible
ineligible non without unless except duration currency percent take offer include receive full
partial optional within original""".split())


@dataclass
class Fact:
    text: str
    index: int = -1

    def __post_init__(self) -> None:
        canonical = re.sub(r"\b(?:no (?:fee|charge)|free of charge)\b", "free", self.text, flags=re.I)
        words = tokens(normalized_figures(canonical))
        self.words = set(words)
        self.pairs = set(zip(words, words[1:]))
        self.subject = modifiers(self.text)
        self.figures = extract_quantities(self.text)
        self.topic = {w for w in self.words - _GENERIC if w[0].isalpha()}
        parts = re.split(r"\b(?:unless|except)\b", expand_contractions(self.text), maxsplit=1)
        self.main, self.exception = parts[0], parts[-1] if len(parts) > 1 else ""


class Document:
    def __init__(self, sentences: list[str]) -> None:
        self.facts = [Fact(s, i) for i, s in enumerate(sentences)]
        df = Counter(w for f in self.facts for w in f.words)
        self.default = math.log(len(sentences) + 1) + 1
        self.idf = {w: self.default - math.log(n + 1) for w, n in df.items()}

    def weight(self, words: set[str]) -> float:
        return math.fsum(self.idf.get(w, self.default) for w in words)

    def candidates(self, c: Fact) -> list[Fact]:
        def score(r: Fact) -> tuple[int, float]:
            coverage = self.weight(c.words & r.words) / self.weight(c.words)
            return (len(c.subject & r.subject), coverage + .08 * bool(c.pairs & r.pairs))

        matches = [r for r in self.facts if c.words & r.words and
                   (r.subject <= c.subject or "only" in r.words and c.topic & r.topic)]
        return sorted(matches, key=score, reverse=True)[:3]


def _price(f: Fact) -> str:
    if re.search(r"\b(?:not free|not waived|not complimentary)\b", f.main):
        return "paid"
    if re.search(r"\b(?:no (?:\w+ )?(?:fees?|charge)|without charge)\b", f.main) or "free" in content_tokens(f.main):
        return "free"
    if {"pay", "fee"} & content_tokens(f.main) or any(
            q.kind == "currency" and q.value > 0 and not q.comparator for q in f.figures):
        return "paid"
    return ""


def _figure_conflict(q: Quantity, r: Fact) -> str:
    if any(q.matches(p) for p in r.figures):
        return ""
    choices = [p for p in r.figures if p.kind == q.kind]
    if not choices:
        choices = [p for p in r.figures if math.isclose(q.value, p.value, rel_tol=1e-6)]
    if not choices:
        return ""
    p = min(choices, key=lambda p: abs(q.value - p.value))
    if q.comparator and p.comparator and q.comparator != p.comparator:
        return f"Comparator conflict ({q.comparator} vs {p.comparator}) for '{q.raw}' against '{r.text}'"
    label = q.kind.title() if q.kind == p.kind else "Unit"
    return f"{label} mismatch: answer states '{q.raw}' vs '{p.raw}' in '{r.text}'"


def _conflict(c: Fact, r: Fact, peers: list[Fact]) -> str:
    for q in c.figures:
        reason = _figure_conflict(q, r)
        if reason and not any(q.matches(p) for other in peers for p in other.figures):
            return reason
    a, b = content_tokens(c.main), content_tokens(r.main)
    shared = a & b
    universal = has_universal_scope(c.main)
    conditions = b & {"unused", "unopened", "tag", "receipt", "package", "require"}
    dismissal = DISMISS.search(c.main)
    if conditions and (dismissal or (universal and "item" in a and not conditions & a)):
        tail = content_tokens(c.main[dismissal.end():]) if dismissal else set()
        if not dismissal or tail & (conditions | {"condition", "use", "wear", "worn", "tag"}):
            return f"Condition override: reference requires {', '.join(sorted(conditions))} in '{r.text}'"
    alternative = re.search(r"\b(cash|paypal|cheque|check|wire|credit|bank|voucher|wallet)\b", c.main)
    if "only" in b and (universal and not has_universal_scope(r.main)
                        or r.subject and c.subject and r.subject.isdisjoint(c.subject)
                        or alternative and alternative[0] not in b and b & {"payment", "method", "credit", "store"}):
        return f"Exclusivity conflict: answer broadens 'only' in '{r.text}'"
    left, right = _price(c), _price(r)
    if left and right and left != right:
        if not _exception(c, r):
            return f"Fee conflict: answer says {left}, policy says {right} in '{r.text}'"
        return ""
    if len(shared) < 2 and len(shared) / max(1, len(a - _GENERIC)) < .4:
        return ""
    # A product name can contain 'final sale' even when its predicate is affirmative.
    first, second = (s.replace("final sale", "") for s in (c.main, r.main))
    changed = (shared - _GENERIC) & (detect_negated_targets(first) ^ detect_negated_targets(second))
    if not (left == right == "free") and (changed or has_negation(first) != has_negation(second)):
        return f"Polarity conflict on '{', '.join(sorted(changed or shared))}' in '{r.text}'"
    for terms, text in ((a, c.main), (b, r.main)):
        if re.search(r"\bbusiness days?\b", text):
            terms.add("business day")
    for positive, negative in POLAR_OPPOSITES[1:]:
        if (a & positive and b & negative) or (b & positive and a & negative):
            if not (a & negative and b & negative):
                return f"Opposing terms in '{c.text}' and '{r.text}'"
    return ""


def _exception(c: Fact, r: Fact) -> bool:
    return bool(r.exception and _price(c) == "free" and not has_universal_scope(c.main)
                and re.search(r"\b(if|when|for)\b", c.main)
                and (content_tokens(r.exception) & c.words) - {"item", "order", "arrive"})


def _verify(doc: Document, c: Fact) -> ClaimVerdict:
    def result(v: Verdict, confidence: float, reason: str, *refs: Fact) -> ClaimVerdict:
        return ClaimVerdict(c.text, v, confidence, [r.text for r in refs],
                            [r.index for r in refs], reason)

    shared = c.words & doc.idf.keys()
    if not shared or is_pleasantry(c.text) or (
        len(shared) == 1 and len(c.words) >= 5 and 1 / len(c.words) < .15
        and not any(q.matches(p) for q in c.figures for r in doc.facts for p in r.figures)
    ):
        return result(Verdict.OFF_TOPIC, .95, "Claim shares no meaningful topic overlap with the reference document.")
    matches = doc.candidates(c)
    if not matches:
        return result(Verdict.UNSUPPORTED, .8, "No matching subject or tier.")
    best = matches[0]
    # Compare only equally specific topics. A shared price or generic noun is insufficient.
    def relevance(r: Fact) -> tuple[int, float]:
        return len(c.subject & r.subject), doc.weight(c.topic & r.topic)

    relevant = [r for r in matches if c.topic & r.topic or not (c.topic or r.topic)]
    if relevant:
        strongest = max(map(relevance, relevant))
        peers = [r for r in relevant if relevance(r) == strongest]
        for r in peers:
            # New nouns can name a different benefit with its own amount or deadline.
            if (len(c.topic & r.topic) == 1 and len(c.topic - r.topic) >= 2
                    and not DISMISS.search(c.main) and "only" not in r.words):
                continue
            if reason := _conflict(c, r, peers):
                return result(Verdict.CONTRADICTED, .96, reason, r)
        if best not in peers and c.figures:
            best = peers[0]

    evidence = [best]
    covered = c.words & best.words
    total = doc.weight(c.words)
    if doc.weight(covered) / total < .62 and len(matches) > 1:
        second = matches[1]
        new = (c.words & second.words) - covered
        if (len(new) >= 2 and best.subject == second.subject and second is not best
                and not _conflict(c, second, [best, second])):
            evidence.append(second)
            covered |= new
    for q in c.figures:
        if not any(q.matches(p) for r in evidence for p in r.figures):
            return result(Verdict.UNSUPPORTED, .9, f"Answer introduces unbacked figure '{q.raw}'.", *evidence)
    if _exception(c, best):
        covered |= {"free"} & c.words
    coverage = doc.weight(covered) / total
    novel = c.words - covered
    uncertain = (c.subject != best.subject or DISMISS.search(c.main) and novel
                 or novel & {"free", "only", "never", "always", "all", "any", "every", "require"}
                 or (c.topic and not c.topic & covered))
    if not uncertain and coverage >= .60 and (len(novel) <= 2 or len(novel)/len(c.words) <= .35):
        terms = ", ".join(sorted(covered)[:5])
        return result(Verdict.SUPPORTED, min(.98, .55 + .45 * coverage),
                      f"Matched {terms} (coverage={coverage:.2f}).", *evidence)
    missing = ", ".join(sorted(novel)[:4]) or "subject or scope"
    return result(Verdict.UNSUPPORTED, 1 - coverage/2,
                  f"Insufficient evidence (coverage={coverage:.2f}), unbacked terms: {missing}.", *evidence)


def _overall(counts: dict[str, int]) -> OverallVerdict:
    if not counts["total_claims"]:
        return OverallVerdict.UNGROUNDED
    if counts["contradicted"]:
        return OverallVerdict.CONTRADICTED
    if counts["off_topic"] == counts["total_claims"]:
        return OverallVerdict.OFF_TOPIC
    if counts["supported"] == counts["total_claims"] and not counts["missing_required"]:
        return OverallVerdict.GROUNDED
    return OverallVerdict.PARTIALLY_GROUNDED if counts["supported"] else OverallVerdict.UNGROUNDED


def check_answer(reference: str, answer: str, *, required_facts: list[str] | None = None,
                 check_omissions: bool = True) -> CheckResult:
    sentences = split_sentences(reference)
    doc = Document(sentences)
    claims = [_verify(doc, Fact(s)) for s in split_claims(answer)]
    counts = {v.value.lower(): sum(c.verdict == v for c in claims) for v in Verdict}
    missing = find_missing_required_facts(reference, answer, sentences, required_facts,
                                          check_omissions and counts["supported"] > 0)
    counts.update(total_claims=len(claims), missing_required=len(missing))
    return CheckResult(_overall(counts), claims, missing, counts)
