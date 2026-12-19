"""Similarity retrieves candidate evidence; deterministic verification decides the verdict.
When uncertain, fail closed to UNSUPPORTED rather than falsely validating a claim.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from itertools import combinations
from dataclasses import dataclass

from .extract import (DISMISS, POLAR_OPPOSITES, Quantity, detect_negated_targets,
                      extract_quantities, has_negation, has_universal_scope, aligned,
                      normalized_figures)
from .models import CheckResult, ClaimVerdict, OverallVerdict, Verdict
from .omissions import find_missing_required_facts
from .text import (content_tokens, expand_contractions, is_pleasantry, split_claims,
                   split_sentences, tokens)

_GENERIC = set("""only any all every always no never cannot not free fee pay require eligible
ineligible non without unless except duration currency percent number take offer include receive full
partial optional""".split())


_FREE = re.compile(r"\b(?:no (?:(?P<modifier>\w+) )?(?:fees?|charge)|free of charge|without (?:a )?(?:fee|charge))\b", re.I)
_PREDICATE = re.compile(r"\b(?:is|are|can|may|will|must|have|has|with|for|include[sd]?|"
                        r"costs?|needs?|requires?|takes?|allows?|receive[sd]?|pays?|offer[sd]?|get[s]?)\b")


@dataclass
class Fact:
    text: str
    index: int = -1

    def __post_init__(self) -> None:
        canonical = _FREE.sub(lambda m: (m["modifier"] or "") + " free", expand_contractions(self.text))
        self.leading = tokens(_PREDICATE.split(canonical, 1)[0])
        words = tokens(normalized_figures(canonical))
        self.words = set(words)
        self.pairs = set(zip(words, words[1:]))
        self.subject: set[str] = set()
        self.figures = extract_quantities(self.text)
        self.topic = {w for w in self.words - _GENERIC if len(w) > 1 and w[0].isalpha()}
        parts = re.split(r"\b(?:unless|except)\b", canonical, maxsplit=1)
        self.main, self.exception = parts[0], parts[-1] if len(parts) > 1 else ""


class Document:
    def __init__(self, sentences: list[str]) -> None:
        self.facts = [Fact(s, i) for i, s in enumerate(sentences)]
        self.contrastive_terms: set[str] = set()
        self.heads: dict[str, set[str]] = {}
        for a, b in combinations(self.facts, 2):
            if not a.leading or not b.leading or not a.words & b.words:
                continue
            # Parallel noun phrases distinguish tiers. Shared heads are not modifiers.
            if a.leading[-1] == b.leading[-1]:
                left, right = set(a.leading[:-1]), set(b.leading[:-1])
            elif a.figures and b.figures and a.words & b.words & {"fee", "take", "require"}:
                left, right = set(a.leading), set(b.leading)
            else:
                continue
            if left - right and right - left:
                for f, unique in ((a, left - right), (b, right - left)):
                    if re.search(r"\bwith\b.*\b(?:may|can|must)\b", f.main):
                        continue
                    for token in unique - _GENERIC:
                        self.contrastive_terms.add(token)
                        self.heads.setdefault(token, set()).add(f.leading[-1])
        for f in self.facts:
            self.bind(f)
        df = Counter(w for f in self.facts for w in f.words)
        self.default = math.log(len(sentences) + 1) + 1
        self.idf = {w: self.default - math.log(n + 1) for w, n in df.items()}

    def bind(self, f: Fact) -> None:
        f.subject = {w for w in f.words & self.contrastive_terms if self.heads[w] & f.words}
        f.subject.update(f"{a} {b}" for a, b in zip(f.leading, f.leading[1:])
                         if {a, b} <= self.contrastive_terms)

    def weight(self, words: set[str]) -> float:
        return math.fsum(self.idf.get(w, self.default) for w in words)

    def candidates(self, c: Fact) -> list[Fact]:
        def score(r: Fact) -> tuple[int, float]:
            coverage = self.weight(c.words & r.words) / self.weight(c.words)
            return (len(c.subject & r.subject), coverage + .08 * bool(c.pairs & r.pairs))

        broad = not c.subject or has_universal_scope(c.main)
        matches = [r for r in self.facts if (c.words & r.words or c.figures and r.figures) and
                   (broad or r.subject <= c.subject or "only" in r.words)]
        return sorted(matches, key=score, reverse=True)[:3]


def _price(f: Fact) -> str:
    if re.search(r"\b(?:not free|not waived|not complimentary)\b", f.main):
        return "paid"
    if "free" in content_tokens(f.main):
        return "free"
    if {"pay", "fee"} & content_tokens(f.main) or any(
            q.kind == "currency" and q.value > 0 and not q.comparator for q in f.figures):
        return "paid"
    return ""


def _figure_conflict(q: Quantity, r: Fact) -> str:
    p = aligned(q, r.figures)
    if not p:
        p = next((v for v in r.figures if math.isclose(v.value, q.value, rel_tol=1e-6)), None)
    if not p or q.matches(p):
        return ""
    if q.comparator and q.comparator != p.comparator:
        return f"Comparator conflict ({q.comparator} vs {p.comparator or 'exact'}) for '{q.raw}' against '{r.text}'"
    label = q.kind.title() if q.kind == p.kind else "Unit"
    return f"{label} mismatch: answer states '{q.raw}' vs '{p.raw}' in '{r.text}'"


def _exception(c: Fact, r: Fact) -> bool:
    if not r.exception or _price(c) != "free" or has_universal_scope(c.main):
        return False
    parts = re.split(r"\b(?:if|when|for)\b", c.main, maxsplit=1)
    if len(parts) < 2:
        return False
    condition = parts[1]
    words = content_tokens(condition)
    alternatives = [content_tokens(part) for part in re.split(r"\bor\b", r.exception)]
    return (bool(words) and words <= content_tokens(r.exception)
            and any(option and option <= words for option in alternatives)
            and has_negation(condition) == has_negation(r.exception)
            and not words & (detect_negated_targets(condition) ^ detect_negated_targets(r.exception)))


def _same_action(c: Fact, r: Fact) -> bool:
    left = set(c.leading) & c.topic
    right = set(r.leading) & r.topic
    if not left or left != right:
        return False
    # An included benefit and the price of the underlying service are distinct.
    if ("include" in c.words) != ("include" in r.words):
        return False
    # Keep opposing verb particles even when tokenization drops a preposition.
    if any(re.search(rf"\b{verb}[ -]+out\b", other.main)
           for source, other in ((c, r), (r, c))
           for verb in re.findall(r"\b(\w+)[ -]+in\b", source.main)):
        return False
    a, b = c.topic - left, r.topic - right
    return a <= b or b <= a


def _conflict(c: Fact, r: Fact) -> str:
    clauses = re.split(r",\s*(?:and|but)\s+|;\s*", r.main)
    if len(clauses) > 1 and c.main != r.main:
        words = content_tokens(c.main)
        clause = max(clauses, key=lambda part: len(content_tokens(part) & words))
        r = Fact(clause, r.index)
    for q in c.figures:
        if reason := _figure_conflict(q, r):
            return reason
    if (c.exception and r.exception and content_tokens(c.exception) & content_tokens(r.exception)
            and has_negation(c.exception) != has_negation(r.exception)):
        return f"Exception polarity conflict against '{r.text}'"
    a, b = content_tokens(c.main), content_tokens(r.main)
    universal = has_universal_scope(c.main) and not has_universal_scope(r.main)
    dismissal = DISMISS.search(c.main)
    if dismissal:
        tail = content_tokens(c.main[dismissal.end():])
        roots = {w.removeprefix("un").removesuffix("d") for w in b if w.startswith("un")}
        if tail & (r.words | roots | {"condition"}) and not DISMISS.search(r.main):
            return f"Condition override against '{r.text}'"
    if "only" in b and (universal or c.subject - r.subject or c.topic - r.topic):
        return f"Exclusivity conflict: answer broadens 'only' in '{r.text}'"
    left, right = _price(c), _price(r)
    waived = _exception(c, r)
    if left and right and left != right and not waived:
        return f"Fee conflict: answer says {left}, policy says {right} in '{r.text}'"
    first = re.split(r"\b(?:if|when|for)\b", c.main, maxsplit=1)[0] if waived else c.main
    shared = (a & b) - _GENERIC
    changed = shared & (detect_negated_targets(first) ^ detect_negated_targets(r.main))
    if changed or has_negation(first) != has_negation(r.main):
        return f"Polarity conflict on '{', '.join(sorted(changed or shared))}' in '{r.text}'"
    for positive, negative in POLAR_OPPOSITES:
        if (a & positive and b & negative) or (b & positive and a & negative):
            if not (a & negative and b & negative):
                return f"Opposing terms in '{c.text}' and '{r.text}'"
    return ""


def _verify(doc: Document, c: Fact) -> ClaimVerdict:
    def result(v: Verdict, confidence: float, reason: str, *refs: Fact) -> ClaimVerdict:
        return ClaimVerdict(c.text, v, confidence, [r.text for r in refs],
                            [r.index for r in refs], reason)

    doc.bind(c)
    shared = c.words & doc.idf.keys()
    numeric = not c.topic and any(math.isclose(q.value, p.value) for q in c.figures
                                  for r in doc.facts for p in r.figures)
    if (not shared and not numeric) or is_pleasantry(c.text) or (
        len(shared) == 1 and len(c.words) >= 5 and not shared & set(c.leading[:1])
        and not any(q.matches(p) for q in c.figures for r in doc.facts for p in r.figures)
    ):
        return result(Verdict.OFF_TOPIC, .95, "Claim shares no meaningful topic overlap with the reference document.")
    matches = doc.candidates(c)
    if not matches:
        return result(Verdict.UNSUPPORTED, .8, "No matching subject or tier.")
    best = matches[0]
    backed = (c.subject == best.subject and c.words <= best.words
              and all((p := aligned(q, best.figures)) and q.matches(p) for q in c.figures))
    for r in matches:
        overlap = c.topic & r.topic
        if not overlap and (c.topic or r.topic):
            continue
        if r is not best and not _same_action(c, r):
            # A partially backed claim may also assert a separate rule (e.g. a fee).
            separate = len(overlap) >= 2 and bool(overlap - best.topic)
            if backed or not (separate or DISMISS.search(c.main) or has_universal_scope(c.main)):
                continue
        if len(overlap) == 1 and len(c.topic - r.topic) >= 2 and not (
                DISMISS.search(c.main) or "only" in r.words):
            continue
        if r.subject - c.subject and not (has_universal_scope(c.main) or "only" in r.words):
            continue
        if reason := _conflict(c, r):
            return result(Verdict.CONTRADICTED, .96, reason, r)

    evidence = [best]
    covered = c.words & best.words
    total = len(c.words)
    if len(covered) / total < .70 and len(matches) > 1:
        second = matches[1]
        new = (c.words & second.words) - covered
        if (len(new) >= 2 and best.subject == second.subject and second is not best
                and not _conflict(c, second)):
            evidence.append(second)
            covered |= new
    for q in c.figures:
        if not any((p := aligned(q, r.figures)) and q.matches(p) for r in evidence):
            return result(Verdict.UNSUPPORTED, .9, f"Answer introduces unbacked figure '{q.raw}'.", *evidence)
    if _exception(c, best):
        covered |= {"free"} & c.words
    coverage = len(covered) / total
    novel = c.words - covered
    if re.search(r"\bwill\b", c.main) and re.search(r"\b(?:may|might|could)\b", best.main):
        novel.add("will")
    if c.subject == best.subject and coverage >= .70 and not novel:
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
    missing = find_missing_required_facts(
        reference, answer, sentences, required_facts, check_omissions and counts["supported"] > 0,
        claims, [f.subject for f in doc.facts])
    counts.update(total_claims=len(claims), missing_required=len(missing))
    return CheckResult(_overall(counts), claims, missing, counts)
