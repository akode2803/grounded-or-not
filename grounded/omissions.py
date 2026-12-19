from __future__ import annotations

import re

from .extract import (aligned, detect_negated_targets, extract_quantities, has_negation,
                      normalized_figures)
from .models import ClaimVerdict, MissingFact, Verdict
from .text import content_tokens, split_claims, tokens

_STRONG = re.compile(r"\b(?:must|required|requires|mandatory|only|except|unless|cannot|"
                     r"non-\w+|ineligible|excluded|fee|costs?)\b", re.I)
_CONDITION = re.compile(r"\b(?:if|when|provided|subject to|unless|except|with)\b", re.I)
_GENERIC = set("all any require only fee free duration currency number percent eligible".split())


def _related(fact: str, answer: str) -> bool:
    left, right = tokens(normalized_figures(fact)), tokens(normalized_figures(answer))
    shared = set(left) & set(right) - _GENERIC
    if not shared:
        return False
    # A shared multiword plan name alone need not imply a shared action.
    prefix = 0
    for a, b in zip(left, right):
        if a != b:
            break
        prefix += 1
    if prefix > 1 and not shared - set(left[:prefix]):
        return False
    return bool(shared & set(right[:1] + left[:1]) or len(shared) >= 2)


def _covered(fact: str, clauses: list[str], explicit: bool) -> bool:
    terms = content_tokens(normalized_figures(fact))
    parts = _CONDITION.split(fact, 1)
    payload = content_tokens(normalized_figures(parts[1])) if len(parts) > 1 else set()
    found = False
    for clause in clauses:
        words = content_tokens(normalized_figures(clause))
        shared = terms & words
        if not shared - _GENERIC and terms - _GENERIC:
            continue
        changed = shared & (detect_negated_targets(fact) ^ detect_negated_targets(clause))
        if changed or has_negation(fact) != has_negation(clause):
            if len(shared - _GENERIC) >= 2 or len(shared) >= .5 * len(terms):
                return False
            continue
        figures = extract_quantities(clause)
        if not all((p := aligned(q, figures)) and p.matches(q) for q in extract_quantities(fact)):
            continue
        if explicit:
            found |= terms <= words
        else:
            found |= len(shared) >= .70 * len(terms) and payload <= words
    return found


def find_missing_required_facts(reference: str, answer: str, ref_sentences: list[str],
                                required_facts: list[str] | None, use_heuristic: bool,
                                claims: list[ClaimVerdict] | None = None,
                                subjects: list[set[str]] | None = None) -> list[MissingFact]:
    explicit = required_facts is not None
    if not explicit and not use_heuristic:
        return []
    supported = [c for c in claims or [] if c.verdict == Verdict.SUPPORTED]
    cited = {i for c in supported for i in c.evidence_indices}
    active = {w for i in cited for w in (subjects[i] if subjects else [])}
    active.update(w for c in supported for w in content_tokens(c.claim))
    clauses = split_claims(answer)
    missing = []
    for i, fact in enumerate(required_facts if required_facts is not None else ref_sentences):
        if not explicit:
            if i in cited:
                if not (_STRONG.search(fact) or _CONDITION.search(fact)):
                    continue
            elif subjects and subjects[i] - active:
                continue
            elif not _STRONG.search(fact) or not any(_related(fact, c.claim) for c in supported):
                continue
        if _covered(fact, clauses, explicit):
            continue
        if explicit:
            missing.append(MissingFact(fact, "explicit", None, "Explicit required fact not covered in answer."))
        else:
            missing.append(MissingFact(fact, "heuristic", i, "Relevant policy requirement/caveat not mentioned in answer."))
    return missing
