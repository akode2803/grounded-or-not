from __future__ import annotations

import re

from .extract import (detect_negated_targets, extract_quantities, modifiers,
                      normalized_figures)
from .models import MissingFact
from .text import content_tokens, split_claims

_CUE = re.compile(r"\b(?:must|required|requires|only|except|unless|cannot|non-refundable|"
                  r"fee|costs|proof of purchase|receipt|original tags|original packaging|excluding)\b", re.I)
_GENERIC = set("item order all any only require fee duration currency percent".split())


def find_missing_required_facts(reference: str, answer: str, ref_sentences: list[str],
                                required_facts: list[str] | None, use_heuristic: bool) -> list[MissingFact]:
    explicit = required_facts is not None
    if not explicit and not use_heuristic:
        return []
    words = content_tokens(normalized_figures(answer))
    clauses = split_claims(answer)
    missing = []
    for i, fact in enumerate(required_facts if required_facts is not None else ref_sentences):
        terms = content_tokens(normalized_figures(fact))
        shared = terms & words
        topics = {w for w in shared - _GENERIC if w[0].isalpha()}
        if not explicit and (not _CUE.search(fact) or not modifiers(fact) <= modifiers(answer)
                             or not (len(topics) >= 2 or topics & {"return", "refund", "ship"})):
            continue
        related = [s for s in clauses if modifiers(fact) <= modifiers(s)
                   and (not topics or topics & content_tokens(s))]
        figures = [p for s in related for p in extract_quantities(s)]
        covered = len(shared) / max(1, len(terms)) >= (.55 if explicit else .50)
        if not explicit and (terms & {"unused", "tag", "unopened", "package", "written"}) - words:
            covered = False
        if covered and all(any(q.matches(p) for p in figures) for q in extract_quantities(fact)):
            if not explicit or any(not (shared & (detect_negated_targets(fact)
                                                  ^ detect_negated_targets(s))) for s in related):
                continue
        if explicit:
            missing.append(MissingFact(fact, "explicit", None, "Explicit required fact not covered in answer."))
        else:
            missing.append(MissingFact(fact, "heuristic", i, "Relevant policy requirement/caveat not mentioned in answer."))
    return missing
