from __future__ import annotations

import re

_PROTECTED = re.compile(r"(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.\w+|"
                        r"\b(?:e\.g|i\.e|u\.s|a\.m|p\.m|mr|mrs|ms|st|no|etc|dr|inc|vs)\.|\d+\.\d+", re.I)
_PREFIX = re.compile(r"^(?:sure|yes|of course|actually|great question|hi|hello),\s*(?=\w)", re.I)
_VERBS = set("""is are was were be can may must will do does have has get cost costs apply applies
include includes offer offers receive earn require requires take takes pay pays cover covers ship
ships expire allow charge waive provide issue send go goes arrive
arrives start end need needs""".split())


def split_sentences(text: str) -> list[str]:
    result = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+\.)\s+", "", line).strip()
        # Mask protected punctuation only for locating boundaries. Slice the original.
        def mask(m: re.Match[str]) -> str:
            value = m[0]
            if "://" in value or value.lower().startswith("www."):
                return "x" * len(value.rstrip(".!?")) + value[len(value.rstrip(".!?")):]
            return "x" * len(value)

        start = 0
        for end in re.finditer(r"[.!?]+(?=\s|$)|$", _PROTECTED.sub(mask, line)):
            part = line[start:end.end()].strip()
            if part.strip(".!?"):
                result.append(part)
            start = end.end()
    return result


def is_pleasantry(sentence: str) -> bool:
    return bool(re.fullmatch(
        r"(?:hi|hello|hey)(?: there)?|thank(?:s| you)(?: for reaching out)?|happy to help|"
        r"let me know if you have any (?:other )?questions|hope (?:that|this) helps|"
        r"sure|yes|of course|great question", sentence.strip(" .!?,"), re.I))


def _clause(text: str) -> bool:
    words = re.findall(r"\w+", expand_contractions(text))
    if len(words) < 4:
        return False
    if _VERBS.intersection(words):
        return True
    start = 2 if words[0] in {"a", "an", "the"} else 1
    return words[start] not in _STOP and (words[start].endswith(("s", "ed"))
                                          or len(words) >= 5 and words[0].endswith("s"))


def split_claims(answer: str) -> list[str]:
    sentences = split_sentences(answer)
    claims = []
    for sentence in sentences:
        if is_pleasantry(sentence):
            continue
        rest = _PREFIX.sub("", sentence)
        parts = []
        for match in list(re.finditer(r";\s*|,\s*(?:and|but|however,?|plus)\s+|"
                                      r"\s+and also\s+|\s+plus\s+(?=you\b)", rest, re.I))[::-1]:
            left, right = rest[:match.start()], rest[match.end():]
            if _clause(left) and _clause(right):
                parts.append(right.strip())
                rest = left
        claims.append(rest.strip())
        claims.extend(reversed(parts))
    return claims or sentences


_CONTRACTIONS = {"can't": "cannot", "won't": "will not", "it's": "it is", "that's": "that is",
                 "you'll": "you will", "we'll": "we will", "you're": "you are", "we're": "we are"}


def expand_contractions(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b\w+'\w+\b", lambda m: _CONTRACTIONS.get(m[0], m[0]), text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"\b(?:not|never) non[- ]", "", text)
    return re.sub(r"\b(?:not|never) (?:ineligible|excluded|prohibited|forbidden|unable)\b",
                  lambda m: "able" if m[0].endswith("unable") else "eligible", text)


# Lexical equivalents only. Delivery remains distinct from shipping.
SYNONYMS: dict[str, str] = {
    canonical: word for word, group in {
        "purchase": "buy bought purchased purchases", "refund": "refundable reimburse reimbursement",
        "fee": "cost costs fees charge charges charged", "free": "complimentary waived waive",
        "ship": "shipping shipped ships", "defect": "damage damaged defective broken faulty",
        "unused": "unworn unused", "require": "must required requires need needs mandatory",
        "eligible": "allowed permitted allow permit", "ineligible": "prohibited excluded forbidden",
        "apply": "applies", "policy": "policies", "pay": "paid pays", "send": "sent",
        "issue": "issued issues", "transfer": "transferable", "day": "days", "take": "takes",
        "package": "packaging packaged", "manual": "manually",
        "automatic": "automatically", "immediate": "immediately",
        "include": "includes included", "receive": "received receives", "arrive": "arrived arrives",
        "approve": "approved", "month": "monthly months", "item": "items", "use": "used",
        "business": "working business", "unopened": "unopened", "delay": "delayed",
    }.items() for canonical in group.split()
}
_STOP = set("""a an the to from by of for on at with into in and or but as if that this these those
we our us your you i my it its they their them there here is are be been was were being have has
had do does did can could may might will would should get within up than
about per when then also please still sure back long make note go next""".split())


def normalize_token(word: str) -> str:
    word = word.lower()
    if word in SYNONYMS:
        return SYNONYMS[word]
    if word.endswith(("ss", "us", "is", "only")):
        return word
    if len(word) == 4 and word.endswith("s") and not word.endswith(("as", "os")):
        return word[:-1]
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            if suffix == "es" and not word.endswith(("ches", "shes", "xes", "sses")):
                continue
            return SYNONYMS.get(word[:-len(suffix)], word[:-len(suffix)])
    return word


def tokens(text: str) -> list[str]:
    text = re.sub(r"\bproof of purchase\b", "receipt", expand_contractions(text))
    text = re.sub(r"\b(?:send|sent) back\b", "return", text)
    return [normalize_token(w.replace(",", "")) for w in re.findall(
        r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|[^\W\d_]+", text)
            if w not in _STOP]


def content_tokens(text: str) -> set[str]:
    return set(tokens(text))
