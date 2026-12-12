"""Turn an answer into checkable claims with plain rules (no LLM).

Trade-off vs LLM-based splitting: rules are free, deterministic and fast, but only catch
sentence boundaries and clause joins marked by ';' or ', and'. An LLM can also split
"X increased and Y fell" or resolve pronouns, at the cost of latency and its own errors.
"""
import re

CITATION = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
# Split after . ! ? when a capital letter/digit follows, but not after common abbreviations.
SENTENCE_END = re.compile(r"(?<!\bet al)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bFig)(?<=[.!?])\s+(?=[A-Z0-9])")
CLAUSE_JOIN = re.compile(r";\s+|,\s+and\s+")
MIN_WORDS = 5  # a fragment shorter than this isn't a standalone fact; keep it attached

# A clause needs a finite verb; "the state in which they work" is a noun phrase, not a second fact.
AUXILIARIES = {"is", "are", "was", "were", "has", "have", "had", "can", "could", "may", "might", "will",
               "would", "should", "does", "do", "did", "not"}
IRREGULAR_PAST = {"rose", "fell", "led", "ran", "grew", "saw", "made", "took", "gave", "got", "went", "came",
                  "became", "began", "kept", "left", "lost", "meant", "set", "held", "drew", "fell", "shrank"}

# Sentences ABOUT the passages or refusals are not factual claims to verify.
LEAD_IN = re.compile(r"^(based on|according to)\s+(the\s+)?(given|provided|above|available|retrieved)?\s*"
                     r"(passages?|evidence|texts?|context|information)\s*,?\s*", re.IGNORECASE)
META = re.compile(
    r"\b(unable to|cannot|can't|could not|not able to)\b.{0,30}\b(answer|determine|provide|find|say)\b"
    r"|\b(passages?|evidence|texts?|context|information)\b.{0,60}\b(does not|do not|doesn't|don't|not)\b"
    r".{0,30}\b(provide|mention|contain|specify|include|state|address|say)\b"
    r"|\bhere (is|are) the answer\b|\b(insufficient|not enough)\s+(evidence|information)\b",
    re.IGNORECASE | re.DOTALL)


def has_verb(clause: str) -> bool:
    words = re.findall(r"[a-z']+", CITATION.sub("", clause).lower())
    return any(w in AUXILIARIES or w in IRREGULAR_PAST or (len(w) > 3 and w.endswith(("ed", "s")) and not w.endswith("ss"))
               for w in words[1:])


def split_claims(answer: str) -> list[str]:
    claims = []
    for sentence in SENTENCE_END.split(answer.strip()):
        parts = CLAUSE_JOIN.split(sentence)
        if len(parts) > 1 and all(len(CITATION.sub("", p).split()) >= MIN_WORDS and has_verb(p) for p in parts):
            claims += [p.strip() for p in parts]
        else:
            claims.append(sentence.strip())
    return [c for c in claims if c]


def strip_citations(claim: str) -> str:
    """The NLI model should see the plain statement, not '[1]' markers."""
    return CITATION.sub("", claim).strip()


def extract_claims(answer: str) -> list[str]:
    """split_claims minus statements about the passages/refusals; a leading 'Based on the passages,' is trimmed."""
    out = []
    for claim in split_claims(answer):
        claim = LEAD_IN.sub("", claim).strip()
        if len(claim.split()) >= 3 and not META.search(claim):
            out.append(claim[0].upper() + claim[1:])
    return out
