"""Aggregate experiment rows into one line per (model, retriever). Used by the API and the Phase 9 report."""
from collections import defaultdict

from groundcheck.metrics import macro_f1


def _flag_rate(claims: list[dict]) -> float:
    return sum(c["label"] != "supported" for c in claims) / len(claims) if claims else 0.0


def _share(claims: list[dict], label: str) -> float:
    return sum(c["label"] == label for c in claims) / len(claims) if claims else 0.0


def _answers_flagged(attempts: list[dict]) -> float:
    """Share of answers with at least one non-supported claim (the 'hallucination rate' used in the report)."""
    return sum(any(c["label"] != "supported" for c in a["claims"]) for a in attempts) / len(attempts) if attempts else 0.0


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["retriever"])].append(r)
    out = []
    for (model, retriever), rs in sorted(groups.items()):
        n = len(rs)
        served = [r for r in rs if r["status"] != "abstained"]
        first = [c for r in rs for c in r["attempts"][0]["claims"]]
        final = [c for r in served for c in r["attempts"][-1]["claims"]]
        out.append({
            "model": model, "retriever": retriever, "n": n,
            "gold_retrieved": sum(r["gold_retrieved"] for r in rs) / n,
            "verified": sum(r["status"] == "verified" for r in rs) / n,
            "regenerated": sum(r["status"] == "regenerated" for r in rs) / n,
            "abstained": 1 - len(served) / n,
            "flag_rate_first": _flag_rate(first),   # un-mitigated answers
            "flag_rate_served": _flag_rate(final),  # what the user actually sees
            "unsupported_claims_first": _share(first, "unsupported"),
            "contradicted_claims_first": _share(first, "contradicted"),
            "answers_flagged_first": _answers_flagged([r["attempts"][0] for r in rs]),
            "answers_flagged_served": _answers_flagged([r["attempts"][-1] for r in served]),
            "verdict_macro_f1_first": macro_f1([r["gold"] for r in rs], [r["attempts"][0]["verdict"] for r in rs]),
            "verdict_acc_first": sum(r["attempts"][0]["verdict"] == r["gold"] for r in rs) / n,
            # abstaining counts as wrong, so this is comparable with verdict_acc_first on the same n questions
            "verdict_acc_abstain_wrong": sum(r["verdict"] == r["gold"] for r in rs) / n,
            "verdict_acc_served": (sum(r["verdict"] == r["gold"] for r in served) / len(served)) if served else None,
            "generation_s": sum(r["generation_s"] for r in rs) / n,
        })
    return out
