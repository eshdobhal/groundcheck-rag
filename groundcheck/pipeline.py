"""End-to-end GroundCheck: generate -> split claims -> NLI check -> (regenerate once | abstain)."""
import time

from groundcheck.claims import extract_claims
from groundcheck.generation import generate

ABSTAIN = "Not enough evidence in the retrieved abstracts to answer this reliably."


def flagged(checked: list[dict]) -> list[dict]:
    return [c for c in checked if c["label"] != "supported"]


MAX_FLAGGED_SHARE = 0.5  # strict "any flagged" abstained on 70% of PubMed questions (phi4-mini, n=50)


def needs_fix(checked: list[dict]) -> bool:
    """Fail if no claim is checkable, or if more than half the claims are flagged.
    Flagged claims below that share are still served, labelled, so the UI can show them."""
    return not checked or len(flagged(checked)) / len(checked) > MAX_FLAGGED_SHARE


def feedback_text(checked: list[dict]) -> str:
    """Tell the model exactly which of its own sentences the evidence did not back, and what to do."""
    lines = "\n".join(f'- "{c["claim"]}" ({c["label"]})' for c in flagged(checked))
    if not lines:
        return ("Your previous answer contained no checkable factual statement. "
                "Answer again with 2-4 factual sentences taken from the passages.")
    return ("Your previous answer contained claims that the passages do NOT support:\n"
            f"{lines}\n"
            "Answer again. Keep only statements the passages directly support (cite them), "
            "drop or correct the rest, and finish with the Verdict line.")


def answer_once(question: str, hits: list[dict], model: str, cfg: dict, checker, feedback: str = "",
                thresholds: tuple[float, float] | None = None) -> dict:
    out = generate(question, hits, model, cfg, feedback)
    start = time.time()
    out["claims"] = checker.check_claims(extract_claims(out["answer"]), [h["text"] for h in hits], thresholds=thresholds)
    out["check_s"] = round(time.time() - start, 2)
    return out


def stream(question: str, hits: list[dict], model: str, cfg: dict, checker, mitigate: bool | None = None,
           thresholds: tuple[float, float] | None = None):
    """Yield (event, payload) as the pipeline progresses, so the API can push each step to the UI.
    Events: 'attempt' (one generated + checked answer), 'regenerating' (flagged claims sent back), 'final'.
    status: 'verified' (first try clean) | 'regenerated' (second try clean) | 'abstained' | 'unmitigated'."""
    mitigate = cfg["mitigation"]["enabled"] if mitigate is None else mitigate
    attempts = [answer_once(question, hits, model, cfg, checker, thresholds=thresholds)]
    yield "attempt", attempts[0]
    if not needs_fix(attempts[0]["claims"]):
        status = "verified"
    elif not mitigate:
        status = "unmitigated"
    else:
        for _ in range(cfg["mitigation"]["max_regenerations"]):
            yield "regenerating", {"flagged": [c["claim"] for c in flagged(attempts[-1]["claims"])]}
            attempts.append(answer_once(question, hits, model, cfg, checker, feedback_text(attempts[-1]["claims"]), thresholds))
            yield "attempt", attempts[-1]
            if not needs_fix(attempts[-1]["claims"]):
                break
        status = "regenerated" if not needs_fix(attempts[-1]["claims"]) else "abstained"
    final = attempts[-1]
    yield "final", {"question": question, "status": status, "attempts": attempts,
                    "answer": ABSTAIN if status == "abstained" else final["answer"],
                    "verdict": None if status == "abstained" else final["verdict"],
                    "claims": final["claims"], "hits": hits}


def run(question: str, hits: list[dict], model: str, cfg: dict, checker, mitigate: bool | None = None) -> dict:
    """Blocking version for experiments: returns the final result, which holds every attempt."""
    return next(p for e, p in stream(question, hits, model, cfg, checker, mitigate) if e == "final")
