"""Mitigation decision logic, tested with stub generator/checker (no GPU, no Ollama)."""
from groundcheck import pipeline

CFG = {"mitigation": {"enabled": True, "max_regenerations": 1}}
OK = {"claim": "A is true.", "label": "supported"}
BAD = {"claim": "B is true.", "label": "unsupported"}


class StubChecker:
    pass


def stub_run(monkeypatch, sequence, mitigate=None):
    """`sequence` = claim lists returned by successive attempts."""
    calls = iter(sequence)
    feedbacks = []

    def fake_once(q, hits, model, cfg, checker, feedback="", thresholds=None):
        feedbacks.append(feedback)
        return {"answer": "ans", "verdict": "yes", "claims": next(calls)}

    monkeypatch.setattr(pipeline, "answer_once", fake_once)
    return pipeline.run("q", [], "m", CFG, StubChecker(), mitigate), feedbacks


def test_clean_first_try_is_verified(monkeypatch):
    res, fb = stub_run(monkeypatch, [[OK]])
    assert res["status"] == "verified" and len(res["attempts"]) == 1 and fb == [""]


def test_minority_flagged_is_served(monkeypatch):
    res, _ = stub_run(monkeypatch, [[OK, OK, BAD]])
    assert res["status"] == "verified" and len(res["attempts"]) == 1


def test_regenerate_then_clean(monkeypatch):
    res, fb = stub_run(monkeypatch, [[BAD, BAD, OK], [OK]])
    assert res["status"] == "regenerated" and len(res["attempts"]) == 2
    assert "B is true." in fb[1] and "A is true." not in fb[1]  # only flagged claims go back to the model


def test_still_flagged_abstains(monkeypatch):
    res, _ = stub_run(monkeypatch, [[BAD], [BAD]])
    assert res["status"] == "abstained" and res["answer"] == pipeline.ABSTAIN and res["verdict"] is None


def test_mitigation_off_keeps_flagged_answer(monkeypatch):
    res, _ = stub_run(monkeypatch, [[BAD]], mitigate=False)
    assert res["status"] == "unmitigated" and res["answer"] == "ans"


def test_no_claims_counts_as_unverifiable(monkeypatch):
    assert pipeline.needs_fix([]) and not pipeline.needs_fix([OK])
