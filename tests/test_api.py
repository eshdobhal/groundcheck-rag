"""API tests with a stub retriever/checker and a patched generator: no GPU, no Ollama."""
import json

import pytest
from fastapi.testclient import TestClient

from groundcheck import api, pipeline
from groundcheck.config import load_config
from groundcheck.summary import aggregate

CFG = load_config()
HIT = {"chunk_id": "c1", "doc_id": "d1", "text": "Aspirin lowers fever.", "score": 0.9, "rrf_score": 0.1}
OK = {"claim": "Aspirin lowers fever.", "label": "supported", "entailment": 0.99, "contradiction": 0.0, "evidence": "x"}
BAD = {"claim": "Aspirin cures cancer.", "label": "unsupported", "entailment": 0.01, "contradiction": 0.0, "evidence": "x"}


class StubRetriever:
    def retrieve(self, name, question, k=None):
        return [dict(HIT)]


def attempt(claims):
    return {"answer": "ans", "verdict": "yes", "citations": [1], "generation_s": 0.1, "check_s": 0.05, "claims": claims}


@pytest.fixture
def client():
    return TestClient(api.create_app(CFG, retriever=StubRetriever(), checker=object()))


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_configs_lists_grid(client):
    body = client.get("/configs").json()
    assert body["retrievers"] == ["bm25", "dense", "hybrid"] and "phi4-mini" in body["models"]


def test_health_reports_loaded(client):
    assert client.get("/health").json()["models_loaded"] is True


def test_ask_streams_events_in_order(client, monkeypatch):
    seq = iter([attempt([BAD, BAD]), attempt([OK])])
    monkeypatch.setattr(pipeline, "answer_once", lambda *a, **k: next(seq))
    r = client.post("/ask", json={"question": "Does aspirin lower fever?"})
    names = [e for e, _ in parse_sse(r.text)]
    assert names == ["retrieval", "attempt", "regenerating", "attempt", "final"]
    final = parse_sse(r.text)[-1][1]
    assert final["status"] == "regenerated" and final["attempts"] == 2
    assert "rrf_score" not in parse_sse(r.text)[0][1]["hits"][0]  # hits are slimmed for the wire


def test_ask_rejects_unknown_retriever(client):
    assert client.post("/ask", json={"question": "Does aspirin lower fever?", "retriever": "nope"}).status_code == 400


def test_ask_rejects_short_question(client):
    assert client.post("/ask", json={"question": "a"}).status_code == 422


def test_aggregate_rates():
    rows = [{"model": "m", "retriever": "r", "gold": "yes", "gold_retrieved": True, "status": "verified",
             "verdict": "yes", "generation_s": 2.0,
             "attempts": [{"verdict": "yes", "claims": [{"label": "supported"}, {"label": "unsupported"}]}]},
            {"model": "m", "retriever": "r", "gold": "no", "gold_retrieved": False, "status": "abstained",
             "verdict": None, "generation_s": 4.0,
             "attempts": [{"verdict": "yes", "claims": [{"label": "unsupported"}]}]}]
    [a] = aggregate(rows)
    assert a["n"] == 2 and a["abstained"] == 0.5 and a["flag_rate_first"] == pytest.approx(2 / 3)
    assert a["flag_rate_served"] == 0.5 and a["verdict_acc_served"] == 1.0 and a["verdict_acc_first"] == 0.5


def test_ask_passes_threshold_override(client, monkeypatch):
    seen = {}

    def fake_stream(q, hits, model, cfg, checker, mitigate, thresholds):
        seen["t"] = thresholds
        yield "final", {"status": "verified", "answer": "a", "verdict": "yes", "claims": [], "attempts": [1]}

    monkeypatch.setattr(pipeline, "stream", fake_stream)
    client.post("/ask", json={"question": "Does aspirin lower fever?", "tau_entail": 0.5})
    assert seen["t"][0] == 0.5 and seen["t"][1] == 0.98  # unset slider falls back to config
