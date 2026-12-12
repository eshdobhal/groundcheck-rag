import re

from groundcheck.chunking import chunk_text
from groundcheck.metrics import gold_rank, mrr_at_k, recall_at_k
from groundcheck.retrieval import rrf


def word_offsets(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


def test_short_text_is_one_chunk():
    text = "a b c"
    assert chunk_text(text, word_offsets(text), size=10, overlap=0.2) == [text]


def test_chunks_overlap_and_cover_everything():
    text = " ".join(f"w{i}" for i in range(20))
    chunks = chunk_text(text, word_offsets(text), size=10, overlap=0.5)  # step 5
    assert [c.split()[0] for c in chunks] == ["w0", "w5", "w10"]
    assert all(len(c.split()) <= 10 for c in chunks)
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]  # overlap is real
    assert chunks[-1].endswith("w19")


def test_rrf_rewards_agreement():
    fused = dict(rrf([[1, 2, 3], [3, 2, 9]], k=60))
    assert fused[2] > fused[1] and fused[3] > fused[1]  # in both lists beats in one
    assert fused[2] == 1 / 62 + 1 / 62


def test_rrf_orders_descending():
    ids = [i for i, _ in rrf([["a", "b"], ["b", "a"], ["b", "c"]])]
    assert ids[0] == "b"


def test_metrics():
    ranks = [1, 3, None, 12]
    assert recall_at_k(ranks, 5) == 0.5
    assert recall_at_k(ranks, 1) == 0.25
    assert mrr_at_k(ranks, 10) == (1 + 1 / 3) / 4


def test_gold_rank():
    assert gold_rank(["x", "y", "x"], "y") == 2
    assert gold_rank(["x"], "z") is None
