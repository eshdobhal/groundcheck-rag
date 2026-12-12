"""Three retrievers over the chunk index: bm25, dense (FAISS), hybrid (RRF of both + cross-encoder rerank)."""
import re

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from groundcheck.config import load_config, path, read_jsonl

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # required by bge for queries
RETRIEVERS = ("bm25", "dense", "hybrid")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank). Ignores raw scores,
    so BM25 and cosine scores (different scales) can be combined safely."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class Retriever:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        index_dir = path(self.cfg, "index_dir")
        self.chunks = read_jsonl(index_dir / "chunks.jsonl")
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        emb = np.load(index_dir / "embeddings.npy")
        self.faiss = faiss.IndexFlatIP(emb.shape[1])  # exact search; inner product == cosine on unit vectors
        self.faiss.add(emb)
        self.embedder = SentenceTransformer(self.cfg["models"]["embedder"], device=self.cfg["device"]["embedder"])
        self._reranker = None  # loaded lazily: only the hybrid retriever needs it

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            dev = self.cfg["device"]["reranker"]
            kwargs = {"torch_dtype": torch.float16} if self.cfg["device"]["fp16"] and dev == "cuda" else {}
            self._reranker = CrossEncoder(self.cfg["models"]["reranker"], device=dev, max_length=512,
                                          model_kwargs=kwargs)
        return self._reranker

    def _bm25_ids(self, question: str, n: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(question))
        top = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in top]

    def _dense_ids(self, question: str, n: int) -> list[tuple[int, float]]:
        q = self.embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)
        scores, ids = self.faiss.search(q, n)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def retrieve(self, name: str, question: str, k: int | None = None) -> list[dict]:
        k = k or self.cfg["retrieval"]["k"]
        n = self.cfg["retrieval"]["candidates"]
        if name == "bm25":
            ranked = self._bm25_ids(question, k)
            return [self._hit(i, score=s) for i, s in ranked]
        if name == "dense":
            ranked = self._dense_ids(question, k)
            return [self._hit(i, score=s) for i, s in ranked]
        if name == "hybrid":
            return self._hybrid(question, k, n)
        raise ValueError(f"unknown retriever {name!r}; choose from {RETRIEVERS}")

    def _hybrid(self, question: str, k: int, n: int) -> list[dict]:
        fused = rrf([[i for i, _ in self._bm25_ids(question, n)],
                     [i for i, _ in self._dense_ids(question, n)]], self.cfg["retrieval"]["rrf_k"])[:n]
        pairs = [(question, self.chunks[i]["text"]) for i, _ in fused]
        rerank = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        order = np.argsort(-rerank)[:k]
        return [self._hit(fused[j][0], score=float(rerank[j]), rrf_score=fused[j][1], rerank_score=float(rerank[j]))
                for j in order]

    def _hit(self, idx: int, **scores) -> dict:
        c = self.chunks[idx]
        return {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "text": c["text"], **scores}
