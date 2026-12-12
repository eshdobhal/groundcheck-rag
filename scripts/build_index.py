"""Chunk the corpus, embed every chunk, save to data/index/. Prints chunk-length statistics.

Run from the repo root:  python -m scripts.build_index
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from groundcheck.chunking import chunk_text, token_offsets
from groundcheck.config import load_config, path, read_jsonl, write_jsonl


def describe(name: str, values: list[int]) -> None:
    v = np.array(values)
    print(f"{name}: mean {v.mean():.0f} | median {np.median(v):.0f} | p95 {np.percentile(v, 95):.0f} | max {v.max()}")


def main() -> None:
    cfg = load_config()
    out = path(cfg, "index_dir")
    tok = AutoTokenizer.from_pretrained(cfg["models"]["embedder"])
    tok.model_max_length = 1_000_000  # we do our own windowing; silence the 512-token warning
    size, overlap = cfg["retrieval"]["chunk_tokens"], cfg["retrieval"]["chunk_overlap"]

    chunks, doc_tokens, chunk_tokens = [], [], []
    for doc in read_jsonl(path(cfg, "data_dir") / "corpus.jsonl"):
        offs = token_offsets(tok, doc["text"])  # index `text` only, never the question (it would leak the query)
        doc_tokens.append(len(offs))
        for j, text in enumerate(chunk_text(doc["text"], offs, size, overlap)):
            chunks.append({"chunk_id": f"{doc['doc_id']}#{j}", "doc_id": doc["doc_id"], "text": text})
            chunk_tokens.append(min(size, len(offs) - j * int(size * (1 - overlap))))

    write_jsonl(chunks, out / "chunks.jsonl")
    print(f"{len(doc_tokens):,} docs -> {len(chunks):,} chunks (chunk={size} tokens, overlap={overlap:.0%})")
    describe("abstract length (tokens)", doc_tokens)
    describe("chunk length (tokens)  ", chunk_tokens)
    single = sum(t <= size for t in doc_tokens) / len(doc_tokens)
    print(f"abstracts that fit in one chunk: {single:.1%}")

    model = SentenceTransformer(cfg["models"]["embedder"], device=cfg["device"]["embedder"])
    emb = model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True,
                       show_progress_bar=True).astype("float32")
    np.save(out / "embeddings.npy", emb)  # cached: re-embedding is only needed if chunking changes
    print("embeddings:", emb.shape)


if __name__ == "__main__":
    main()
