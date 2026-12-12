"""Recall@k and MRR of each retriever on a question file.

Run from the repo root:
  python -m scripts.eval_retrieval                          # original questions, all 3 retrievers
  python -m scripts.eval_retrieval --questions data/questions_paraphrased.jsonl --limit 100
"""
import argparse
import json
import time

from tqdm import tqdm

from groundcheck.config import ROOT, load_config, path, read_jsonl
from groundcheck.metrics import gold_rank, mrr_at_k, recall_at_k
from groundcheck.retrieval import RETRIEVERS, Retriever

KS = (1, 5, 10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/questions.jsonl")
    ap.add_argument("--retrievers", nargs="+", default=list(RETRIEVERS), choices=RETRIEVERS)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    cfg = load_config()
    questions = read_jsonl(ROOT / args.questions)[: args.limit]
    retriever = Retriever(cfg)
    summary = {}
    for name in args.retrievers:
        start, ranks = time.time(), []
        for q in tqdm(questions, desc=name):
            hits = retriever.retrieve(name, q["question"], max(KS))
            ranks.append(gold_rank([h["doc_id"] for h in hits], q["gold_doc_id"]))
        summary[name] = {**{f"recall@{k}": round(recall_at_k(ranks, k), 4) for k in KS},
                         f"mrr@{max(KS)}": round(mrr_at_k(ranks, max(KS)), 4),
                         "ms_per_question": round(1000 * (time.time() - start) / len(questions))}

    print(f"\n{args.questions} ({len(questions)} questions)")
    print(json.dumps(summary, indent=2))
    out = path(cfg, "results_dir") / f"retrieval_{args.questions.split('/')[-1].removesuffix('.jsonl')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
