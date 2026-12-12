"""Resumable experiment grid: retrievers x LLMs, each question through the full pipeline (with mitigation).

One row per (retriever, model, question) is appended to results/experiments_<questions>.jsonl and flushed, so a
crash or Ctrl+C loses at most one question; re-running the same command skips rows that already exist.
Attempt 0 of every row is the un-mitigated answer, so one run yields both 'before' and 'after'.

Run from the repo root:
  python -m scripts.run_experiments --limit 20                                   # dry run, all 9 configs
  python -m scripts.run_experiments --configs dense/phi4-mini,hybrid/llama3.2:3b
  python -m scripts.run_experiments --questions data/questions_paraphrased.jsonl  # full grid, paraphrased
"""
import argparse
import json
import random

import torch
from tqdm import tqdm

from groundcheck.checker import NLIChecker
from groundcheck.config import ROOT, load_config, path, read_jsonl
from groundcheck.pipeline import run
from groundcheck.retrieval import RETRIEVERS, Retriever


def parse_configs(spec: str | None, retrievers: tuple, models: list[str]) -> list[tuple[str, str]]:
    """'dense/phi4-mini,bm25/qwen2.5:1.5b' -> [(retriever, model)]; None -> the full grid.
    '/' separates the two because model tags themselves contain ':'."""
    if not spec:
        return [(r, m) for m in models for r in retrievers]  # model-major: Ollama loads each model once
    out = []
    for item in spec.split(","):
        r, _, m = item.strip().partition("/")
        if r not in retrievers or m not in models:
            raise ValueError(f"bad config {item!r}; retrievers={retrievers}, models={models}")
        out.append((r, m))
    return out


def load_cache(file) -> dict:
    return {(r["retriever"], r["question"]): r["hits"] for r in read_jsonl(file)} if file.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/questions.jsonl")
    ap.add_argument("--configs", default=None, help="retriever/model pairs, comma separated (default: full grid)")
    ap.add_argument("--limit", type=int, default=None, help="first N questions of the seeded shuffle")
    args = ap.parse_args()

    cfg = load_config()
    qfile = ROOT / args.questions
    questions = read_jsonl(qfile)
    random.Random(cfg["seed"]).shuffle(questions)  # fixed order so --limit N is always the same prefix
    questions = questions[: args.limit]
    configs = parse_configs(args.configs, RETRIEVERS, cfg["models"]["llms"])

    out_file = path(cfg, "results_dir") / f"experiments_{qfile.stem}.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["retriever"], r["model"], r["qid"]) for r in read_jsonl(out_file)} if out_file.exists() else set()
    todo = [(r, m, q) for r, m in configs for q in questions if (r, m, q["qid"]) not in done]
    print(f"{len(configs)} configs x {len(questions)} questions; {len(done)} already done, {len(todo)} to run")
    if not todo:
        return

    cache_file = path(cfg, "cache_dir") / "retrieval.jsonl"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(cache_file)
    retriever, checker = Retriever(cfg), NLIChecker(cfg)

    with open(out_file, "a", encoding="utf-8") as out, open(cache_file, "a", encoding="utf-8") as cf:
        for r_name, model, q in tqdm(todo, desc="runs", smoothing=0.05):  # tqdm shows the ETA
            key = (r_name, q["question"])
            if key not in cache:  # retrieval does not depend on the LLM, so compute it once per (retriever, question)
                cache[key] = retriever.retrieve(r_name, q["question"])
                cf.write(json.dumps({"retriever": r_name, "question": q["question"], "hits": cache[key]}) + "\n")
                cf.flush()
            hits = cache[key]
            res = run(q["question"], hits, model, cfg, checker)
            row = {"retriever": r_name, "model": model, "qid": q["qid"], "question": q["question"],
                   "gold": q["gold_label"], "gold_retrieved": q["gold_doc_id"] in [h["doc_id"] for h in hits],
                   "status": res["status"], "verdict": res["verdict"],
                   "generation_s": round(sum(a["generation_s"] for a in res["attempts"]), 2),
                   "attempts": [{"answer": a["answer"], "verdict": a["verdict"],
                                 "claims": [{k: c[k] for k in ("claim", "label", "entailment", "contradiction")}
                                            for c in a["claims"]]} for a in res["attempts"]]}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

    if torch.cuda.is_available():
        print(f"peak torch VRAM (retriever + checker, excludes Ollama): {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print(f"saved {out_file}")


if __name__ == "__main__":
    main()
