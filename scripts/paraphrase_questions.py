"""Reword every PubMedQA question with a local LLM so retrieval can't lean on title-copied wording.

Run from the repo root:  python -m scripts.paraphrase_questions [--limit N]
Resumable: questions already in the output file are skipped.
"""
import argparse
import json

import requests
from tqdm import tqdm

from groundcheck.config import load_config, path, read_jsonl

PROMPT = (
    "Rewrite the following biomedical research question so it keeps exactly the same meaning "
    "but uses clearly different wording. Use synonyms and a different sentence structure; do not reuse "
    "long phrases from the original. Keep it a single question. Output ONLY the rewritten question.\n\n"
    "Question: {q}"
)


def paraphrase(q: str, cfg: dict) -> str:
    r = requests.post(
        f"{cfg['models']['ollama_url']}/api/chat",
        json={"model": cfg["paraphrase_model"], "stream": False,
              "messages": [{"role": "user", "content": PROMPT.format(q=q)}],
              "options": {"temperature": 0, "seed": cfg["seed"], "num_predict": 100}},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip().strip('"')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = load_config()
    data = path(cfg, "data_dir")
    out = data / "questions_paraphrased.jsonl"
    done = {r["qid"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [q for q in read_jsonl(data / "questions.jsonl") if q["qid"] not in done][: args.limit]
    with open(out, "a", encoding="utf-8") as f:
        for q in tqdm(todo, desc="paraphrasing"):
            row = {**q, "original_question": q["question"], "question": paraphrase(q["question"], cfg)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()  # append immediately so a crash loses nothing


if __name__ == "__main__":
    main()
