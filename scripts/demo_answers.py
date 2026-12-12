"""Answer a few questions end-to-end (retrieve -> generate -> parse) and print them.

Run from the repo root:  python -m scripts.demo_answers [--retriever dense] [--model phi4-mini] [-n 5]
"""
import argparse

from groundcheck.config import ROOT, load_config, read_jsonl
from groundcheck.generation import generate
from groundcheck.retrieval import RETRIEVERS, Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="dense", choices=RETRIEVERS)
    ap.add_argument("--model", default=None)
    ap.add_argument("-n", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config()
    model = args.model or cfg["models"]["llms"][0]
    retriever = Retriever(cfg)
    correct = 0
    for q in read_jsonl(ROOT / "data" / "questions.jsonl")[: args.n]:
        hits = retriever.retrieve(args.retriever, q["question"])
        out = generate(q["question"], hits, model, cfg)
        correct += out["verdict"] == q["gold_label"]
        print(f"\nQ: {q['question']}\n{out['answer']}\n"
              f"verdict={out['verdict']} (gold={q['gold_label']}) | cites={out['citations']} | "
              f"gold doc retrieved={q['gold_doc_id'] in [h['doc_id'] for h in hits]} | {out['generation_s']}s")
    print(f"\n{correct}/{args.n} verdicts match gold ({model}, {args.retriever})")


if __name__ == "__main__":
    main()
