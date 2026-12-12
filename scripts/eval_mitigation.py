"""Before/after mitigation on N questions. One run gives both: attempt 0 is 'before', the final result is 'after'.

Run from the repo root:  python -m scripts.eval_mitigation [--retriever dense] [--model phi4-mini] [-n 50]
"""
import argparse
import json
import random

from groundcheck.checker import NLIChecker
from groundcheck.config import ROOT, load_config, path, read_jsonl
from groundcheck.pipeline import run
from groundcheck.retrieval import RETRIEVERS, Retriever
from tqdm import tqdm


def unsupported_rate(claim_lists: list[list[dict]]) -> float:
    claims = [c for cl in claim_lists for c in cl]
    return sum(c["label"] != "supported" for c in claims) / max(1, len(claims))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="dense", choices=RETRIEVERS)
    ap.add_argument("--model", default=None)
    ap.add_argument("-n", type=int, default=50)
    args = ap.parse_args()

    cfg = load_config()
    model = args.model or cfg["models"]["llms"][0]
    qs = random.Random(cfg["seed"]).sample(read_jsonl(ROOT / "data" / "questions.jsonl"), args.n)
    retriever, checker = Retriever(cfg), NLIChecker(cfg)

    runs = []
    for q in tqdm(qs, desc="questions"):
        res = run(q["question"], retriever.retrieve(args.retriever, q["question"]), model, cfg, checker)
        res["gold"] = q["gold_label"]
        runs.append(res)

    before = [r["attempts"][0] for r in runs]
    served = [r for r in runs if r["status"] != "abstained"]
    n = len(runs)
    n_flag_before = sum(any(c["label"] != "supported" for c in a["claims"]) or not a["claims"] for a in before)
    n_flag_after = sum(any(c["label"] != "supported" for c in r["claims"]) or not r["claims"] for r in served)
    acc_before = sum(a["verdict"] == r["gold"] for a, r in zip(before, runs)) / n
    acc_served = sum(r["verdict"] == r["gold"] for r in served) / max(1, len(served))
    status = {s: sum(r["status"] == s for r in runs) for s in ("verified", "regenerated", "abstained")}
    summary = {
        "model": model, "retriever": args.retriever, "n": n, "status": status,
        "answers_with_flagged_claims": {"before": n_flag_before, "after_served": n_flag_after, "served": len(served)},
        "claim_unsupported_rate": {"before": round(unsupported_rate([a["claims"] for a in before]), 3),
                                   "after_served": round(unsupported_rate([r["claims"] for r in served]), 3)},
        "verdict_accuracy": {"before_all": round(acc_before, 3), "after_served_only": round(acc_served, 3)},
        "extra_generation_s_per_q": round(sum(r["attempts"][1]["generation_s"] for r in runs if len(r["attempts"]) > 1) / n, 2),
    }
    print(json.dumps(summary, indent=2))
    out = path(cfg, "results_dir") / f"mitigation_{model.replace(':', '_')}_{args.retriever}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    slim = [{"question": r["question"], "gold": r["gold"], "status": r["status"],
             "attempts": [{"answer": a["answer"], "verdict": a["verdict"],
                           "claims": [{k: c[k] for k in ("claim", "label", "entailment", "contradiction")} for c in a["claims"]]}
                          for a in r["attempts"]]} for r in runs]
    out.write_text(json.dumps({"summary": summary, "runs": slim}, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
