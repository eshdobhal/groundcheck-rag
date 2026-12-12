"""Pull candidate failures for the manual error analysis (phi4-mini + dense by default).

Automatic buckets are only a first sort; every case that goes into RESULTS.md was read by hand.
Run from the repo root:  python -m scripts.error_cases [--model phi4-mini] [--retriever dense] [--per-bucket 6]
"""
import argparse
import json
import re

from groundcheck.config import load_config, path, read_jsonl

STOP = set("the a an of in on to and or for with was were is are be by as at that this from it its their than not no".split())


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def overlap(claim: str, passages: list[str]) -> float:
    """Share of the claim's content words that appear in the best-matching retrieved passage."""
    cw = words(claim)
    return max((len(cw & words(p)) / len(cw) for p in passages), default=0.0) if cw else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="phi4-mini")
    ap.add_argument("--retriever", default="dense")
    ap.add_argument("--per-bucket", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    rows = [r for r in read_jsonl(path(cfg, "results_dir") / "experiments_questions.jsonl")
            if r["model"] == args.model and r["retriever"] == args.retriever]
    cache = {(r["retriever"], r["question"]): r["hits"] for r in read_jsonl(path(cfg, "cache_dir") / "retrieval.jsonl")}
    buckets: dict[str, list[dict]] = {k: [] for k in
        ("retrieval_miss", "wrong_verdict_gold_retrieved", "flagged_high_overlap", "flagged_low_overlap", "regen_unchanged", "abstained_but_first_verdict_right")}
    for r in rows:
        texts = [h["text"] for h in cache[(args.retriever, r["question"])]]
        a0 = r["attempts"][0]
        case = {"question": r["question"], "gold": r["gold"], "verdict_first": a0["verdict"], "status": r["status"],
                "gold_retrieved": r["gold_retrieved"], "answer": a0["answer"], "passages": [t[:700] for t in texts[:2]]}
        if not r["gold_retrieved"] and a0["verdict"] != r["gold"]:
            buckets["retrieval_miss"].append(case)
        elif r["gold_retrieved"] and a0["verdict"] != r["gold"] and r["status"] == "verified":
            buckets["wrong_verdict_gold_retrieved"].append(case)
        for c in a0["claims"]:
            if c["label"] != "supported":
                ov = overlap(c["claim"], texts)
                buckets["flagged_high_overlap" if ov >= 0.8 else "flagged_low_overlap"].append(
                    {**case, "claim": c["claim"], "label": c["label"], "entailment": c["entailment"], "overlap": round(ov, 2)})
        if r["status"] == "abstained" and a0["verdict"] == r["gold"]:
            buckets["abstained_but_first_verdict_right"].append(case)
        if len(r["attempts"]) > 1 and {c["claim"] for c in r["attempts"][1]["claims"]} & {c["claim"] for c in a0["claims"] if c["label"] != "supported"}:
            buckets["regen_unchanged"].append({**case, "flagged_kept": sorted({c["claim"] for c in r["attempts"][1]["claims"]} & {c["claim"] for c in a0["claims"] if c["label"] != "supported"})})
    sizes = {k: len(v) for k, v in buckets.items()}
    print("bucket sizes:", json.dumps(sizes))
    out = path(cfg, "results_dir") / "error_cases.json"
    out.write_text(json.dumps({"sizes": sizes, **{k: v[: args.per_bucket] for k, v in buckets.items()}}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
