"""Tune the NLI thresholds on HaluEval *dev*, then report checker quality on HaluEval *test* and RAGTruth QA *test*.

Run from the repo root:  python -m scripts.eval_checker [--limit N]
Writes results/checker_eval.json (thresholds, P/R/F1, confusion matrices).
"""
import argparse
import json
import random

import numpy as np
from tqdm import tqdm

from groundcheck.checker import NLIChecker
from groundcheck.claims import extract_claims
from groundcheck.config import load_config, path, read_jsonl
from groundcheck.metrics import binary_report

# HaluEval answers are short phrases ("Arthur's Magazine"); NLI needs a statement,
# so we compare two ways of building the hypothesis, chosen on dev only.
HYPOTHESES = {
    "answer": lambda r: r["answer"],
    "question+answer": lambda r: f"{r['question']} {r['answer']}",
    "template": lambda r: f"The answer to the question \"{r['question']}\" is: {r['answer']}",
}


def halu_scores(checker: NLIChecker, rows: list[dict], make_hyp, desc: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = checker.probs([r["knowledge"] for r in rows], [make_hyp(r) for r in tqdm(rows, desc=desc)])
    return (np.array([x["entailment"] for x in p]), np.array([x["contradiction"] for x in p]),
            np.array([r["hallucinated"] for r in rows]))


def tune_entail(entail: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    """tau_e = threshold that maximises hallucination-F1, where flagged = (entailment < tau_e)."""
    best = max(np.arange(0.05, 1.0, 0.01), key=lambda t: binary_report(y.tolist(), (entail < t).astype(int).tolist())["f1"])
    return round(float(best), 2), binary_report(y.tolist(), (entail < best).astype(int).tolist())


def tune_contra(entail, contra, y, tau_e: float, min_precision: float = 0.95) -> float:
    """tau_c = lowest threshold at which 'contradicted' is >= 95% precise among flagged dev rows.
    It only decides the label *name* (contradicted vs unsupported); both are flagged either way."""
    flagged = entail < tau_e
    for t in np.arange(0.05, 1.0, 0.01):
        sel = flagged & (contra >= t)
        if sel.sum() >= 20 and y[sel].mean() >= min_precision:
            return round(float(t), 2)
    return 0.9


def fp16_vs_fp32(cfg: dict, rows: list[dict], make_hyp) -> float:
    """Sanity check that half precision doesn't change the scores meaningfully."""
    prem, hyp = [r["knowledge"] for r in rows], [make_hyp(r) for r in rows]
    half = np.array([x["entailment"] for x in NLIChecker(cfg).probs(prem, hyp)])
    cfg32 = {**cfg, "device": {**cfg["device"], "fp16": False}}
    full = np.array([x["entailment"] for x in NLIChecker(cfg32).probs(prem, hyp)])
    return float(np.abs(half - full).max())


def ragtruth_scores(checker: NLIChecker, rows: list[dict], desc: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Response level: min entailment over its claims (the weakest claim decides) and max contradiction.
    A response is flagged iff some claim has entailment < tau_e, so one scoring pass serves every threshold."""
    min_e, max_c, y = [], [], []
    for r in tqdm(rows, desc=desc):
        claims = extract_claims(r["response"])
        s = checker.score_claims(claims, [r["source_info"]["passages"]], with_evidence=False)
        min_e.append(min((x["entailment"] for x in s), default=1.0))  # no checkable claims -> nothing to flag
        max_c.append(max((x["contradiction"] for x in s), default=0.0))
        y.append(r["hallucinated"])
    return np.array(min_e), np.array(max_c), np.array(y)


def ragtruth_report(min_e, y, tau_e: float) -> dict:
    return {"n": len(y), "flagged_share": round(float((min_e < tau_e).mean()), 3),
            **binary_report(y.tolist(), (min_e < tau_e).astype(int).tolist())}


def eval_ragtruth(checker: NLIChecker, halu_tau: tuple[float, float], limit: int | None) -> tuple[dict, dict]:
    rows = [r for r in read_jsonl(path(checker.cfg, "data_dir") / "ragtruth.jsonl") if r["task_type"] == "QA"]
    train = [r for r in rows if r["split"] == "train"]
    train = random.Random(checker.cfg["seed"]).sample(train, min(len(train), 1500))[:limit]
    test = [r for r in rows if r["split"] == "test"][:limit]

    e, c, y = ragtruth_scores(checker, train, "ragtruth QA train (tuning)")
    tau_e, _ = tune_entail(e, y)
    rag_tau = (tau_e, tune_contra(e, c, y, tau_e))
    te, _, ty = ragtruth_scores(checker, test, "ragtruth QA test")
    report = {"halueval_thresholds": {"tau_entail": halu_tau[0], **ragtruth_report(te, ty, halu_tau[0])},
              "ragtruth_thresholds": {"tau_entail": rag_tau[0], "tau_contra": rag_tau[1],
                                      **ragtruth_report(te, ty, rag_tau[0])}}
    return report, {"tau_entail": rag_tau[0], "tau_contra": rag_tau[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="cap rows per set for a quick run")
    args = ap.parse_args()
    cfg = load_config()
    checker = NLIChecker(cfg)
    halu = read_jsonl(path(cfg, "data_dir") / "halueval_qa.jsonl")
    dev = [r for r in halu if r["split"] == "dev"][: args.limit]
    test = [r for r in halu if r["split"] == "test"][: args.limit]

    # 1) choose the hypothesis format and tau_e on dev
    tuned = {}
    for name, make_hyp in HYPOTHESES.items():
        e, c, y = halu_scores(checker, dev, make_hyp, f"dev [{name}]")
        tau_e, rep = tune_entail(e, y)
        tuned[name] = {"tau_entail": tau_e, "dev_f1": rep["f1"], "entail": e, "contra": c, "y": y}
        print(f"dev [{name}]: tau_e={tau_e}  F1={rep['f1']}")
    fmt = max(tuned, key=lambda n: tuned[n]["dev_f1"])
    t = tuned[fmt]
    tau_e = t["tau_entail"]
    tau_c = tune_contra(t["entail"], t["contra"], t["y"], tau_e)
    print(f"chosen hypothesis format: {fmt} | tau_entail={tau_e} | tau_contra={tau_c}")

    # 2) report on held-out test sets with those thresholds
    e, _, y = halu_scores(checker, test, HYPOTHESES[fmt], "halueval test")
    report = {"hypothesis_format": fmt, "tau_entail": tau_e, "tau_contra": tau_c,
              "dev_f1_by_format": {n: tuned[n]["dev_f1"] for n in tuned},
              "halueval_test": {"n": len(test), **binary_report(y.tolist(), (e < tau_e).astype(int).tolist())}}
    report["ragtruth_qa_test"], report["ragtruth_tuned_thresholds"] = eval_ragtruth(checker, (tau_e, tau_c), args.limit)
    report["fp16_vs_fp32_max_entail_diff"] = round(fp16_vs_fp32(cfg, dev[:200], HYPOTHESES[fmt]), 5)

    out = path(cfg, "results_dir") / "checker_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
