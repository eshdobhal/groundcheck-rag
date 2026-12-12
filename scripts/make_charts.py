"""Build results/summary.csv, the five charts, and results/headline.json from the experiment files.

Run from the repo root:  python -m scripts.make_charts
"""
import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from groundcheck.config import ROOT, load_config, path, read_jsonl  # noqa: E402
from groundcheck.summary import aggregate  # noqa: E402

INK, MUTED, SKY, AMBER, RED, GREEN = "#e4e4e7", "#a1a1aa", "#38bdf8", "#f59e0b", "#f87171", "#34d399"
plt.rcParams.update({"figure.facecolor": "#0a0a0a", "axes.facecolor": "#0a0a0a", "savefig.facecolor": "#0a0a0a",
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#3f3f46", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def heatmap(rows, key, title, out, models, retrievers):
    grid = np.array([[next(r[key] for r in rows if r["model"] == m and r["retriever"] == rt) for rt in retrievers] for m in models])
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    im = ax.imshow(grid * 100, cmap="magma_r", vmin=0, vmax=100)
    ax.set_xticks(range(len(retrievers)), retrievers); ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(retrievers)):
            ax.text(j, i, f"{grid[i, j] * 100:.0f}%", ha="center", va="center",
                    color="black" if grid[i, j] < 0.55 else "white", fontweight="bold")
    ax.set_title(title, loc="left", color=INK)
    fig.colorbar(im, ax=ax, fraction=0.04).outline.set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def recall_chart(orig, para, out):
    names = list(orig)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(names)); w = 0.36
    for off, data, label, col in ((-w / 2, orig, "original", SKY), (w / 2, para, "paraphrased", AMBER)):
        vals = [data[n]["recall@5"] for n in names]
        bars = ax.bar(x + off, vals, w, label=label, color=col)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], color=INK, fontsize=9, padding=2)
    ax.set_xticks(x, names); ax.set_ylim(0, 1.1); ax.set_ylabel("Recall@5")
    ax.set_title("Is the gold abstract in the top 5? (1,000 questions)", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def scatter(rows, out):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    colors = {"phi4-mini": SKY, "qwen2.5:1.5b": AMBER, "llama3.2:3b": GREEN}
    for r in rows:
        a0, a1 = r["answers_flagged_first"] * 100, r["verdict_acc_first"] * 100
        ax.scatter(a0, a1, color=colors[r["model"]], s=60, zorder=3)
        ax.annotate(r["retriever"], (a0, a1), textcoords="offset points", xytext=(5, 4), fontsize=8, color=MUTED)
    for m, c in colors.items():
        ax.scatter([], [], color=c, label=m)
    ax.set_xlabel("answers with at least one flagged claim, first draft (%)")
    ax.set_ylabel("verdict accuracy, first draft (%)")
    ax.set_title("Accuracy vs. unsupported content (300 questions per point)", loc="left", color=INK)
    ax.legend(frameon=False); ax.grid(color="#27272a", zorder=0); fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def before_after(rows, out):
    names = [f"{r['model']}\n{r['retriever']}" for r in rows]
    x = np.arange(len(rows)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(x - w, [r["answers_flagged_first"] * 100 for r in rows], w, label="flagged answers, first draft", color=AMBER)
    ax.bar(x, [r["answers_flagged_served"] * 100 for r in rows], w, label="flagged answers, served", color=SKY)
    ax.bar(x + w, [r["abstained"] * 100 for r in rows], w, label="abstained (not served)", color=RED)
    ax.set_xticks(x, names, fontsize=8); ax.set_ylabel("% of questions / served answers")
    ax.set_title("Mitigation: fewer flagged answers, paid for by abstaining", loc="left", color=INK)
    ax.legend(frameon=False, ncols=3, loc="upper right"); fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def confusion(cm, out):
    grid = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(grid, cmap="magma_r")
    ax.set_xticks([0, 1], ["pred faithful", "pred hallucinated"]); ax.set_yticks([0, 1], ["truly faithful", "truly hallucinated"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{grid[i, j]:,}", ha="center", va="center", fontweight="bold",
                    color="white" if grid[i, j] > grid.max() * 0.55 else "black")
    ax.set_title("Checker on HaluEval test (18,000)", loc="left", color=INK, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def paired_bootstrap_ci(a, b, iters=2000, seed=0):
    """95% CI of mean(b - a) over questions, resampling questions (a, b are per-question 0/1 outcomes)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(iters)]
    return float(d.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> None:
    cfg = load_config()
    rdir = path(cfg, "results_dir")
    raw = read_jsonl(rdir / "experiments_questions.jsonl")
    rows = aggregate(raw)
    models, retrievers = cfg["models"]["llms"], ["bm25", "dense", "hybrid"]

    with open(rdir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    heatmap(rows, "answers_flagged_first", "Answers with >=1 flagged claim (first draft)", rdir / "heatmap_hallucination.png", models, retrievers)
    orig = json.loads((rdir / "retrieval_questions.json").read_text())
    para = json.loads((rdir / "retrieval_questions_paraphrased.json").read_text())
    recall_chart(orig, para, rdir / "recall_original_vs_paraphrased.png")
    scatter(rows, rdir / "accuracy_vs_hallucination.png")
    before_after(rows, rdir / "mitigation_before_after.png")
    ck = json.loads((rdir / "checker_eval.json").read_text())
    confusion(ck["halueval_test"]["confusion"], rdir / "checker_confusion.png")

    # Headline: the config with the best first-draft accuracy, with vs without mitigation, same 300 questions.
    best = max(rows, key=lambda r: r["verdict_acc_first"])
    rs = [r for r in raw if r["model"] == best["model"] and r["retriever"] == best["retriever"]]
    before = [r["attempts"][0]["verdict"] == r["gold"] for r in rs]
    after = [r["verdict"] == r["gold"] for r in rs]  # abstaining counts as wrong
    diff, ci = paired_bootstrap_ci(before, after)
    regen = [r["generation_s"] for r in rs if len(r["attempts"]) > 1]
    single = [r["generation_s"] for r in rs if len(r["attempts"]) == 1]
    headline = {**{k: best[k] for k in ("model", "retriever", "n")},
                "answers_flagged_first": best["answers_flagged_first"], "answers_flagged_served": best["answers_flagged_served"],
                "abstained": best["abstained"], "verified": best["verified"], "regenerated": best["regenerated"],
                "acc_first": best["verdict_acc_first"], "acc_abstain_wrong": best["verdict_acc_abstain_wrong"],
                "acc_served": best["verdict_acc_served"], "macro_f1_first": best["verdict_macro_f1_first"],
                "acc_change_abstain_wrong": diff, "acc_change_ci95": ci,
                "gen_s_single_attempt": float(np.mean(single)), "gen_s_with_regeneration": float(np.mean(regen)) if regen else None,
                "mean_gen_s_all": best["generation_s"]}
    (rdir / "headline.json").write_text(json.dumps(headline, indent=1), encoding="utf-8")
    print(json.dumps(headline, indent=1))
    print("wrote", ", ".join(p.name for p in sorted(rdir.glob("*.png"))) + ", summary.csv, headline.json")


if __name__ == "__main__":
    main()
