# GroundCheck

**A RAG system that checks its own answers: it answers biomedical questions from PubMed abstracts, splits the answer into claims, tests each claim against the retrieved evidence with an NLI model, and regenerates or abstains when too many claims are unsupported.**

![demo](docs/demo.gif)

> Demo GIF: record it with the shot list in [docs/DEMO_AND_PITCH.md](docs/DEMO_AND_PITCH.md) and save it as `docs/demo.gif`.

Everything runs locally and for free: a 6 GB laptop GPU, Ollama, open models, open datasets.

## Headline numbers

Measured on 300 PubMedQA questions per config, 9 configs (3 retrievers x 3 LLMs). Details in [results/RESULTS.md](results/RESULTS.md).

| What | Result |
|---|---|
| Dense retrieval, gold abstract in top 5 | **98%** (BM25 95%, hybrid 97%); on paraphrased questions dense 95%, BM25 70% |
| Best answer accuracy (llama3.2:3b + dense) | **65%** yes/no/maybe; always answering "yes" gives 58% |
| Claim checker, HaluEval (18,000 answers) | precision 0.64, recall 0.70, F1 0.67 (flag-everything F1 is 0.67) |
| Claims flagged on first draft | 52 to 69% depending on model; many are false alarms |
| Mitigation (llama3.2:3b + dense) | flagged claims 68% to 37%, but it abstains on 51% of questions and accuracy of served answers stays at 64%; counting abstentions as wrong it drops 65% to 31% |
| Peak VRAM, retriever + checker (excluding Ollama) | 2.2 GB |

The honest summary: the pipeline works end to end and the retrieval results are strong, but the NLI checker is too
strict on PubMed text, so mitigation mostly turns flagged answers into abstentions. The error analysis shows why.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Retrieve top 5}
    R -->|bm25 / dense / hybrid+rerank| G[Generate with Ollama<br/>cites passages, ends with a verdict]
    G --> S[Split into atomic claims]
    S --> N[NLI check per claim<br/>premise = 3-sentence windows of the passages]
    N --> L{More than half the<br/>claims flagged?}
    L -->|no| A[Answer + per-claim labels + evidence]
    L -->|yes, first time| F[Regenerate once, listing the flagged claims]
    F --> S
    L -->|yes, second time| X[Abstain: not enough evidence]
```

A claim is **supported** if the best window entails it with probability at least tau_e (0.17), **contradicted** if
any window contradicts it with probability at least tau_c (0.98), otherwise **unsupported**. Thresholds were tuned on a
held-out HaluEval slice, never on test data.

## Results

![heatmap](results/heatmap_hallucination.png)
![recall](results/recall_original_vs_paraphrased.png)
![scatter](results/accuracy_vs_hallucination.png)
![mitigation](results/mitigation_before_after.png)
![confusion](results/checker_confusion.png)

Full grid table: [results/RESULTS.md](results/RESULTS.md). Raw numbers: [results/summary.csv](results/summary.csv).

## Key findings

1. Retrieval is not the bottleneck: the gold abstract is in the top 5 for 94 to 98% of questions.
2. Dense retrieval beats BM25 and the reranked hybrid, and is 50x faster than hybrid. Paraphrasing breaks BM25, not dense.
3. The LLM matters more than the retriever (up to 40 accuracy points vs 2 to 5), and only one of three models beats the always-"yes" baseline.
4. The checker flags over half of first-draft claims, including claims the abstract states directly. Causes: strict NLI on unstated details, and contradictions drawn from a different retrieved study.
5. Mitigation is a coverage-versus-flag-rate trade-off. It rarely repairs an answer.

## Quickstart (Windows, PowerShell)

Needs Python 3.10, Node 20+, [Ollama](https://ollama.com), and an NVIDIA GPU (CPU works by editing `config.yaml`).

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt
ollama pull phi4-mini; ollama pull qwen2.5:1.5b; ollama pull llama3.2:3b
python -m scripts.build_data; python -m scripts.build_index
python -m uvicorn groundcheck.api:app --port 8000
```
In a second terminal:
```powershell
cd frontend; npm install; npm run dev
```
Open http://localhost:5173. Optional: `pytest` (37 tests), `python -m scripts.run_experiments --limit 20` (dry run),
`python -m scripts.make_charts` (charts and `results/summary.csv`).

## Project layout

```
groundcheck/   core library: retrieval, generation, claims, checker, pipeline (mitigation), api, summary, metrics
scripts/       build_data, build_index, eval_retrieval, paraphrase_questions, eval_checker, run_experiments, make_charts
frontend/      React + Vite + TypeScript + Tailwind + shadcn/ui
data/          README.md (generated JSONL and indexes are git-ignored)
results/       experiments, summary.csv, charts, RESULTS.md
tests/         37 pytest tests (no GPU or Ollama needed)
config.yaml    every tunable; LICENSES.md every dependency's license
```

## Limitations

- The checker is a general-domain NLI model and is too strict on biomedical text; treat flags as "look here", not proof.
- On HaluEval its F1 equals the trivial flag-everything baseline; on RAGTruth it is about 0.10 F1 better.
- PubMedQA labels come from the withheld conclusion, so accuracy cannot approach 100%.
- Single run per config, 300 questions: differences under about 6 points are noise.
- The checker both flags claims and judges the mitigation, so "flagged after mitigation" is partly circular.
- Three small models (1.5B to 3.8B). Not medical advice: this is a research demo.

## Licenses and credits

GroundCheck's own code is released under the [MIT License](LICENSE). Every dependency, model and dataset license is recorded
and checked in [LICENSES.md](LICENSES.md): models phi4-mini (MIT), Qwen2.5-1.5B (Apache-2.0), Llama 3.2 (Llama community
license, "Built with Llama"), bge-small and bge-reranker-base (MIT), nli-deberta-v3-base (Apache-2.0); datasets PubMedQA, HaluEval and RAGTruth (MIT).

## Citations

- Jin, Q., Dhingra, B., Liu, Z., Cohen, W., Lu, X. *PubMedQA: A Dataset for Biomedical Research Question Answering.* EMNLP-IJCNLP 2019.
- Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y., Wen, J.-R. *HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models.* EMNLP 2023.
- Niu, C., et al. *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.* ACL 2024.
