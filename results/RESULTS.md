# GroundCheck: results

All numbers come from files in this folder (`experiments_questions.jsonl`, `summary.csv`, `checker_eval.json`,
`retrieval_*.json`) and can be regenerated with `python -m scripts.make_charts`.
Setup: 20,000 PubMed abstracts, 300 PubMedQA questions per config (seeded sample of the 1,000 evaluation questions),
top-5 passages, temperature 0, seed 42, RTX 3050 6 GB.

**Definitions.** *Flagged claim* = a claim the checker labels unsupported or contradicted. *First draft* = the
un-mitigated answer. *Served* = the answers the user actually sees (abstentions removed). Verdict accuracy compares the
model's final yes/no/maybe with the PubMedQA label. The label comes from the paper's conclusion, which is **not** in the
abstract text we index, so accuracy has a ceiling well below 100%.

## 1. Headline: the checker is the interesting part, the mitigation is a trade-off

| Metric (llama3.2:3b + dense, 300 q) | Without mitigation | With mitigation |
|---|---|---|
| Claims flagged | 68% | 37% (of served answers) |
| Answers with at least one flagged claim | 97% | 86% (of served answers) |
| Questions answered | 100% | 49% (51% abstained) |
| Verdict accuracy, abstain counted as wrong | 65% | 31% (change -33 pts, 95% CI -39 to -28) |
| Verdict accuracy, only the answers served | 65% | 64% |
| Mean generation time | 5.9 s (one attempt) | 11.3 s when a retry happens; 9.7 s average |

Reading: mitigation removes about half of the flagged claims **because it refuses to answer half the questions**, not
because the model repairs its answers (19% of questions were fixed by regeneration, 51% abstained). The accuracy of
the answers that are served does not improve (65% to 64%). I would not describe this as "reduced hallucination by X%".
It is a coverage-versus-flag-rate dial.

## 2. Full grid (300 questions per row)

| model | retriever | gold in top-5 | verified | fixed by regen | abstained | claims unsupported | claims contradicted | answers with a flag (1st → served) | accuracy (1st draft) | macro-F1 | accuracy when served | gen s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3.2:3b | bm25 | 94% | 30% | 21% | 49% | 46% | 22% | 97% → 90% | 60% | 0.44 | 64% | 9.7 |
| llama3.2:3b | dense | 98% | 31% | 19% | 51% | 45% | 23% | 97% → 86% | 65% | 0.48 | 64% | 9.7 |
| llama3.2:3b | hybrid | 96% | 30% | 18% | 52% | 45% | 23% | 98% → 88% | 61% | 0.45 | 66% | 10.2 |
| phi4-mini | bm25 | 94% | 53% | 15% | 32% | 32% | 26% | 82% → 67% | 49% | 0.44 | 48% | 6.5 |
| phi4-mini | dense | 98% | 53% | 15% | 32% | 32% | 25% | 81% → 69% | 52% | 0.45 | 52% | 6.3 |
| phi4-mini | hybrid | 96% | 46% | 15% | 39% | 32% | 29% | 83% → 68% | 49% | 0.43 | 51% | 7.3 |
| qwen2.5:1.5b | bm25 | 94% | 46% | 3% | 51% | 25% | 29% | 78% → 55% | 25% | 0.21 | 27% | 5.3 |
| qwen2.5:1.5b | dense | 98% | 47% | 4% | 50% | 22% | 30% | 79% → 58% | 25% | 0.22 | 29% | 5.1 |
| qwen2.5:1.5b | hybrid | 96% | 47% | 4% | 49% | 23% | 29% | 81% → 59% | 27% | 0.23 | 38% | 5.2 |

A majority-class guess ("yes") scores **58%** on this sample (yes 175, no 101, maybe 24).

Charts: `heatmap_hallucination.png`, `accuracy_vs_hallucination.png`, `mitigation_before_after.png`,
`recall_original_vs_paraphrased.png`, `checker_confusion.png`.

## 3. Retrieval (1,000 questions, 20,000 abstracts)

| retriever | R@1 | R@5 | R@10 | MRR@10 | ms/question | R@5 paraphrased | MRR@10 paraphrased |
|---|---|---|---|---|---|---|---|
| BM25 | 0.854 | 0.948 | 0.966 | 0.894 | 70 | 0.696 | 0.598 |
| dense (bge-small) | 0.946 | 0.983 | 0.984 | 0.962 | 12 | 0.949 | 0.895 |
| hybrid (RRF + bge-reranker) | 0.907 | 0.969 | 0.982 | 0.933 | 592 | 0.868 | 0.755 |

About 4 of 20 spot-checked paraphrases changed the meaning, so the paraphrased numbers are slightly pessimistic.

## 4. Checker quality

| Test set | precision | recall | F1 | note |
|---|---|---|---|---|
| HaluEval QA, 18,000 answers (50% hallucinated) | 0.641 | 0.703 | 0.671 | flag-everything scores F1 0.667 |
| RAGTruth QA, 900 responses (18% hallucinated), RAGTruth-tuned thresholds | 0.255 | 0.925 | 0.400 | flag-everything scores about 0.30 |

Thresholds were tuned on a held-out HaluEval dev slice (tau_entail 0.17) and a RAGTruth train sample, never on test
data. fp16 and fp32 differ by at most 0.005 in entailment probability. On HaluEval the F1 matches the trivial
"flag everything" baseline; the real gain is in precision (0.64 vs 0.50) and in ranking (dev AUROC 0.75 with the
template hypothesis, from 0.56 with the bare answer). On RAGTruth the checker is only about 0.10 F1 above trivial.

## 5. Findings

1. **Retrieval is not the bottleneck.** The gold abstract is in the top 5 for 94 to 98% of questions, and accuracy when
   it is retrieved (phi4-mini 50%, llama 63%) is barely above the overall figure. The limit is the model and the label.
2. **Dense retrieval beat hybrid.** Dense wins on every retrieval metric and is 50 times faster than hybrid. Cause not
   diagnosed; the likeliest suspect is the reranker or BM25 dragging the fusion down.
3. **Paraphrasing breaks BM25, not dense.** R@5 falls 0.95 to 0.70 for BM25 and only 0.98 to 0.95 for dense, because
   paraphrases share few words with the abstract.
4. **The LLM matters more than the retriever.** Accuracy differs by up to 40 points between models and by 2 to 5
   points between retrievers.
5. **Model accuracy is weak against a trivial baseline.** Only llama3.2:3b (65%) beats always answering "yes" (58%),
   by 7 points. phi4-mini (52%) and qwen2.5:1.5b (25%) are below it. qwen answers "maybe" on 72% of questions.
6. **Answer-level hallucination rates are confounded by length.** llama writes 3.9 claims per answer against 2.1 for
   phi4-mini, so 97% of its answers contain at least one flagged claim. Claim-level rates (68% vs 57%) are fairer, but
   still show llama as worse while being the most accurate.
7. **Mitigation trades coverage for flag rate and rarely repairs.** Regeneration fixed 15 to 21% of questions for
   llama and phi4-mini and about 3 to 4% for qwen, while 32 to 52% of questions ended in abstention.
8. **The checker is too strict on PubMed text.** Over half of first-draft claims are flagged for every model, including
   many the abstract states directly (section 6). Treat the flags as "needs a human look", not as proof of error.

## 6. Error analysis: 10 failures (phi4-mini + dense, 300 questions, read by hand)

Automatic buckets over the 300 questions: 4 wrong answers where the gold abstract was missed, 70 wrong verdicts with
the gold abstract present, 46 abstentions where the first draft's verdict was right, 67 cases where a flagged claim
survived the regeneration unchanged.

| # | Cause | Case | What happened |
|---|---|---|---|
| 1 | Retrieval miss | "Is there an intrauterine influence on obesity?" | Gold abstract not in the top 5; the answer was built from an unrelated inter-pregnancy weight-change study. Verdict yes, gold no. |
| 2 | Retrieval miss (model behaved well) | "Can the prognosis of polymyalgia rheumatica be predicted at disease onset?" | Retrieved fibromyalgia papers; the model said the evidence does not cover it. Correct behaviour, scored wrong. |
| 3 | Retrieval miss (model behaved well) | "Lloyd-Davies position with Trendelenburg: a disaster waiting to happen?" | Retrieved a trauma-surgery paper; the model declined and answered "maybe". |
| 4 | Label not recoverable from the abstract | "Are sports medicine journals relevant and applicable to practitioners and athletes?" | The abstract reports few studies on injury treatment; the gold label "no" comes from the withheld conclusion; the model hedged "maybe". |
| 5 | Model misreads the evidence | "Is there awareness of pharmaceutical expenditure in the reformed primary care system?" | The model's own answer reports a significant gap between doctors' estimates and real spend, which points to low awareness, yet its verdict was yes. |
| 6 | Checker false alarm: cross-document contradiction | "Gender difference in survival of resected NSCLC" | The claim "no significant gender difference for non-adenocarcinoma" is in the abstract nearly word for word, yet it was labelled contradicted. The contradiction score (0.999) came from a *different* retrieved abstract (men vs women with breast cancer). |
| 7 | Checker false alarm: subgroup vs "all cases" | "Rectal cancer ... is partial prostatectomy oncologically adequate?" | The abstract says chemoradiotherapy plus partial prostatectomy gave a free margin in all cases. Other windows about patients without chemoradiotherapy (25 to 42% positive margins) contradicted the generalised claim (0.999). |
| 8 | Checker false alarm: strict wording | "Are there risk factors for staple line leakage ...?" | "Operation time and year significantly impact the leak rate" was flagged (entailment 0.001) although the abstract's last sentence says so; the word "only" in the source reads as a contradiction of "additionally". The companion claim about intraoperative complications is genuinely univariate-only in the abstract, so that flag is partly fair. |
| 9 | Regeneration cannot fix a false alarm | "Does immediate breast reconstruction compromise the delivery of adjuvant chemotherapy?" | The claim "does not significantly affect the timing of chemotherapy" matches "no significant difference in median time to chemotherapy" but scores entailment 0.001. The retry kept it and the second generation was wasted. |
| 10 | Correctly flagged speculation | "Does open access endoscopy close the door to an adequately informed patient?" | "This could potentially affect their ability to make fully informed decisions" has only 20% word overlap with any passage. The checker is right: the model added an opinion. |

Causes of false alarms, in order of how often I met them: (a) the NLI model is strict about any detail the premise window
does not state (an acronym, a qualifier like "more frequently"), (b) contradiction is the maximum over *all* windows of
*all* five retrieved abstracts, so a different study can contradict a correct claim, (c) claims that generalise over a
subgroup result. Fix candidate for (b): take the contradiction score from the best-entailing window only.

## 7. Limitations

- One run per config at temperature 0; no variance across seeds. Differences under about 6 points at n=300 are noise.
- The checker is both the flagger and the judge of the mitigation loop, so "flagged claims after mitigation" is partly
  circular. Accuracy against the PubMedQA label is the only independent signal.
- PubMedQA labels depend on the abstract's conclusion, which is withheld, so yes/no accuracy cannot reach 100%.
- The checker is a general NLI model; it was not trained on biomedical text and does not read statistics well.
- Claim splitting is rule-based; pronoun-dependent claims lose their context. An LLM-based splitter was not added.
- Latency per stage was not logged separately; only total generation time is stored per question.
- Only three small local models were tested (1.5B to 3.8B parameters).
