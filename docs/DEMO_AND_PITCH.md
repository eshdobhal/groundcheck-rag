# Demo recording, CV bullets and interview pitch

## 1. Record a 30 to 45 second GIF

**Tool: ScreenToGif** (free, open source). Download from https://www.screentogif.com and run it.
Alternative: OBS Studio (free), record a short MP4 and convert it with ScreenToGif or any converter.

Before recording:
1. Start Ollama, then the API and the frontend (see the README quickstart). Wait until the header dot is green.
2. Open http://localhost:5173 in a browser window about 1280 px wide. Settings: retriever `dense`, model `phi4-mini`, mitigation on.
3. Run each demo question once beforehand so the models are loaded and the first run is not slow.
4. In ScreenToGif choose **Recorder**, drag the frame over the browser window, set 15 fps, press F7 to start and stop.

**Shot list** (use these exact questions; they were checked against the saved results with phi4-mini + dense, but
re-run them yourself, since a regenerated draft can differ slightly):

| Time | Shot | What to do |
|---|---|---|
| 0 to 5 s | Ask a question | Type `Is Acupuncture Efficacious for Treating Phonotraumatic Vocal Pathologies?` and press Ask. |
| 5 to 12 s | The answer streams | Let the retrieval panel fill and the first draft appear. |
| 12 to 18 s | Claims light up | Pause on the green SUPPORTED claim cards and their entailment bars. |
| 18 to 24 s | Click a claim | Click one claim: its best sentence is highlighted in the passage on the right. |
| 24 to 36 s | Mitigation revises | Ask `Birth characteristics and risk of low intellectual performance in early adulthood: are the associations confounded by socioeconomic factors in adolescence or familial effects?` Both claims in the first draft are flagged (amber), the notice appears, and the regenerated draft is clean. To show the toggle, open Settings, switch mitigation off, ask again: the flagged draft is served as is. |
| 36 to 45 s | Experiments dashboard | Click **Experiments**: grid table and chart. Stop the recording. |

Optional extra clip: `Do symptoms matter when considering patients for phase I clinical trials?` ends in an abstention.

Export: in the ScreenToGif editor choose **File > Save as > Gif**, aim for under 10 MB (reduce to 10 fps or crop if
larger), and save as `docs/demo.gif`. The README already links to it.

## 2. CV bullets (all numbers measured in this repo)

- Built **GroundCheck**, a self-verifying RAG system over 20,000 PubMed abstracts: hybrid BM25 + dense (bge) + cross-encoder retrieval, local LLMs through Ollama, and a DeBERTa NLI claim checker that flags unsupported claims and regenerates or abstains. Dense retrieval finds the gold abstract in the top 5 for 98% of 1,000 questions (95% on paraphrased questions vs 70% for BM25).
- Tuned and evaluated the claim checker on HaluEval (18,000 held-out answers, F1 0.67) and RAGTruth; improved hallucination ranking AUROC from 0.56 to 0.75 by templating the hypothesis, and by 0.06 (paired-bootstrap 95% CI +0.04 to +0.08) with sentence-window premises. Reported honestly that F1 only matches a flag-everything baseline on HaluEval.
- Ran a resumable 3 retrievers x 3 LLMs grid (2,700 runs, about 6.7 h on a 6 GB RTX 3050, 2.2 GB peak VRAM outside Ollama) and shipped it behind a FastAPI SSE backend and a React/TypeScript dashboard. The analysis showed mitigation cut flagged claims from 68% to 37% only by abstaining on 51% of questions, and traced the checker's false alarms to cross-document contradictions and strict NLI wording.

## 3. 60-second spoken explanation

"GroundCheck is a retrieval-augmented question answering system for biomedical questions that checks its own answers.
It retrieves PubMed abstracts, a small local LLM writes an answer with citations, and then I split that answer into
individual claims and test each one against the retrieved text with a natural-language-inference model. Claims the
evidence doesn't support get flagged, and if more than half are flagged the system regenerates once and otherwise
abstains.

I built it end to end on a laptop GPU with only free tools, and evaluated three retrievers and three LLMs on 300
questions each. Dense retrieval found the right abstract 98% of the time, even for paraphrased questions where BM25
dropped to 70%. The more interesting result is negative: my checker is too strict on medical text. About half the
claims get flagged, including ones the abstract states directly, and the mitigation looked good, flagged claims fell
from 68% to 37%, until I saw it did that mostly by abstaining on half the questions. So I did an error analysis and
found the causes: a different retrieved paper contradicting a correct claim, and strict wording. The fix I would try
next is scoring contradiction only against the best-matching passage."

## 4. Interview traps to be ready for

- "Why is a 65% accuracy good?" It isn't by itself: always answering "yes" scores 58%. Say so first.
- "Is the mitigation working?" It lowers flagged claims by refusing to answer. Quote the 49% coverage and the unchanged accuracy of served answers.
- "Why not just use an LLM judge?" Free, local, deterministic, and cheap per claim; the cost is lower nuance, which the error analysis shows.
