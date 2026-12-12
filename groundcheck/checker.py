"""Claim checker: NLI(premise = 3-sentence window of a retrieved chunk, hypothesis = claim), max over windows."""
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from groundcheck.claims import strip_citations

WINDOW = 3  # sentences per premise


def sentence_windows(text: str, w: int = WINDOW) -> list[str]:
    """Overlapping w-sentence windows. NLI is sharper on a few sentences than on a whole passage
    (RAGTruth train, 1500 responses: AUROC 0.697 -> 0.756, paired-bootstrap 95% CI [+0.038, +0.084])."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"passage \d+:", "", text).strip()) if len(s.split()) > 2]
    if not sents:  # nothing long enough to window: keep the raw text rather than an empty premise
        return [text]
    return [" ".join(sents[i:i + w]) for i in range(max(1, len(sents) - w + 1))]


class NLIChecker:
    def __init__(self, cfg: dict):
        name, device = cfg["models"]["nli"], cfg["device"]["checker"]
        self.cfg, self.device = cfg, device
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if cfg["device"]["fp16"] and device == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        # Read label order from the model config instead of assuming it.
        self.labels = {v.lower(): k for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def probs(self, premises: list[str], hypotheses: list[str], batch_size: int = 32) -> list[dict]:
        out = []
        for i in range(0, len(premises), batch_size):
            enc = self.tok(premises[i:i + batch_size], hypotheses[i:i + batch_size], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            p = self.model(**enc).logits.float().softmax(-1).cpu()
            out += [{lab: float(row[idx]) for lab, idx in self.labels.items()} for row in p]
        return out

    def score_claims(self, claims: list[str], chunks: list[str], with_evidence: bool = True) -> list[dict]:
        """Raw scores per claim: best entailment / contradiction over all windows of all chunks, plus the evidence span."""
        windows, owner = [], []  # owner[i] = index of the source chunk window i came from
        for ci, chunk in enumerate(chunks):
            ws = sentence_windows(chunk)
            windows += ws
            owner += [ci] * len(ws)
        results = []
        for claim in claims:
            hyp = strip_citations(claim)
            scores = self.probs(windows, [hyp] * len(windows))
            best = max(range(len(windows)), key=lambda i: scores[i]["entailment"])
            results.append({"claim": claim, "entailment": scores[best]["entailment"],
                            "contradiction": max(s["contradiction"] for s in scores), "chunk_index": owner[best],
                            "evidence": self.best_sentence(hyp, windows[best]) if with_evidence else None})
        return results

    def thresholds(self) -> tuple[float, float]:
        c = self.cfg["checker"]
        t = c["thresholds"][c["profile"]]
        return t["tau_entail"], t["tau_contra"]

    def check_claims(self, claims: list[str], chunks: list[str], with_evidence: bool = True,
                     thresholds: tuple[float, float] | None = None) -> list[dict]:
        """`thresholds` = (tau_entail, tau_contra) overrides the config, e.g. from the UI sliders."""
        tau_e, tau_c = thresholds or self.thresholds()
        out = []
        for r in self.score_claims(claims, chunks, with_evidence):
            r["label"] = ("supported" if r["entailment"] >= tau_e else
                          "contradicted" if r["contradiction"] >= tau_c else "unsupported")
            out.append({**r, "entailment": round(r["entailment"], 4), "contradiction": round(r["contradiction"], 4)})
        return out

    def best_sentence(self, claim: str, chunk: str) -> str:
        """Sentence of the chunk that entails the claim most: the span the UI highlights."""
        sents = [s for s in re.split(r"(?<=[.!?])\s+", chunk) if s]
        if len(sents) <= 1:
            return chunk
        scores = self.probs(sents, [claim] * len(sents))
        return sents[max(range(len(sents)), key=lambda i: scores[i]["entailment"])]
