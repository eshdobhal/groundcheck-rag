"""Answer a question from retrieved chunks with a local Ollama model, with citations and a final verdict."""
import re
import time

import requests

SYSTEM = (
    "You are a careful biomedical research assistant. Answer ONLY from the numbered evidence passages. "
    "Write 2-4 short factual sentences in your own words; never copy a passage. "
    "After every claim, cite the passage(s) it comes from like [1] or [2]. "
    "Do not use outside knowledge. If the evidence is insufficient, say so. "
    "Finish with one final line exactly in the form: Verdict: yes, Verdict: no, or Verdict: maybe."
)

# Small models echo the evidence if the instruction is far from the end of a long prompt,
# so the question goes first and the task is restated last.
TASK = ("Now answer the question in 2-4 sentences in your own words, citing passages like [1]. "
        "End with a final line: Verdict: yes / no / maybe.")


def build_prompt(question: str, hits: list[dict]) -> str:
    evidence = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, start=1))
    return f"Question: {question}\n\nEvidence passages:\n{evidence}\n\n{TASK}"


def parse_answer(raw: str) -> dict:
    """Split the model output into answer text, final verdict and cited passage numbers.
    A missing/garbled verdict becomes 'maybe' (the safe, non-committal label) and is flagged."""
    m = re.search(r"verdict\s*[:\-]\s*\**\s*(yes|no|maybe)", raw, flags=re.IGNORECASE)
    verdict = m.group(1).lower() if m else "maybe"
    text = raw[: m.start()] if m else raw
    text = text.strip()
    citations = sorted({int(n) for grp in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", grp)})
    return {"answer": text, "verdict": verdict, "verdict_found": m is not None, "citations": citations}


def generate(question: str, hits: list[dict], model: str, cfg: dict, feedback: str = "") -> dict:
    """Call Ollama (temperature 0, fixed seed => reproducible). `feedback` is used by mitigation in Phase 5."""
    prompt = build_prompt(question, hits) + (f"\n\n{feedback}" if feedback else "")
    start = time.time()
    r = requests.post(
        f"{cfg['models']['ollama_url']}/api/chat",
        json={"model": model, "stream": False,
              "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
              "options": {"temperature": cfg["generation"]["temperature"], "seed": cfg["seed"],
                          "num_predict": cfg["generation"]["max_tokens"],
                          "num_ctx": cfg["generation"]["num_ctx"]}},  # 5 passages ~2.5k tokens: don't let Ollama truncate
        timeout=300,
    )
    r.raise_for_status()
    raw = r.json()["message"]["content"]
    return {**parse_answer(raw), "raw": raw, "model": model, "generation_s": round(time.time() - start, 2)}
