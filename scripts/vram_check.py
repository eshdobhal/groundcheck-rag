"""Peak GPU memory with everything loaded at once: Ollama LLM + embedder + reranker + NLI checker.

Run from the repo root:  python -m scripts.vram_check [--model phi4-mini]
Ollama runs in its own process, so torch's counters can't see it; we read total usage from nvidia-smi.
"""
import argparse
import subprocess

import torch

from groundcheck.checker import NLIChecker
from groundcheck.claims import extract_claims
from groundcheck.config import load_config
from groundcheck.generation import generate
from groundcheck.retrieval import Retriever


def smi_used_mib() -> tuple[int, int]:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                   "--format=csv,noheader,nounits"], text=True)
    used, total = (int(x) for x in out.strip().split(","))
    return used, total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config()
    model = args.model or cfg["models"]["llms"][0]
    print(f"baseline (desktop apps only): {smi_used_mib()[0]} MiB used")

    retriever, checker = Retriever(cfg), NLIChecker(cfg)
    question = "Can tailored interventions increase mammography use among HMO women?"
    hits = retriever.retrieve("hybrid", question)          # loads embedder + reranker
    out = generate(question, hits, model, cfg)             # loads the LLM in Ollama with the full context window
    checker.check_claims(extract_claims(out["answer"]), [h["text"] for h in hits])

    used, total = smi_used_mib()
    print(f"torch peak allocated (embedder+reranker+NLI): {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print(f"torch reserved: {torch.cuda.memory_reserved() / 2**20:.0f} MiB")
    print(f"TOTAL GPU used with {model} loaded: {used} / {total} MiB  (headroom {total - used} MiB)")


if __name__ == "__main__":
    main()
