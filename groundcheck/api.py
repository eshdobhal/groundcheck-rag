"""FastAPI backend. Run from the repo root:  uvicorn groundcheck.api:app --port 8000

POST /ask streams Server-Sent Events: retrieval -> attempt -> [regenerating -> attempt] -> final.
Heavy models load once at startup. One request runs at a time: 6 GB of VRAM is shared with Ollama.
"""
import json
import threading
import time
from contextlib import asynccontextmanager
from glob import glob

import requests
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from groundcheck import pipeline
from groundcheck.config import load_config, path, read_jsonl
from groundcheck.retrieval import RETRIEVERS
from groundcheck.summary import aggregate

GPU_LOCK = threading.Lock()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    retriever: str = "dense"
    model: str | None = None
    mitigate: bool | None = None  # None -> config default
    k: int | None = Field(default=None, ge=1, le=10)
    tau_entail: float | None = Field(default=None, ge=0, le=1)  # None -> config thresholds
    tau_contra: float | None = Field(default=None, ge=0, le=1)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def slim_hit(h: dict) -> dict:
    return {k: h[k] for k in ("chunk_id", "doc_id", "text", "score") if k in h}


def slim_attempt(a: dict) -> dict:
    return {"answer": a["answer"], "verdict": a["verdict"], "citations": a["citations"],
            "generation_s": a["generation_s"], "check_s": a["check_s"], "claims": a["claims"]}


def create_app(cfg: dict | None = None, retriever=None, checker=None) -> FastAPI:
    """Models can be injected (tests); otherwise they are loaded at startup."""
    cfg = cfg or load_config()
    state = {"retriever": retriever, "checker": checker}

    @asynccontextmanager
    async def lifespan(_app):
        if state["retriever"] is None:
            from groundcheck.checker import NLIChecker
            from groundcheck.retrieval import Retriever
            state["retriever"], state["checker"] = Retriever(cfg), NLIChecker(cfg)
        yield

    app = FastAPI(title="GroundCheck", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["*"], allow_headers=["*"])

    def ollama_up() -> bool:
        try:
            return requests.get(f"{cfg['models']['ollama_url']}/api/tags", timeout=2).ok
        except requests.RequestException:
            return False

    @app.get("/health")
    def health():
        return {"status": "ok", "models_loaded": state["retriever"] is not None, "ollama": ollama_up(),
                "cuda": torch.cuda.is_available()}

    @app.get("/configs")
    def configs():
        c = cfg["checker"]
        return {"retrievers": list(RETRIEVERS), "models": cfg["models"]["llms"], "k": cfg["retrieval"]["k"],
                "mitigation": cfg["mitigation"], "checker_profile": c["profile"],
                "thresholds": c["thresholds"][c["profile"]]}

    @app.get("/results")
    def results():
        rdir = path(cfg, "results_dir")
        grids = {f.split("experiments_")[-1][:-6]: aggregate(read_jsonl(f))
                 for f in sorted(glob(str(rdir / "experiments_*.jsonl")))}
        extras = {name: json.loads((rdir / f"{name}.json").read_text(encoding="utf-8"))
                  for name in ("retrieval_questions", "retrieval_questions_paraphrased", "checker_eval")
                  if (rdir / f"{name}.json").exists()}
        return {"grids": grids, **extras}

    @app.post("/ask")
    def ask(req: AskRequest):
        model = req.model or cfg["models"]["llms"][0]
        if req.retriever not in RETRIEVERS or model not in cfg["models"]["llms"]:
            raise HTTPException(400, f"retriever must be in {list(RETRIEVERS)}, model in {cfg['models']['llms']}")
        if state["retriever"] is None:
            raise HTTPException(503, "models are still loading")

        default_e, default_c = (cfg["checker"]["thresholds"][cfg["checker"]["profile"]][k] for k in ("tau_entail", "tau_contra"))
        thresholds = (req.tau_entail if req.tau_entail is not None else default_e,
                      req.tau_contra if req.tau_contra is not None else default_c)

        def events():
            with GPU_LOCK:
                try:
                    t0 = time.time()
                    hits = state["retriever"].retrieve(req.retriever, req.question, req.k)
                    yield sse("retrieval", {"hits": [slim_hit(h) for h in hits], "retrieval_ms": round((time.time() - t0) * 1000)})
                    for event, payload in pipeline.stream(req.question, hits, model, cfg, state["checker"], req.mitigate, thresholds):
                        if event == "attempt":
                            payload = slim_attempt(payload)
                        elif event == "final":
                            payload = {"status": payload["status"], "answer": payload["answer"],
                                       "verdict": payload["verdict"], "claims": payload["claims"],
                                       "attempts": len(payload["attempts"])}
                        yield sse(event, payload)
                except requests.RequestException as e:  # Ollama down / model missing
                    yield sse("error", {"message": f"LLM backend unavailable: {e}"})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
