"""Phase 9: REST API (FastAPI) exposing the Ticket Intelligence System.

Endpoints:
  GET  /health              -> service + model status
  POST /predict             -> ML category + priority
  POST /analyze             -> full pipeline (category + RAG context + AI response)
  POST /evaluate            -> harness score + pass/fail for a response

Run:  uvicorn api.main:app --reload
Docs: http://localhost:8000/docs  (OpenAPI/Swagger auto-generated)
"""
from __future__ import annotations
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from config import PATHS, CATEGORIES, PRIORITIES  # noqa: E402

app = FastAPI(title="Ticket Intelligence API", version="1.0.0",
              description="ML category prediction + RAG-grounded GenAI responses + harness scoring.")


# ----------------------------- schemas -----------------------------
class TicketIn(BaseModel):
    ticket: str = Field(..., examples=["I was charged twice for my PayFlow subscription."])
    use_rag: bool = True


class PredictOut(BaseModel):
    category: str
    category_confidence: float
    priority: str


class AnalyzeOut(PredictOut):
    response_text: str
    retrieved_context: str
    provider: str


class EvaluateIn(BaseModel):
    ticket: str
    expected_category: str = Field(..., examples=CATEGORIES)
    expected_priority: str = Field("High", examples=PRIORITIES)


class EvaluateOut(BaseModel):
    total_score: float
    passed: bool
    error_type: str | None
    metric_scores: dict
    response_text: str


# ------------------------- lazy singletons -------------------------
def _pipeline():
    from src import pipeline
    return pipeline


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send the base URL to the interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok",
            "model_present": PATHS.MODEL_FILE.exists(),
            "rag_index_present": PATHS.RAG_INDEX.exists()}


@app.post("/predict", response_model=PredictOut)
def predict(inp: TicketIn) -> PredictOut:
    p = _pipeline()
    cat, conf = p.predict_category(inp.ticket)
    return PredictOut(category=cat, category_confidence=round(conf, 3),
                      priority=p.rule_priority(inp.ticket))


@app.post("/analyze", response_model=AnalyzeOut)
def analyze(inp: TicketIn) -> AnalyzeOut:
    r = _pipeline().analyze(inp.ticket, use_rag=inp.use_rag)
    return AnalyzeOut(**{k: r[k] for k in
                         ("category", "category_confidence", "priority",
                          "response_text", "retrieved_context", "provider")})


@app.post("/evaluate", response_model=EvaluateOut)
def evaluate(inp: EvaluateIn) -> EvaluateOut:
    from src.harness import run_harness, scorer
    case = {"id": "API", "difficulty": "medium",
            "expected_category": inp.expected_category,
            "expected_priority": inp.expected_priority,
            "must_include": [], "forbidden": []}
    cand = run_harness.build_candidate({"ticket": inp.ticket, **case})
    res = scorer.score_case(cand, case)
    return EvaluateOut(total_score=res["total_score"], passed=res["passed"],
                       error_type=res["error_type"], metric_scores=res["metric_scores"],
                       response_text=cand["response_text"])
