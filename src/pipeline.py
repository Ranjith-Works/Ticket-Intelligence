"""End-to-end inference orchestrator (shared by harness, Streamlit, API).

analyze(ticket) -> dict with:
  category (ML), category_confidence, priority (rule-based),
  retrieved_context (RAG), response_text (LLM via template), provider.
"""
from __future__ import annotations
import re
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import PATHS
from src.nlp_pipeline import clean_text
from src.llm_provider import chat, provider_name
from src.context import prompt_templates as pt
from src.context.rag import load_index

_HIGH = ["cannot", "can't", "urgent", "critical", "locked", "charged twice",
         "data loss", "outage", "security", "breach", "down", "not working"]
_LOW = ["would like", "please add", "feature", "request", "suggestion", "how do i"]


@lru_cache(maxsize=1)
def _model():
    return joblib.load(PATHS.MODEL_FILE), joblib.load(PATHS.LABEL_ENCODER)


@lru_cache(maxsize=1)
def _rag():
    return load_index()


def predict_category(ticket: str) -> tuple[str, float]:
    pipe, le = _model()
    row = pd.DataFrame([{
        "clean_desc": clean_text(ticket),
        "Product": "Unknown",  # one-hot handle_unknown='ignore' -> text drives it
    }])
    proba = pipe.predict_proba(row)[0]
    i = int(proba.argmax())
    return le.classes_[i], float(proba[i])


def rule_priority(ticket: str) -> str:
    t = ticket.lower()
    if any(w in t for w in _HIGH):
        return "High"
    if any(w in t for w in _LOW):
        return "Low"
    return "Medium"


def analyze(ticket: str, use_rag: bool = True, template: str = "respond") -> dict:
    category, conf = predict_category(ticket)
    priority = rule_priority(ticket)
    context = _rag().context_for(ticket, k=3) if use_rag else ""
    messages = pt.TEMPLATES[template](ticket, context or None)
    response_text = chat(messages)
    return {
        "ticket": ticket,
        "category": category,
        "category_confidence": round(conf, 3),
        "priority": priority,
        "retrieved_context": context,
        "response_text": response_text,
        "provider": provider_name(),
    }


if __name__ == "__main__":
    import json
    r = analyze("I cannot log in to AuthGuard, the password reset email never arrives.")
    r["retrieved_context"] = r["retrieved_context"][:200] + "..."
    print(json.dumps(r, indent=2))
