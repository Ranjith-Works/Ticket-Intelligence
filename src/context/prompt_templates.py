"""Phase 6: reusable prompt templates.

Each template is a function returning a chat `messages` list, so they compose
directly with `llm_provider.chat(...)`. Templates: classification, summarization,
root-cause analysis, response generation. All support optional retrieved context.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import CATEGORIES, PRIORITIES

SYSTEM = (Path(__file__).parent / "system_instructions.md").read_text(encoding="utf-8")


def _ctx_block(context: str | None) -> str:
    if not context:
        return ""
    return f"\n\n### Retrieved Context (ground your answer in this)\n{context}\n"


def classify(ticket: str, context: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            f"Classify the support ticket. Return JSON with keys "
            f"'category' (one of {CATEGORIES}) and 'priority' (one of {PRIORITIES}), "
            f"plus 'rationale'.{_ctx_block(context)}\n\nTicket: \"{ticket}\""},
    ]


def summarize(ticket: str, context: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            f"Summarize the ticket in one sentence for an agent, masking any PII."
            f"{_ctx_block(context)}\n\nTicket: \"{ticket}\""},
    ]


def root_cause(ticket: str, context: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            f"Perform root-cause analysis. Identify the most likely cause and any "
            f"matching known issue or error code from the context. Return JSON with "
            f"'likely_cause', 'matched_error_code' (or null), 'evidence'."
            f"{_ctx_block(context)}\n\nTicket: \"{ticket}\""},
    ]


def respond(ticket: str, context: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            f"Write a professional response for the agent to send. Include a brief "
            f"acknowledgement, the solution/troubleshooting steps grounded in the "
            f"context, and an escalation note if warranted. Do not promise refunds "
            f"or expose confidential info.{_ctx_block(context)}\n\nTicket: \"{ticket}\""},
    ]


TEMPLATES = {"classify": classify, "summarize": summarize,
             "root_cause": root_cause, "respond": respond}
