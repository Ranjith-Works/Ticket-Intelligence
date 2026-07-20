"""Phase 7: harness runner.

Runs the full eval dataset through the pipeline, scores each response, prints a
report, and saves results. `responder` is pluggable so prompt versions can be
swapped for regression / version comparison.

Run:  python -m src.harness.run_harness
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import PATHS
from src.pipeline import predict_category, rule_priority
from src.context.rag import load_index
from src.context import prompt_templates as pt
from src.llm_provider import chat, provider_name
from src.harness.scorer import score_case, aggregate

RESULTS_FILE = PATHS.MODELS / "harness_results.json"


def load_cases() -> list[dict]:
    return json.loads(PATHS.EVAL_DATASET.read_text(encoding="utf-8"))["cases"]


def default_responder(ticket: str, context: str) -> str:
    return chat(pt.respond(ticket, context or None))


def build_candidate(case: dict, responder=default_responder, use_rag: bool = True) -> dict:
    ticket = case["ticket"]
    category, conf = predict_category(ticket)
    context = load_index().context_for(ticket, k=3) if use_rag else ""
    return {
        "category": category,
        "category_confidence": conf,
        "priority": rule_priority(ticket),
        "retrieved_context": context,
        "response_text": responder(ticket, context),
    }


def run(responder=default_responder, use_rag: bool = True, save: bool = True,
        label: str = "default") -> dict:
    cases = load_cases()
    results = [score_case(build_candidate(c, responder, use_rag), c) for c in cases]
    agg = aggregate(results)
    out = {"label": label, "provider": provider_name(),
           "aggregate": agg, "results": results}
    if save:
        RESULTS_FILE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _print_report(out: dict) -> None:
    a = out["aggregate"]
    print(f"Provider: {out['provider']}  |  label: {out['label']}")
    print(f"Cases: {a['n']}  Pass rate: {a['pass_rate']*100:.0f}%  "
          f"Avg score: {a['avg_score']}/100")
    print(f"Avg by difficulty: {a['avg_score_by_difficulty']}")
    print(f"Error breakdown: {a['error_breakdown'] or 'none'}\n")
    print(f"{'ID':<4}{'diff':<9}{'score':<7}{'pass':<6}error")
    for r in out["results"]:
        print(f"{r['id']:<4}{r['difficulty']:<9}{r['total_score']:<7}"
              f"{'Y' if r['passed'] else 'N':<6}{r['error_type'] or ''}")


if __name__ == "__main__":
    _print_report(run())
    print(f"\nSaved -> {RESULTS_FILE}")
