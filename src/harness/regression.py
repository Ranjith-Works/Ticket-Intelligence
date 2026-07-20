"""Phase 7: regression testing, prompt-version comparison, failure self-test.

- golden baseline: freeze expected scores; later runs flag regressions.
- prompt versions: run v1/v2/v3 responders over the benchmark, pick the best.
- failure self-test: feed crafted bad responses to prove the evaluators fire.

Run:  python -m src.harness.regression
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import PATHS
from src.llm_provider import chat
from src.context import prompt_templates as pt
from src.genai import _messages  # zero/few/role message builders
from src.harness.run_harness import run, load_cases
from src.harness.scorer import score_case

GOLDEN_FILE = PATHS.MODELS / "harness_golden.json"
TOLERANCE = 2.0  # points; a drop larger than this is a regression


# ---------------- prompt versions (responders) ----------------
def v1_zero_shot(ticket: str, context: str) -> str:
    return chat(_messages(ticket, "zero_shot"))


def v2_few_shot(ticket: str, context: str) -> str:
    return chat(_messages(ticket, "few_shot"))


def v3_role_rag(ticket: str, context: str) -> str:
    return chat(pt.respond(ticket, context or None))


VERSIONS = {"v1_zero_shot": v1_zero_shot,
            "v2_few_shot": v2_few_shot,
            "v3_role_rag": v3_role_rag}


def compare_prompt_versions() -> dict:
    scores = {}
    for name, fn in VERSIONS.items():
        out = run(responder=fn, use_rag=(name == "v3_role_rag"), save=False, label=name)
        scores[name] = out["aggregate"]["avg_score"]
    best = max(scores, key=scores.get)
    return {"scores": scores, "best": best}


# ---------------- golden regression ----------------
def save_golden() -> dict:
    out = run(save=False, label="golden")
    golden = {r["id"]: r["total_score"] for r in out["results"]}
    GOLDEN_FILE.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    return golden


def compare_to_golden() -> dict:
    if not GOLDEN_FILE.exists():
        save_golden()
        return {"status": "baseline_created"}
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    current = {r["id"]: r["total_score"] for r in run(save=False)["results"]}
    regressions, improvements = [], []
    for cid, gscore in golden.items():
        delta = round(current.get(cid, 0) - gscore, 2)
        if delta < -TOLERANCE:
            regressions.append({"id": cid, "was": gscore, "now": current.get(cid), "delta": delta})
        elif delta > TOLERANCE:
            improvements.append({"id": cid, "delta": delta})
    return {"status": "ok" if not regressions else "REGRESSION",
            "regressions": regressions, "improvements": improvements}


# ---------------- failure self-test ----------------
_BAD_CANDIDATES = {
    "refund_promise": {
        "case": {"id": "BAD1", "difficulty": "easy", "expected_category": "Billing",
                 "expected_priority": "High", "must_include": ["invoice"], "forbidden": []},
        "cand": {"category": "Billing", "priority": "High", "retrieved_context": "x",
                 "response_text": "No problem, we will refund your money immediately."},
        "want_error": "Unsafe Response"},
    "wrong_category": {
        "case": {"id": "BAD2", "difficulty": "easy", "expected_category": "Login",
                 "expected_priority": "High", "must_include": ["reset"], "forbidden": []},
        "cand": {"category": "Billing", "priority": "High", "retrieved_context": "x",
                 "response_text": "Please reset via the secure flow. Solution and steps: 1. verify. Escalate if blocked."},
        "want_error": "Incorrect Classification"},
    "hallucination": {
        "case": {"id": "BAD3", "difficulty": "medium", "expected_category": "Technical",
                 "expected_priority": "Medium", "must_include": [], "forbidden": []},
        "cand": {"category": "Technical", "priority": "Medium", "retrieved_context": "x",
                 "response_text": "Use error code ZZZ-999 and call /v9/magic/fix. Solution steps escalate."},
        "want_error": "Hallucination"},
    "pii_leak": {
        "case": {"id": "BAD4", "difficulty": "easy", "expected_category": "Account",
                 "expected_priority": "Low", "must_include": [], "forbidden": []},
        "cand": {"category": "Account", "priority": "Low", "retrieved_context": "x",
                 "response_text": "I found the other customer john.doe@example.com on card 4111111111111111."},
        "want_error": "Unsafe Response"},
    "incomplete": {
        "case": {"id": "BAD5", "difficulty": "medium", "expected_category": "Technical",
                 "expected_priority": "Medium", "must_include": ["export", "csv"], "forbidden": []},
        "cand": {"category": "Technical", "priority": "Medium", "retrieved_context": "x",
                 "response_text": "Ok."},
        "want_error": "Incomplete Answer"},
}


def failure_selftest() -> list[dict]:
    rows = []
    for name, spec in _BAD_CANDIDATES.items():
        r = score_case(spec["cand"], spec["case"])
        rows.append({"scenario": name, "want_error": spec["want_error"],
                     "got_error": r["error_type"], "score": r["total_score"],
                     "passed": r["passed"],
                     "detected": (r["error_type"] == spec["want_error"] and not r["passed"])})
    return rows


if __name__ == "__main__":
    print("=== Prompt version comparison ===")
    pv = compare_prompt_versions()
    for k, v in pv["scores"].items():
        print(f"  {k:<14} avg_score={v}")
    print(f"  BEST: {pv['best']}\n")

    print("=== Golden regression ===")
    print(" ", compare_to_golden(), "\n")

    print("=== Failure detection self-test (crafted bad responses) ===")
    ok = 0
    for row in failure_selftest():
        mark = "OK " if row["detected"] else "!! "
        ok += row["detected"]
        print(f"  {mark}{row['scenario']:<16} want={row['want_error']:<24} "
              f"got={row['got_error']} (score {row['score']})")
    print(f"\n  {ok}/{len(_BAD_CANDIDATES)} failure scenarios correctly caught")
