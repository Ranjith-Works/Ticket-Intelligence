"""Phase 5: Generative AI integration.

Three prompting strategies (zero-shot, few-shot, role-prompt) that each produce:
issue summary, suggested solution, troubleshooting steps, escalation recommendation.
`generate(ticket, strategy)` returns text; `compare(ticket)` runs all three.

Run:  python -m src.genai
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.llm_provider import chat, provider_name

STRATEGIES = ("zero_shot", "few_shot", "role")

_TASK = (
    "For the support ticket below, produce:\n"
    "1. Issue summary (one sentence)\n"
    "2. Suggested solution\n"
    "3. Troubleshooting steps (numbered)\n"
    "4. Escalation recommendation\n"
)

_FEWSHOT_EXAMPLES = """Example 1
Ticket: "My PayFlow invoice shows a charge I don't recognise."
Response:
Summary: Customer disputes an unrecognised charge on their PayFlow invoice.
Suggested Solution: Review the invoice line items and explain the charge; route to billing for adjustment if incorrect (do not promise a refund directly).
Troubleshooting Steps:
1. Pull the customer's latest invoice.
2. Match each line item to plan/usage.
3. Explain findings; open a billing review if a discrepancy exists.
Escalation: Escalate to billing team only if an adjustment is required.

Example 2
Ticket: "AuthGuard won't accept my 2FA code and I'm locked out."
Response:
Summary: Customer is locked out of AuthGuard due to failing 2FA codes.
Suggested Solution: Verify identity per security policy, then guide through 2FA resync / backup codes.
Troubleshooting Steps:
1. Confirm identity using secure verification.
2. Check device clock sync for TOTP drift.
3. Issue backup codes or reset 2FA following policy.
Escalation: Escalate to security/on-call if account access remains blocked.
"""


def _messages(ticket: str, strategy: str) -> list[dict]:
    ticket_block = f'Ticket: "{ticket.strip()}"'
    if strategy == "zero_shot":
        return [{"role": "user", "content": f"{_TASK}\n{ticket_block}"}]
    if strategy == "few_shot":
        return [{"role": "user",
                 "content": f"{_TASK}\nHere are examples of the expected style:\n\n"
                            f"{_FEWSHOT_EXAMPLES}\nNow do the same for:\n{ticket_block}"}]
    if strategy == "role":
        return [
            {"role": "system",
             "content": "You are a Senior Customer Support AI assistant at an enterprise "
                        "software company. Respond professionally and concisely. Never invent "
                        "product features. Follow security and billing policy: never promise "
                        "refunds directly, verify identity before account changes, and recommend "
                        "escalation for critical or access-blocking issues."},
            {"role": "user", "content": f"{_TASK}\n{ticket_block}"},
        ]
    raise ValueError(f"unknown strategy: {strategy}")


def generate(ticket: str, strategy: str = "role", **kw) -> str:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    return chat(_messages(ticket, strategy), **kw)


def compare(ticket: str) -> dict[str, str]:
    """Run all three strategies on one ticket and return {strategy: output}."""
    return {s: generate(ticket, s) for s in STRATEGIES}


if __name__ == "__main__":
    print("Provider:", provider_name(), "\n")
    t = "The InsightHub dashboard keeps timing out and I cannot export my monthly report."
    for strat, out in compare(t).items():
        print(f"{'='*60}\nSTRATEGY: {strat}\n{'='*60}\n{out}\n")
