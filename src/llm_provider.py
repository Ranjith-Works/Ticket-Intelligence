"""LLM provider abstraction.

Targets OpenRouter (OpenAI-compatible Chat Completions). When no API key is
configured (or LLM_FORCE_MOCK=1), falls back to a deterministic offline mock so
the entire system is demoable without network/keys. Swap in a real key via .env.

Public API:
    chat(messages, temperature=..., max_tokens=..., json_mode=False) -> str
    provider_name() -> str
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import LLM

_client = None


def provider_name() -> str:
    return "mock" if LLM.use_mock() else f"openrouter:{LLM.MODEL}"


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=LLM.API_KEY, base_url=LLM.BASE_URL,
                         default_headers={"HTTP-Referer": "https://levelshift.local",
                                          "X-Title": "Ticket Intelligence System"})
    return _client


def chat(messages: list[dict], temperature: float = 0.2,
         max_tokens: int = 700, json_mode: bool = False) -> str:
    """Return the assistant text for a chat-completion request."""
    if LLM.use_mock():
        return _mock_response(messages, json_mode)
    try:
        kwargs = dict(model=LLM.MODEL, messages=messages,
                      temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = _get_client().chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
    except Exception as e:  # network/key/model errors -> graceful mock fallback
        return _mock_response(messages, json_mode,
                              note=f"[live call failed: {type(e).__name__}; mock used]")


# --------------------------- deterministic mock ---------------------------
_CATEGORY_HINTS = {
    "Billing": ["charg", "invoice", "payment", "refund", "bill", "subscription"],
    "Login": ["log in", "login", "password", "sign in", "2fa", "authentication", "locked out"],
    "Technical": ["slow", "timeout", "crash", "error 500", "disconnect", "sync", "loading"],
    "Feature Request": ["add", "feature", "would like", "support", "integrate", "request"],
    "Account": ["account", "email address", "team member", "downgrade", "delete", "workspace"],
    "Bug": ["bug", "duplicate", "wrong", "incorrect", "disappear", "twice"],
}


def _guess_category(text: str) -> str:
    t = text.lower()
    best, score = "Technical", 0
    for cat, kws in _CATEGORY_HINTS.items():
        s = sum(1 for k in kws if k in t)
        if s > score:
            best, score = cat, s
    return best


def _last_user(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def _extract_ticket(user: str) -> str:
    """Pull the actual ticket text. Prompts format it as Ticket: "...". Few-shot
    prompts contain example tickets too, so take the LAST match (the real one)."""
    matches = re.findall(r'Ticket:\s*"(.+?)"', user, re.S)
    if matches:
        return matches[-1].strip()
    return user.strip()


def _mock_response(messages: list[dict], json_mode: bool, note: str = "") -> str:
    """Produce a plausible, deterministic response derived from the ticket text."""
    ticket = _extract_ticket(_last_user(messages))
    issue = ticket[:300].strip()
    cat = _guess_category(ticket)
    urgent = any(w in ticket.lower() for w in
                 ["urgent", "critical", "high", "cannot", "can't", "locked", "charged twice"])
    payload = {
        "summary": f"Customer reports a {cat.lower()} issue: {issue[:140]}",
        "category": cat,
        "priority": "High" if urgent else "Medium",
        "suggested_solution": {
            "Billing": "Verify the billing record, explain the charge, and route to the billing team for any adjustment (do not promise a refund directly).",
            "Login": "Guide the customer through the secure password-reset flow and verify 2FA setup; confirm identity per security policy before any account change.",
            "Technical": "Ask for browser/app version and error timestamp, suggest cache clear and retry, and check service status for the affected component.",
            "Feature Request": "Thank the customer, log the request in the product backlog, and share any existing workaround.",
            "Account": "Verify identity, then walk through the requested account change following data-handling policy.",
            "Bug": "Reproduce the reported behaviour, capture steps and screenshots, and file a defect ticket with severity.",
        }[cat],
        "troubleshooting_steps": [
            "Confirm the customer's product and account details.",
            "Reproduce or verify the reported behaviour.",
            f"Apply the standard {cat.lower()} remediation steps.",
            "Confirm resolution with the customer and document the outcome.",
        ],
        "escalation_recommendation": (
            "Escalate to Tier-2 / on-call: high-impact or access-blocking issue."
            if urgent else "No escalation needed; handle at Tier-1."
        ),
    }
    if note:
        payload["_note"] = note
    if json_mode:
        return json.dumps(payload, indent=2)
    # human-readable form
    return (
        f"Summary: {payload['summary']}\n\n"
        f"Suggested Solution: {payload['suggested_solution']}\n\n"
        f"Troubleshooting Steps:\n" +
        "\n".join(f"  {i}. {s}" for i, s in enumerate(payload['troubleshooting_steps'], 1)) +
        f"\n\nEscalation: {payload['escalation_recommendation']}" +
        (f"\n\n{note}" if note else "")
    )


if __name__ == "__main__":
    print("provider:", provider_name())
    print(chat([{"role": "user",
                 "content": 'Ticket: "I was charged twice for CloudSync and cannot get a receipt."'}],
               json_mode=True))
