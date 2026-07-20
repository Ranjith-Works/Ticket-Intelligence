"""Live LLM path verifier.

Unlike src.llm_provider.chat(), this does NOT swallow errors into a mock
fallback. It reports the true state so you know the live OpenRouter path works:

  python verify_llm.py
"""
from __future__ import annotations
import sys
from config import LLM
from src import llm_provider


def main() -> int:
    print(f"provider_name(): {llm_provider.provider_name()}")
    print(f"model:           {LLM.MODEL}")
    print(f"base_url:        {LLM.BASE_URL}")
    print(f"key present:     {bool(LLM.API_KEY)} "
          f"(len={len(LLM.API_KEY)}, prefix={LLM.API_KEY[:8]!r})")
    print(f"FORCE_MOCK:      {LLM.FORCE_MOCK}")
    print("-" * 60)

    if LLM.use_mock():
        why = "LLM_FORCE_MOCK=1" if LLM.FORCE_MOCK else "no OPENROUTER_API_KEY in .env"
        print(f"MOCK MODE ACTIVE ({why}). Live path NOT exercised.")
        print("Add your key to .env (OPENROUTER_API_KEY=...) and rerun.")
        return 2

    # Direct call — surface the real error instead of falling back to mock.
    print("Calling OpenRouter live (no fallback)...")
    client = llm_provider._get_client()
    resp = client.chat.completions.create(
        model=LLM.MODEL,
        messages=[{"role": "user",
                   "content": 'Reply with exactly: LIVE OK'}],
        temperature=0.0, max_tokens=20,
    )
    text = (resp.choices[0].message.content or "").strip()
    print(f"LIVE RESPONSE:   {text!r}")
    usage = getattr(resp, "usage", None)
    if usage:
        print(f"tokens:          prompt={usage.prompt_tokens} "
              f"completion={usage.completion_tokens}")
    print("-" * 60)
    print("LIVE LLM PATH VERIFIED ✔")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # loud, with the real cause
        print(f"\nLIVE CALL FAILED: {type(e).__name__}: {e}")
        print("Check: key validity, model id, and network access to openrouter.ai.")
        sys.exit(1)
