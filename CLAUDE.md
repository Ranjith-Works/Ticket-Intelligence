# CLAUDE.md — Project context for Claude Code

Context for AI-assisted development and AI-assisted customer support in this repo.
This file complements the **Context Package** in `src/context/` (system
instructions, business rules, product docs, prompt templates) — read those before
generating any customer-facing support content.

## What this project is
Enterprise Ticket Intelligence System: predicts a ticket's **category** (ML),
generates a **RAG-grounded response** (LLM), and **evaluates** every response with
an automated harness before it ships. Spans data prep → EDA → ML/NLP → GenAI →
context engineering → harness → Streamlit app → FastAPI.

## How to run
Always use the **project venv** interpreter (a broken base Python can raise
`Failed to import encodings` on script-by-path startup).

```bash
python run_all.py                         # one-command reproducible build
python -m src.<module>                    # run any single phase (see README)
python -m streamlit run app/streamlit_app.py
python -m uvicorn api.main:app --reload   # REST API -> http://localhost:8000/docs
python verify_llm.py                      # live OpenRouter check (fails loud)
```

## Conventions (follow these)
- **Logic lives in `.py`; notebooks narrate and import it.** Never duplicate
  pipeline logic into a notebook. `config.py` (`PATHS`, `LLM`, domain constants)
  is the single source of truth — import from it, don't hardcode paths.
- **`clean_text()` in `src/nlp_pipeline.py`** is the one text normalizer, reused at
  train and inference time — keep train/serve consistent, don't fork it.
- **Category = ML model; priority = rules; response = LLM.** Don't ask the LLM to
  classify when the trained model exists.
- Every generated response must pass the **harness** (`src/harness/`) before it is
  considered shippable; respect the hard safety floors (no refund promises, no PII,
  no toxic content, correct classification).

## LLM configuration
- Live via **OpenRouter** (`nvidia/nemotron-3-ultra-550b-a55b:free`); key in `.env`
  as `OPENROUTER_API_KEY`. No key (or `LLM_FORCE_MOCK=1`) → deterministic offline
  **mock** provider, so the system is fully demoable without network/keys.
- The **documented harness benchmark is the mock result** (deterministic, so it's
  reproducible). Reproduce it with `LLM_FORCE_MOCK=1 python run_all.py`.

## Safety / data
All data is **synthetic** — no real PII or confidential information. Never commit
`.env` (it holds a live API key; it is git-ignored).

## Where things are
- Architecture: `docs/architecture.md` + `reports/figures/00_architecture.png`
- Report: `docs/PROJECT_REPORT.md`
- Context package: `src/context/`
- Harness: `src/harness/` (evaluators, scorer, regression, `eval_dataset.json`)
