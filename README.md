# 🎫 Enterprise AI-Powered Ticket Intelligence System

An end-to-end system that **predicts ticket categories (ML)**, **generates
RAG-grounded support responses (GenAI)**, and **evaluates every response with an
automated harness** before it reaches a customer.

Built as a capstone spanning: Python · NumPy · Pandas · Data Cleaning · EDA ·
Machine Learning · NLP · Generative AI · Prompt Engineering · Context Engineering
· Harness Engineering · Streamlit · Deployment.

---

## Quick start
```bash
python -m pip install -r requirements.txt
cp .env.example .env         # optional: add your OpenRouter key
python run_all.py            # one-command build: dataset, model, RAG index, harness
streamlit run app/streamlit_app.py
```
`run_all.py` reproducibly rebuilds every artifact. Without an API key the system
runs on a **deterministic offline mock LLM**, so everything is demoable with zero
setup. Add `OPENROUTER_API_KEY` to `.env` to use the live model
(`nvidia/nemotron-3-ultra-550b-a55b:free`); verify it with `python verify_llm.py`.

> **Interpreter:** use a proper venv (`python -m venv .venv` → activate →
> `pip install -r requirements.txt`). A misconfigured base install can raise
> `Failed to import encodings` when launching a script by path; running inside a
> venv (or via `python -m <module>`) avoids it.

> **Reproducible benchmark:** the documented harness score (75% / 93.55) is the
> **mock** result, so it's stable run-to-run. To reproduce it exactly even with a
> live key present, force mock for that build:
> `LLM_FORCE_MOCK=1 python run_all.py` (PowerShell: `$env:LLM_FORCE_MOCK="1"`).

## Repository layout
```
config.py                 paths + domain constants + LLM config
run_all.py                one-command reproducible build
verify_llm.py             live OpenRouter check (fails loud, no mock fallback)
data/                     raw + processed CSV
src/
  generate_dataset.py     synthetic ticket generator (~1,300 base -> 1,340 raw with dirt)
  data_prep.py            Phase 1 cleaning -> tickets_clean.csv
  eda.py                  Phase 2 figures + insights
  architecture_diagram.py renders reports/figures/00_architecture.png
  nlp_pipeline.py         Phase 4 text pipeline (lemmatize + TF-IDF)
  train_model.py          Phase 3 LR/RF/SVM + CV + tuning -> joblib
  llm_provider.py         OpenRouter client + offline mock
  genai.py                Phase 5 zero/few/role prompt strategies
  pipeline.py             end-to-end orchestrator (ML + RAG + LLM)
  context/                Phase 6 context package
    system_instructions.md, business_rules.md
    product_docs/*.md     5 chunked domains (auth, payments, reports, dashboard, users)
    prompt_templates.py   classify / summarize / root_cause / respond
    rag.py                embed -> vector store -> retrieve
  harness/                Phase 7 evaluation harness
    eval_dataset.json     easy / medium / complex benchmark
    evaluators.py         9 validation criteria
    scorer.py             weighted 100-pt score + error classification
    regression.py         golden baseline, version comparison, failure self-test
notebooks/                01 data prep · 02 EDA · 03 NLP+ML
models/                   trained model, encoders, metrics, RAG index, results
app/streamlit_app.py      Phase 8 UI (6 pages)
api/main.py               Phase 9 FastAPI (predict/analyze/evaluate)
docs/                     architecture, context engineering, project report
reports/figures/          generated charts + architecture diagram
```

## Phase-by-phase commands
| Phase | Command |
|---|---|
| 1 Data | `python -m src.generate_dataset && python -m src.data_prep` |
| 2 EDA | `python -m src.eda` |
| 3+4 ML/NLP | `python -m src.train_model` |
| 5 GenAI | `python -m src.genai` |
| 6 RAG | `python -m src.context.rag` |
| 7 Harness | `python -m src.harness.run_harness` · `python -m src.harness.regression` |
| 8 App | `streamlit run app/streamlit_app.py` |
| 9 API | `uvicorn api.main:app --reload` → http://localhost:8000/docs |

## Results (current build)
- **ML:** LR/RF/SVM compared; best ≈ **84% accuracy, 0.97 ROC-AUC (OVR)**.
- **Harness:** 12-case benchmark, **75% pass / avg 93.6 / 100**, difficulty
  gradient easy>medium>complex; **5/5** crafted failures correctly caught.

## Notes
- **Interpreter:** run inside the project venv. The `Failed to import encodings`
  crash some machines hit on *script-by-path* startup is a broken base Python
  install, **not** a code or OneDrive issue — it does not occur from a venv, and
  `python -m <module>` works regardless. If `run_all.py` ever can't overwrite a
  figure (`PermissionError` on a `.png`), an editor/OS file-watcher has the image
  open; close previews and re-run, or run the phase modules individually.
- **Run phases individually** (equivalent to `run_all.py`, useful for debugging):
  ```
  python -m src.generate_dataset
  python -m src.data_prep
  python -m src.eda
  python -m src.train_model
  python -m src.context.rag
  python -m src.harness.run_harness
  python -m src.harness.regression
  ```
- All data is **synthetic** — no PII or confidential information.
