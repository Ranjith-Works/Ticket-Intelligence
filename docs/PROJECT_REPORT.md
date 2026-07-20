# Enterprise AI-Powered Customer Support Ticket Intelligence System
### Capstone Project Report — AIML + Context Engineering + Harness Engineering

---

## 1. Executive Summary
Support teams spend excessive time manually categorizing, prioritizing, and
responding to thousands of tickets, producing slow and inconsistent service. This
project delivers an end-to-end **Ticket Intelligence System** that:

- **Predicts** a ticket's category with a machine-learning model (~84% accuracy,
  0.97 ROC-AUC).
- **Generates** a professional, policy-compliant response using an LLM grounded in
  product documentation via **Retrieval-Augmented Generation (RAG)**.
- **Evaluates** every generated response with an automated **Harness** that scores
  quality/safety out of 100 and blocks unsafe or incorrect answers before delivery.

The system is exposed through a **Streamlit** application and a **FastAPI** REST
service, and is fully reproducible with `python run_all.py`. It runs offline with a
deterministic mock LLM and switches to a live model (OpenRouter,
`nvidia/nemotron-3-ultra-550b-a55b`) simply by supplying an API key.

---

## 2. Dataset
A **synthetic dataset of 1,340 raw records** (1,228 after cleaning) was generated
deterministically (`src/generate_dataset.py`). Synthetic data was chosen to avoid
any PII/confidential exposure while giving full control over signal and noise.

**Schema:** Ticket ID, Customer Name, Product, Issue Description, Category,
Priority, Status, Created Date, Resolution Time (hrs).

To make the modelling realistic, the generator injects controlled difficulty:
- **Category-specific vocabulary** for six categories (Billing, Technical, Login,
  Feature Request, Account, Bug) across six products.
- **15% ambiguous/generic** tickets with weak textual signal.
- **8% typos** and **6% label noise** between *confusable* category pairs
  (e.g. Account↔Billing), mimicking inconsistent human tagging.
- Deliberate **dirt** for the cleaning phase: missing values, duplicate rows,
  resolution-time outliers, and mixed-case categoricals.

---

## 3. Phase 1 — Data Preparation
`src/data_prep.py` performs, in order: normalize messy categorical strings →
impute missing values (mode for categoricals, **median** for the skewed numeric)
→ drop duplicates on content → remove resolution-time **outliers via the IQR
rule** → dtype conversion (ordered categorical Priority, datetime) → derive
`Month` and `DescLength`. Result: **1,228 clean rows, zero missing values**, saved
to `data/processed/tickets_clean.csv`.

Encoding (`OneHotEncoder`) and scaling (`StandardScaler`) are applied inside the
ML pipeline (Section 5) rather than pre-baked, to prevent train/test leakage.

---

## 4. Phase 2 — Exploratory Data Analysis
`src/eda.py` (and `notebooks/02_eda.ipynb`) generate the six required figures into
`reports/figures/`: category distribution, priority distribution, correlation
heatmap, resolution-time distribution, top products by volume, and monthly trends.

![Ticket category distribution](../reports/figures/01_category_distribution.png)
*Figure 1 — Ticket category distribution (fairly balanced; Account highest).*

![Priority distribution](../reports/figures/02_priority_distribution.png)
*Figure 2 — Priority distribution (Medium dominates).*

![Correlation heatmap](../reports/figures/03_correlation_heatmap.png)
*Figure 3 — Correlation heatmap of numeric features.*

![Resolution-time distribution](../reports/figures/04_resolution_time_distribution.png)
*Figure 4 — Resolution-time distribution (right-skewed even post-outlier-removal).*

![Top products by volume](../reports/figures/05_top_products.png)
*Figure 5 — Top products by ticket volume (AuthGuard highest).*

![Monthly ticket trends](../reports/figures/06_monthly_trends.png)
*Figure 6 — Monthly ticket volume trend.*

**Selected business insights (11 produced):**
1. Categories are fairly balanced (Account highest ≈17.7%), so a single multiclass
   classifier is appropriate.
2. High-priority tickets resolve fastest (≈10h vs ≈43h for Low), confirming SLA
   discipline on urgent work.
3. One product dominates ticket volume — a target for stability/UX investment.
4. Resolution time is right-skewed even post-outlier-removal ⇒ report **median**,
   not mean, for SLAs.
5. Description length barely correlates with resolution time (|r|≈0.1).
6. ~64% of tickets are Closed; the ~36% open backlog needs monitoring.
7. Feature Requests take longest on average — candidate for a dedicated playbook.
8–11. Monthly peak identified for capacity planning; per-category most-affected
products isolate where root-cause analysis should focus.

---

## 5. Phases 3 & 4 — NLP Pipeline and Machine Learning
**NLP (`src/nlp_pipeline.py`):** lowercase → URL/digit stripping → tokenization →
stopword removal → **POS-aware WordNet lemmatization** → TF-IDF (1–2 grams, 3,000
features, sublinear TF). The same `clean_text()` is reused at train and inference
time to eliminate skew.

**Modelling (`src/train_model.py`):** an sklearn `Pipeline`
(`ColumnTransformer[TF-IDF(text) + OneHot(Product)]` → classifier) with a stratified
80/20 split, **5-fold cross-validation**, and **GridSearch** hyperparameter tuning.
Three algorithms were compared.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (OVR) | CV F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.833 | 0.840 | 0.834 | 0.834 | **0.972** | 0.829 |
| **Random Forest (best)** | **0.837** | **0.861** | 0.836 | **0.843** | 0.964 | 0.826 |
| Linear SVM | 0.833 | 0.841 | 0.834 | 0.834 | 0.969 | 0.833 |

Random Forest was selected on macro-F1 and saved with **Joblib**
(`models/ticket_category_model.joblib`) alongside the label encoder and metrics.
The confusion is concentrated in the Account↔Billing pair — exactly the noise we
injected — which validates that the pipeline is learning genuine signal rather
than memorizing.

**Engineering note (bug found & fixed):** an early version included `DescLength` as
a feature. Because the evaluation tickets were far longer than any training ticket,
the linear models **extrapolated the out-of-range length into a confident wrong
class** (everything → "Billing" at 1.00 confidence). Removing the numeric feature
and predicting from **text + Product** eliminated the train/serve skew and restored
sensible confidences. This is documented as a lesson in feature robustness.

---

## 6. Phase 5 — Generative AI Integration
`src/genai.py` implements three prompting strategies, each producing an **issue
summary, suggested solution, troubleshooting steps, and escalation
recommendation**:
- **Zero-shot** — task instructions only.
- **Few-shot** — two worked examples establish format and policy tone.
- **Role prompt** — a Senior Support Assistant system persona with explicit
  security/billing guardrails.

`src/llm_provider.py` targets the **OpenRouter** Chat Completions API
(OpenAI-compatible) and falls back to a **deterministic offline mock** when no key
is present, so the whole system is demoable without network access. On live models
the three strategies diverge meaningfully; the mock is deterministic by design.

---

## 7. Phase 6 — Context Engineering
The **Context Package** (`src/context/`) gives the LLM what it needs without
stuffing the entire knowledge base into every prompt:

- **System Instructions** — persona, hard rules (no invented features, no PII,
  no direct refunds, verify identity, escalate criticals).
- **Business Rules** — 12 numbered policies (BR-01…BR-12) also enforced by the
  harness.
- **Product Documentation** — chunked into five logical domains (Authentication,
  Payments, Reports, Dashboard, User Management), each with Features, FAQs, Known
  Issues, Error Codes, API, and manual excerpts (35 sub-section chunks total).
- **Prompt Templates** — reusable `classify / summarize / root_cause / respond`.
- **RAG** (`rag.py`) — query → **TF-IDF embedding** → **vector store** → **cosine
  similarity top-k** → retrieved context → LLM. The interface is
  production-swappable for a dense embedding model + vector DB (FAISS/Chroma).

**Context compression** is achieved by retrieving only top-k relevant chunks,
thresholding on similarity, extractive sub-section trimming, offline
summarization, deduplication, and token budgeting (see `docs/context_engineering.md`).

---

## 8. Phase 7 — Harness Engineering
The evaluation harness (`src/harness/`) automatically validates AI responses
before deployment.

**Benchmark:** `eval_dataset.json` with **easy / medium / complex** tiers.

**Nine validators** (`evaluators.py`): correct category, correct priority,
hallucination detection (error-code/API grounding vs docs), policy compliance,
completeness, grammar/readability, security compliance, PII leakage, toxic content.

**Scoring framework** (`scorer.py`) maps these onto six weighted metrics summing to
100 — Accuracy 25, Completeness 20, Hallucination 20, Policy 15, Readability 10,
Security 10 — with **hard safety floors**: a response that promises a refund, leaks
PII, is toxic, or is misclassified **fails regardless of its weighted total**.

**Error classification:** failures are typed as Hallucination, Missing Context,
Incorrect Classification, Unsafe Response, or Incomplete Answer.

**Results:** 12 cases, **75% pass rate, average 93.55/100**, with a clean
difficulty gradient (easy 97.1 → medium 94.1 → complex 89.4). The three failures
are one incomplete answer and the two genuinely ambiguous complex tickets the ML
model gets wrong — i.e. the harness surfaces the model's real weak spots.

**Regression & versioning** (`regression.py`): freezes a **golden baseline** and
flags score regressions beyond a tolerance; compares **prompt versions v1/v2/v3**
and reports the best; and runs a **failure self-test** feeding five crafted bad
responses (refund promise, wrong category, hallucinated code, PII leak, empty
answer) — **all 5 are correctly caught and typed**, proving the harness fails
loudly rather than silently passing.

---

## 9. Phase 8 — Streamlit Application
`app/streamlit_app.py` provides six pages: **Home** (overview + live model
metrics), **Upload Dataset** (CSV preview + distributions), **Prediction**
(category + priority), **AI Assistant** (RAG-grounded response), **Context Viewer**
(retrieved chunks with scores), and **Evaluation Dashboard** (per-ticket harness
score, pass/fail, metric bars, and the latest benchmark summary). All six pages
were verified headlessly via Streamlit `AppTest` with zero exceptions.

![Home page](../reports/screenshots/app_home.png)
*Figure 7 — Home: project overview and live model metrics.*

![Upload Dataset page](../reports/screenshots/app_upload.png)
*Figure 8 — Upload Dataset: CSV preview and category/priority distributions.*

![Prediction page](../reports/screenshots/app_prediction.png)
*Figure 9 — Prediction page: ML category + suggested priority.*

![AI Assistant page](../reports/screenshots/app_ai_assistant.png)
*Figure 10 — AI Assistant: RAG-grounded response (summary, solution, steps, escalation).*

![Context Viewer page](../reports/screenshots/app_context_viewer.png)
*Figure 11 — Context Viewer: retrieved documentation chunks with similarity scores.*

![Evaluation Dashboard page](../reports/screenshots/app_evaluation.png)
*Figure 12 — Evaluation Dashboard: per-ticket harness score and pass/fail.*

---

## 10. Phase 9 — Deployment
`api/main.py` (FastAPI) exposes `GET /health`, `POST /predict`, `POST /analyze`,
and `POST /evaluate` with **Pydantic-typed JSON** request/response and
auto-generated OpenAPI docs at `/docs`. The trained model is loaded from Joblib at
first request (cached). Example:

```
POST /analyze  { "ticket": "I was charged twice for PayFlow", "use_rag": true }
->             { "category": "Billing", "category_confidence": 0.57,
                 "priority": "High", "response_text": "...",
                 "retrieved_context": "...", "provider": "..." }
```

![FastAPI Swagger docs](../reports/screenshots/api_docs.png)
*Figure 13 — Auto-generated OpenAPI/Swagger docs at `/docs` (all four endpoints).*

![POST /analyze request and response](../reports/screenshots/api_analyze.png)
*Figure 14 — Executed POST /analyze showing the typed JSON request and response.*

---

## 11. Architecture
The end-to-end flow: ticket → NLP → ML category + rule priority; ticket → RAG
retrieval; category + context + rules + template → LLM → response → harness
(score + pass/fail + error type) → Streamlit / API. See also the mermaid source in
`docs/architecture.md`; the diagram below is reproducibly generated by
`src/architecture_diagram.py`.

![End-to-end architecture](../reports/figures/00_architecture.png)
*Figure 15 — End-to-end system architecture.*

---

## 12. Reproducibility, Limitations & Next Steps
**Reproducibility:** fixed random seed; `python run_all.py` rebuilds every artifact.

**Limitations:** synthetic data caps external validity; TF-IDF embeddings are
weaker than dense models; the harness evaluators are rule-based (fast and
deterministic but less nuanced than an LLM-judge).

**Next steps:** swap TF-IDF RAG for `text-embedding-3` + a vector DB; add an
LLM-as-judge alongside the rule-based evaluators; expand the benchmark; add
priority prediction as a second ML head; containerize the API and add CI that runs
the harness as a quality gate on every prompt change.

---

## 13. Deliverables Checklist
| Deliverable | Location |
|---|---|
| Source code | `src/`, `app/`, `api/`, `config.py`, `run_all.py` |
| Clean dataset | `data/processed/tickets_clean.csv` |
| Notebooks | `notebooks/01_data_prep · 02_eda · 03_ml` |
| Trained model | `models/*.joblib` + `metrics.json` |
| Streamlit app | `app/streamlit_app.py` (6 pages, AppTest-verified) |
| Context package | `src/context/` + `docs/context_engineering.md` |
| Harness package | `src/harness/` + `eval_dataset.json` + results |
| Architecture diagram | `docs/architecture.md` + `reports/figures/00_architecture.png` |
| Project report | this document |
