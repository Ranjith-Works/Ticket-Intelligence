# Architecture — Enterprise Ticket Intelligence System

## End-to-end flow

```mermaid
flowchart TD
    A[Customer Ticket] --> B[NLP Preprocessing<br/>clean · tokenize · lemmatize · TF-IDF]
    B --> C[ML Classifier<br/>LR / RF / SVM]
    C --> D[Predicted Category + Confidence]
    A --> E[Rule-based Priority]

    A --> F[RAG Retrieval]
    subgraph Context Engineering
        F --> G[Embed query<br/>TF-IDF vector]
        G --> H[(Vector Store<br/>doc chunks)]
        H --> I[Similarity Search<br/>cosine top-k]
        I --> J[Retrieved Context]
    end

    D --> K[Prompt Assembly]
    E --> K
    J --> K
    L[System Instructions<br/>+ Business Rules<br/>+ Prompt Template] --> K
    K --> M[LLM<br/>OpenRouter / mock]
    M --> N[AI Response]

    N --> O{Evaluation Harness}
    D --> O
    subgraph Harness Engineering
        O --> P[9 Evaluators<br/>category · priority · hallucination<br/>policy · completeness · grammar<br/>security · PII · toxicity]
        P --> Q[Weighted Score /100]
        Q --> R{Pass ≥ 70<br/>+ safety floors?}
        R -->|Fail| S[Error Classification]
    end
    R -->|Pass| T[Ship to Agent]
    S --> T

    subgraph Delivery
        T --> U[Streamlit App]
        T --> V[FastAPI REST]
    end
```

## Components → code
| Layer | Module |
|---|---|
| Data prep | `src/generate_dataset.py`, `src/data_prep.py` |
| EDA | `src/eda.py`, `notebooks/02_eda.ipynb` |
| NLP | `src/nlp_pipeline.py` |
| ML | `src/train_model.py` → `models/*.joblib` |
| GenAI | `src/genai.py`, `src/llm_provider.py` |
| Context / RAG | `src/context/` (docs, templates, `rag.py`) |
| Harness | `src/harness/` (evaluators, scorer, regression) |
| Orchestrator | `src/pipeline.py` |
| App | `app/streamlit_app.py` |
| API | `api/main.py` |

## JSON contract (API)
Request → `POST /analyze`
```json
{ "ticket": "I was charged twice for my PayFlow subscription.", "use_rag": true }
```
Response
```json
{
  "category": "Billing",
  "category_confidence": 0.57,
  "priority": "High",
  "response_text": "...",
  "retrieved_context": "[payments :: FAQs | score=0.19] ...",
  "provider": "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free"
}
```
