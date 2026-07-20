"""Central config + paths. Import `from config import PATHS, LLM` everywhere."""
from __future__ import annotations
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

ROOT = Path(__file__).resolve().parent


class PATHS:
    ROOT = ROOT
    DATA_RAW = ROOT / "data" / "raw" / "tickets.csv"
    DATA_CLEAN = ROOT / "data" / "processed" / "tickets_clean.csv"
    MODELS = ROOT / "models"
    MODEL_FILE = ROOT / "models" / "ticket_category_model.joblib"
    TFIDF_FILE = ROOT / "models" / "tfidf_vectorizer.joblib"
    LABEL_ENCODER = ROOT / "models" / "label_encoder.joblib"
    METRICS = ROOT / "models" / "metrics.json"
    FIGURES = ROOT / "reports" / "figures"
    EVAL_DATASET = ROOT / "src" / "harness" / "eval_dataset.json"
    CONTEXT_DIR = ROOT / "src" / "context"
    RAG_INDEX = ROOT / "models" / "rag_index.joblib"


class LLM:
    API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
    MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free").strip()
    BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    FORCE_MOCK = os.getenv("LLM_FORCE_MOCK", "0").strip() in {"1", "true", "True"}

    @classmethod
    def use_mock(cls) -> bool:
        return cls.FORCE_MOCK or not cls.API_KEY


# Domain constants (single source of truth across phases)
CATEGORIES = ["Billing", "Technical", "Login", "Feature Request", "Account", "Bug"]
PRIORITIES = ["Low", "Medium", "High"]
STATUSES = ["Open", "Closed"]
PRODUCTS = ["CloudSync", "PayFlow", "InsightHub", "AuthGuard", "TeamBoard", "DataPipe"]

RANDOM_SEED = 42
