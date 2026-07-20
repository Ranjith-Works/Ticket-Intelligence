"""Phase 6: Retrieval-Augmented Generation.

Pipeline:  question -> embed -> vector store -> similarity search -> retrieved
context -> LLM -> response.

Embeddings here use TF-IDF vectors + cosine similarity so the whole system runs
offline with no API/model download. In production, swap `_Embedder` for a real
embedding model (OpenAI text-embedding-3, Cohere, or sentence-transformers) —
the retrieve()/build_index() interface stays identical.

Context chunking: each product-doc file is one logical chunk (Authentication,
Payments, Reports, Dashboard, User Management), further split into sub-sections
so retrieval returns focused passages.

Run:  python -m src.context.rag
"""
from __future__ import annotations
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import PATHS
from src.nlp_pipeline import clean_text

DOCS_DIR = PATHS.CONTEXT_DIR / "product_docs"


@dataclass
class Chunk:
    chunk_id: str
    source: str      # logical chunk name (file stem)
    heading: str     # sub-section heading
    text: str


def _split_sections(md: str) -> list[tuple[str, str]]:
    """Split a markdown doc into (heading, body) on '## ' section headers."""
    parts = re.split(r"\n(?=##\s)", md)
    out = []
    for p in parts:
        m = re.match(r"##+\s*(.+)", p.strip())
        heading = m.group(1).strip() if m else "Overview"
        out.append((heading, p.strip()))
    return out


def load_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for f in sorted(DOCS_DIR.glob("*.md")):
        source = f.stem
        md = f.read_text(encoding="utf-8")
        for i, (heading, body) in enumerate(_split_sections(md)):
            chunks.append(Chunk(f"{source}#{i}", source, heading, body))
    return chunks


class RagIndex:
    def __init__(self, chunks: list[Chunk], vectorizer: TfidfVectorizer, matrix):
        self.chunks = chunks
        self.vectorizer = vectorizer
        self.matrix = matrix

    def retrieve(self, query: str, k: int = 3, min_score: float = 0.02):
        qv = self.vectorizer.transform([clean_text(query)])
        sims = cosine_similarity(qv, self.matrix).ravel()
        order = np.argsort(sims)[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order if sims[i] >= min_score]

    def context_for(self, query: str, k: int = 3) -> str:
        hits = self.retrieve(query, k)
        if not hits:
            return ""
        return "\n\n---\n".join(
            f"[{c.source} :: {c.heading} | score={s:.2f}]\n{c.text}" for c, s in hits)


def build_index(save: bool = True) -> RagIndex:
    chunks = load_chunks()
    corpus = [clean_text(c.text) for c in chunks]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    matrix = vec.fit_transform(corpus)
    idx = RagIndex(chunks, vec, matrix)
    if save:
        PATHS.MODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump({"chunks": chunks, "vectorizer": vec, "matrix": matrix}, PATHS.RAG_INDEX)
    return idx


def load_index() -> RagIndex:
    if not PATHS.RAG_INDEX.exists():
        return build_index()
    try:
        d = joblib.load(PATHS.RAG_INDEX)
        return RagIndex(d["chunks"], d["vectorizer"], d["matrix"])
    except Exception:
        # stale/incompatible pickle (e.g. built under __main__) -> rebuild
        return build_index()


if __name__ == "__main__":
    idx = build_index()
    print(f"Indexed {len(idx.chunks)} chunks from {DOCS_DIR.name}/\n")
    for q in ["password reset email never arrives",
              "charged twice for my subscription",
              "dashboard keeps timing out on export"]:
        print(f"Q: {q}")
        for c, s in idx.retrieve(q, k=2):
            print(f"   -> {c.source} :: {c.heading}  (score {s:.2f})")
        print()
