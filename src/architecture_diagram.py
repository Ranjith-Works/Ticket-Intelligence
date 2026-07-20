"""Render the end-to-end architecture diagram to reports/figures/00_architecture.png.

Pure-matplotlib (no node/mermaid-cli needed), so it reproduces with the same
toolchain as the EDA figures. Mirrors the mermaid flow in docs/architecture.md.

Run:  python -m src.architecture_diagram
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import PATHS

# stage palette
C = {
    "data":     "#4C78A8",
    "ml":       "#54A24B",
    "context":  "#E45756",
    "prompt":   "#B279A2",
    "llm":      "#9D755D",
    "harness":  "#F58518",
    "delivery": "#72B7B2",
}
TXT = "#1a1a1a"


def _box(ax, x, y, w, h, text, color, fontsize=9, text_color="white", bold=True):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.6",
        linewidth=1.2, edgecolor="white", facecolor=color, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=text_color, weight="bold" if bold else "normal", zorder=3)


def _arrow(ax, x1, y1, x2, y2, color="#555", style="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle="arc3,rad=0", zorder=1))


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 9.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97.5, "Enterprise Ticket Intelligence — End-to-End Architecture",
            ha="center", va="center", fontsize=14, weight="bold", color=TXT)

    # --- main spine (center x=50) ---
    _box(ax, 50, 90, 30, 6, "Customer Ticket", C["data"], 11)
    _box(ax, 50, 79, 34, 6, "NLP Preprocessing\nclean · tokenize · lemmatize · TF-IDF", C["data"], 8.5)
    _box(ax, 50, 68, 34, 6.5, "ML Classifier  (LR / RF / SVM)\n→ Category + Confidence  ·  Rule-based Priority", C["ml"], 8.5)
    _box(ax, 50, 47, 28, 6.5, "Prompt Assembly", C["prompt"], 10.5)
    _box(ax, 50, 36, 30, 6, "LLM  ·  OpenRouter / offline mock", C["llm"], 9.5)
    _box(ax, 50, 25.5, 24, 5.5, "AI Response", C["llm"], 10)

    _arrow(ax, 50, 87, 50, 82)
    _arrow(ax, 50, 76, 50, 71.3)
    _arrow(ax, 50, 64.7, 50, 50.3)     # ML -> prompt
    _arrow(ax, 50, 43.7, 50, 39)       # prompt -> llm
    _arrow(ax, 50, 33, 50, 28.3)       # llm -> response

    # --- left: Context Engineering / RAG feeding Prompt Assembly ---
    ax.add_patch(FancyBboxPatch((3, 55), 26, 30, boxstyle="round,pad=0.3",
                 linewidth=1, edgecolor=C["context"], facecolor="#fdecec", zorder=0))
    ax.text(16, 83, "Context Engineering (RAG)", ha="center", fontsize=9,
            weight="bold", color=C["context"])
    _box(ax, 16, 78, 22, 5, "Embed query (TF-IDF)", C["context"], 8)
    _box(ax, 16, 71, 22, 5, "Vector Store  (doc chunks)", C["context"], 8)
    _box(ax, 16, 64, 22, 5, "Similarity search · top-k", C["context"], 8)
    _box(ax, 16, 57, 22, 5, "Retrieved Context", C["context"], 8)
    _arrow(ax, 16, 75.5, 16, 73.5, color=C["context"])
    _arrow(ax, 16, 68.5, 16, 66.5, color=C["context"])
    _arrow(ax, 16, 61.5, 16, 59.5, color=C["context"])
    _arrow(ax, 27, 57, 40, 48.5, color=C["context"])   # retrieved ctx -> prompt
    _arrow(ax, 50, 87, 16, 80.5, color="#999", ls="--", lw=1.2)  # ticket -> RAG

    # --- left-lower: Context Package feeding Prompt Assembly ---
    _box(ax, 16, 47, 24, 8.5,
         "System Instructions\n+ Business Rules (BR-01…12)\n+ Prompt Template",
         C["prompt"], 8, text_color="white")
    _arrow(ax, 28, 47, 36, 47, color=C["prompt"])

    # --- right: Harness Engineering ---
    ax.add_patch(FancyBboxPatch((66, 8), 31, 34, boxstyle="round,pad=0.3",
                 linewidth=1, edgecolor=C["harness"], facecolor="#fef1e3", zorder=0))
    ax.text(81.5, 40, "Harness Engineering", ha="center", fontsize=9,
            weight="bold", color=C["harness"])
    _box(ax, 81.5, 35, 28, 7.6,
         "9 Evaluators\ncategory · priority · hallucination\npolicy · completeness · grammar\nsecurity · PII · toxicity",
         C["harness"], 6.6)
    _box(ax, 81.5, 26.5, 22, 5, "Weighted Score / 100", C["harness"], 8.5)
    _box(ax, 81.5, 19, 24, 5.5, "Pass ≥ 70  +  safety floors?", C["harness"], 8)
    _box(ax, 81.5, 12, 24, 5, "Error Classification", C["harness"], 8)
    _arrow(ax, 81.5, 31.5, 81.5, 29, color=C["harness"])
    _arrow(ax, 81.5, 24, 81.5, 21.7, color=C["harness"])
    _arrow(ax, 81.5, 16.2, 81.5, 14.5, color=C["harness"])
    _arrow(ax, 62, 25.5, 68, 30, color=C["harness"])   # AI response -> harness
    _arrow(ax, 50, 64.7, 68, 34, color="#999", ls="--", lw=1.0)  # category -> harness

    # --- delivery ---
    _box(ax, 30, 12, 30, 6, "Streamlit App  (6 pages)", C["delivery"], 9)
    _box(ax, 30, 4.5, 30, 5.5, "FastAPI REST  (/predict /analyze /evaluate)", C["delivery"], 8)
    _arrow(ax, 68, 12, 45, 12, color=C["delivery"])          # harness pass -> streamlit
    _arrow(ax, 30, 22.7, 30, 15, color="#999", ls="--", lw=1.0)  # response -> delivery
    ax.text(30, 18.6, "shipped only if harness passes", ha="center",
            fontsize=7, style="italic", color="#666")

    PATHS.FIGURES.mkdir(parents=True, exist_ok=True)
    out = PATHS.FIGURES / "00_architecture.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
