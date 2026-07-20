"""Phase 8: Streamlit application for the Ticket Intelligence System.

Pages: Home, Upload Dataset, Prediction, AI Assistant, Context Viewer,
Evaluation Dashboard. Wired to the shared src modules.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from config import PATHS, CATEGORIES, PRIORITIES  # noqa: E402

st.set_page_config(page_title="Ticket Intelligence System", page_icon="🎫", layout="wide")


# ---- lazy, cached resources (import heavy modules only when needed) ----
@st.cache_resource
def get_pipeline():
    from src import pipeline
    return pipeline


@st.cache_resource
def get_harness():
    from src.harness import run_harness, scorer
    return run_harness, scorer


@st.cache_data
def load_metrics():
    if PATHS.METRICS.exists():
        return json.loads(PATHS.METRICS.read_text(encoding="utf-8"))
    return None


PAGES = ["🏠 Home", "📤 Upload Dataset", "🔮 Prediction", "🤖 AI Assistant",
         "📚 Context Viewer", "✅ Evaluation Dashboard"]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
try:
    from src.llm_provider import provider_name
    st.sidebar.caption(f"LLM provider: `{provider_name()}`")
except Exception:
    pass


# ------------------------------- Home -------------------------------
if page == PAGES[0]:
    st.title("🎫 Enterprise Ticket Intelligence System")
    st.markdown(
        "AI-powered support-ticket triage: **ML category prediction**, "
        "**RAG-grounded GenAI responses**, and an **automated evaluation harness**."
    )
    c1, c2, c3 = st.columns(3)
    m = load_metrics()
    if m:
        best = m["best_model"]
        r = m["results"][best]
        c1.metric("Best ML model", best)
        c2.metric("Accuracy", f"{r['accuracy']*100:.1f}%")
        c3.metric("ROC-AUC (OVR)", r["roc_auc_ovr"])
    st.subheader("Pipeline")
    st.markdown(
        "1. **Data prep + EDA** → clean 1,200-row dataset\n"
        "2. **NLP + ML** → TF-IDF + LR/RF/SVM category classifier\n"
        "3. **Context Engineering** → system rules + chunked docs + RAG\n"
        "4. **GenAI** → zero/few/role prompts generate the response\n"
        "5. **Harness** → scores every response before it ships"
    )
    if m:
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(m["results"]).T[
            ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"]])


# --------------------------- Upload Dataset ---------------------------
elif page == PAGES[1]:
    st.title("📤 Upload Dataset")
    up = st.file_uploader("Upload a tickets CSV", type=["csv"])
    if up:
        df = pd.read_csv(up)
        st.success(f"Loaded {len(df)} rows, {df.shape[1]} columns.")
        st.dataframe(df.head(20))
        st.subheader("Missing values")
        st.write(df.isna().sum())
        if "Category" in df.columns:
            st.subheader("Category distribution")
            st.bar_chart(df["Category"].value_counts())
    else:
        st.info("No file uploaded. Showing the bundled clean dataset.")
        if PATHS.DATA_CLEAN.exists():
            df = pd.read_csv(PATHS.DATA_CLEAN)
            st.dataframe(df.head(20))
            st.bar_chart(df["Category"].value_counts())


# ----------------------------- Prediction -----------------------------
elif page == PAGES[2]:
    st.title("🔮 Ticket Category Prediction")
    txt = st.text_area("Issue description", "",
                       placeholder="e.g. I cannot log in to AuthGuard, the password reset email never arrives.")
    if st.button("Predict category", type="primary"):
        with st.spinner("Running ML model…"):
            pipe = get_pipeline()
            cat, conf = pipe.predict_category(txt)
            prio = pipe.rule_priority(txt)
        c1, c2 = st.columns(2)
        c1.metric("Predicted category", cat, f"{conf*100:.1f}% confidence")
        c2.metric("Suggested priority", prio)


# ---------------------------- AI Assistant ----------------------------
elif page == PAGES[3]:
    st.title("🤖 AI Assistant")
    txt = st.text_area("Customer ticket", "",
                       placeholder="e.g. The InsightHub dashboard keeps timing out when I export my monthly report.")
    use_rag = st.checkbox("Use RAG (retrieve product docs)", value=True)
    if st.button("Generate response", type="primary"):
        with st.spinner("Analyzing + generating…"):
            result = get_pipeline().analyze(txt, use_rag=use_rag)
        st.session_state["last_result"] = result
        c1, c2, c3 = st.columns(3)
        c1.metric("Category", result["category"], f"{result['category_confidence']*100:.0f}%")
        c2.metric("Priority", result["priority"])
        c3.metric("Provider", result["provider"])
        st.subheader("AI-generated response")
        st.write(result["response_text"])
        st.caption("Retrieved context available on the Context Viewer page.")


# --------------------------- Context Viewer ---------------------------
elif page == PAGES[4]:
    st.title("📚 Context Viewer")
    st.markdown("Shows the RAG context retrieved for a query (grounds the AI response).")
    q = st.text_input("Query", "", placeholder="e.g. charged twice for my subscription")
    k = st.slider("Chunks to retrieve (k)", 1, 5, 3)
    if st.button("Retrieve context", type="primary"):
        from src.context.rag import load_index
        idx = load_index()
        hits = idx.retrieve(q, k=k)
        if not hits:
            st.warning("No sufficiently-relevant chunks found.")
        for c, s in hits:
            with st.expander(f"{c.source} :: {c.heading}  —  score {s:.2f}"):
                st.markdown(c.text)


# ------------------------ Evaluation Dashboard ------------------------
elif page == PAGES[5]:
    st.title("✅ Evaluation Dashboard")
    st.markdown("Runs the harness over a ticket and shows metric scores + pass/fail.")
    default = st.session_state.get("last_result", {}).get("ticket", "")
    txt = st.text_area("Ticket to evaluate", default,
                       placeholder="e.g. I was charged twice for my PayFlow subscription this month.")
    exp_cat = st.selectbox("Expected category", CATEGORIES)
    exp_prio = st.selectbox("Expected priority", PRIORITIES, index=2)
    if st.button("Evaluate", type="primary"):
        run_harness, scorer = get_harness()
        case = {"id": "LIVE", "difficulty": "medium", "expected_category": exp_cat,
                "expected_priority": exp_prio, "must_include": [], "forbidden": []}
        cand = run_harness.build_candidate({"ticket": txt, **case})
        result = scorer.score_case(cand, case)
        c1, c2, c3 = st.columns(3)
        c1.metric("Harness score", f"{result['total_score']}/100")
        c2.metric("Status", "PASS ✅" if result["passed"] else "FAIL ❌")
        c3.metric("Error type", result["error_type"] or "none")
        st.subheader("AI response")
        st.write(cand["response_text"])
        st.subheader("Metric scores (0–1)")
        st.bar_chart(pd.Series(result["metric_scores"]))
        st.subheader("Evaluator detail")
        st.json({k: v for k, v in result["evaluators"].items()})

    st.markdown("---")
    st.subheader("Latest benchmark run")
    rf = PATHS.MODELS / "harness_results.json"
    if rf.exists():
        out = json.loads(rf.read_text(encoding="utf-8"))
        a = out["aggregate"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Pass rate", f"{a['pass_rate']*100:.0f}%")
        c2.metric("Avg score", f"{a['avg_score']}/100")
        c3.metric("Cases", a["n"])
        st.write("By difficulty:", a["avg_score_by_difficulty"])
        st.write("Error breakdown:", a["error_breakdown"] or "none")
