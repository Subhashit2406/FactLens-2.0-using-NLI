"""
FactLens — Streamlit Dashboard
================================
Run: streamlit run app/streamlit_app.py
"""

import json
import sys
import time
from pathlib import Path

import streamlit as st

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.runner import run_pipeline, FactLensResult
from pipeline.scoring import interpret_score

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FactLens — NLP Fact Checker",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Dark background ── */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    min-height: 100vh;
}

/* ── Hero header ── */
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #38bdf8, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    margin-bottom: 0;
    line-height: 1.1;
}
.hero-sub {
    text-align: center;
    color: #94a3b8;
    font-size: 1.05rem;
    margin-bottom: 2rem;
    font-weight: 400;
}

/* ── Score card ── */
.score-card {
    background: linear-gradient(135deg, rgba(30,30,60,0.9), rgba(20,20,45,0.9));
    border: 1px solid rgba(129,140,248,0.25);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.score-card:hover {
    transform: translateY(-2px);
    border-color: rgba(129,140,248,0.5);
}
.score-number {
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1;
}
.score-label {
    font-size: 0.85rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.3rem;
}

/* ── Verdict badge ── */
.badge-entailment   { background:#064e3b; color:#34d399; border:1px solid #059669; }
.badge-neutral      { background:#451a03; color:#fbbf24; border:1px solid #d97706; }
.badge-contradiction{ background:#4c0519; color:#f87171; border:1px solid #dc2626; }
.verdict-badge {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-block;
}

/* ── Claim card ── */
.claim-card {
    background: rgba(15,15,35,0.8);
    border: 1px solid rgba(100,100,140,0.3);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.9rem;
    transition: border-color 0.2s;
}
.claim-card:hover { border-color: rgba(129,140,248,0.5); }
.claim-text { color: #e2e8f0; font-size: 0.97rem; margin-bottom: 0.5rem; }
.citation-text { color: #64748b; font-size: 0.8rem; font-style: italic; }
.excerpt-text { color: #94a3b8; font-size: 0.85rem; margin-top: 0.4rem; border-left: 3px solid #3730a3; padding-left: 0.7rem; }

/* ── Missing concepts ── */
.concept-chip {
    display: inline-block;
    background: rgba(55,48,163,0.4);
    border: 1px solid rgba(99,102,241,0.4);
    color: #a5b4fc;
    border-radius: 999px;
    padding: 3px 12px;
    margin: 3px;
    font-size: 0.8rem;
}

/* ── Section header ── */
.section-header {
    color: #e2e8f0;
    font-size: 1.1rem;
    font-weight: 600;
    border-bottom: 1px solid rgba(129,140,248,0.2);
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(10,10,25,0.9);
    border-right: 1px solid rgba(129,140,248,0.1);
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    top_k = st.slider("Chunks retrieved per claim", min_value=1, max_value=10, value=5)
    use_bertscore = st.toggle("Enable BERTScore (slower, more accurate)", value=True)

    st.markdown("---")
    st.markdown("## 📚 Knowledge Base")

    kb_path = ROOT / "knowledge_base" / "faiss_index" / "index.faiss"
    meta_path = ROOT / "knowledge_base" / "metadata.db"

    if kb_path.exists() and meta_path.exists():
        import sqlite3
        conn = sqlite3.connect(str(meta_path))
        n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_books = conn.execute("SELECT COUNT(DISTINCT source_doc) FROM chunks WHERE source_type='textbook'").fetchone()[0]
        n_papers = conn.execute("SELECT COUNT(DISTINCT source_doc) FROM chunks WHERE source_type='paper'").fetchone()[0]
        conn.close()

        st.success("✅ Knowledge Base Ready")
        st.metric("Total Chunks", f"{n_chunks:,}")
        col1, col2 = st.columns(2)
        col1.metric("📖 Textbooks", n_books)
        col2.metric("📄 Papers", n_papers)
    else:
        st.warning("⚠️ Knowledge base not built.")
        st.markdown("""
        **To build:**
        ```bash
        # 1. Add PDFs to data/raw/books/
        # 2. Download papers:
        python scripts/download_papers.py
        # 3. Build index:
        python -m knowledge_base.build_kb
        ```
        """)

    st.markdown("---")
    st.markdown("**Domain (v1):** Natural Language Processing")
    st.markdown("**Models:** DeBERTa-v3-large NLI · multi-qa-mpnet")


# ──────────────────────────────────────────────────────────────────────────────
# Hero header
# ──────────────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🔬 FactLens</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Verify NLP explanations against trusted knowledge sources — '
    'textbooks & research papers</p>',
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Input area
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("### 📝 Enter Your Explanation")

EXAMPLE_TEXTS = {
    "— Select an example —": "",
    "BERT Explanation (correct)": (
        "BERT is a transformer-based model that uses bidirectional self-attention "
        "to pre-train deep language representations. It is pre-trained on two tasks: "
        "masked language modelling and next sentence prediction. BERT achieves state-of-the-art "
        "results on many NLP benchmarks by fine-tuning on downstream tasks."
    ),
    "Word2Vec Explanation (partially wrong)": (
        "Word2Vec is a model that generates word embeddings using a recurrent neural network. "
        "It was introduced by Mikolov et al. and uses a window-based approach to capture "
        "contextual word relationships. The embeddings can be used for many NLP tasks."
    ),
    "Transformer Attention (correct)": (
        "The Transformer architecture relies entirely on self-attention mechanisms and "
        "eliminates recurrence and convolutions. It consists of an encoder and decoder, "
        "each built from stacked self-attention layers and feed-forward networks. "
        "Positional encodings are added to the input embeddings to preserve sequence order."
    ),
}

col_ex, _ = st.columns([2, 3])
with col_ex:
    example_choice = st.selectbox("Load example", list(EXAMPLE_TEXTS.keys()))

default_text = EXAMPLE_TEXTS[example_choice]

user_text = st.text_area(
    "Paste your explanation here",
    value=default_text,
    height=160,
    placeholder="Enter your explanation of an NLP concept...",
    label_visibility="collapsed",
)

col_btn, col_hint = st.columns([1, 4])
with col_btn:
    analyze_clicked = st.button(
        "🔬 Analyze",
        type="primary",
        use_container_width=True,
        disabled=not (kb_path.exists() and meta_path.exists()),
    )
with col_hint:
    if not (kb_path.exists() and meta_path.exists()):
        st.warning("Build the knowledge base first (see sidebar).")

# ──────────────────────────────────────────────────────────────────────────────
# Pipeline execution
# ──────────────────────────────────────────────────────────────────────────────
if analyze_clicked and user_text.strip():
    with st.spinner("🔬 Analyzing your explanation…"):
        try:
            result: FactLensResult = run_pipeline(
                user_text.strip(),
                use_bertscore=use_bertscore,
                top_k=top_k,
            )
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            st.stop()

    st.session_state["result"] = result

# ── Render results if available ────────────────────────────────────────────────
if "result" in st.session_state:
    result: FactLensResult = st.session_state["result"]
    scores = result.scoring.sub_scores
    label, label_color = result.score_label()

    st.markdown("---")
    st.markdown("## 📊 Evaluation Report")

    # ── Score cards ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)

    def render_score_card(col, title: str, value: float, color: str):
        col.markdown(
            f"""<div class="score-card">
                <div class="score-number" style="color:{color}">{value}</div>
                <div class="score-label">{title}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    _, composite_color = interpret_score(scores.composite_100)
    render_score_card(c1, "Composite Score", scores.composite_100, composite_color)
    render_score_card(c2, "Accuracy (50%)", scores.accuracy_100, "#38bdf8")
    render_score_card(c3, "Completeness (30%)", scores.completeness_100, "#818cf8")
    render_score_card(c4, "Logic (20%)", scores.logic_100, "#34d399")

    st.markdown(
        f"<p style='text-align:center;margin-top:0.8rem;color:{composite_color};"
        f"font-weight:700;font-size:1.1rem;'>Overall: {label}</p>",
        unsafe_allow_html=True,
    )

    # ── Verdict summary ───────────────────────────────────────────────────────
    st.markdown("---")
    vs = result.scoring.verdict_summary
    sa, sb, sc = st.columns(3)
    sa.metric("✅ Supported Claims", vs.get("entailment", 0))
    sb.metric("⚠️ Neutral / Unverified", vs.get("neutral", 0))
    sc.metric("❌ Contradicted Claims", vs.get("contradiction", 0))

    # ── Per-claim breakdown ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">🔍 Per-Claim Breakdown</div>', unsafe_allow_html=True)

    for v in result.verdicts:
        badge_class = {
            "entailment": "badge-entailment",
            "neutral": "badge-neutral",
            "contradiction": "badge-contradiction",
        }.get(v.verdict, "badge-neutral")

        verdict_display = f"{v.emoji()} {v.verdict.upper()}"
        nli_text = (
            f"E:{v.nli.entailment:.2f} N:{v.nli.neutral:.2f} C:{v.nli.contradiction:.2f}"
        )

        st.markdown(
            f"""<div class="claim-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                    <span class="claim-text">"{v.claim}"</span>
                    <span class="verdict-badge {badge_class}" style="white-space:nowrap;margin-left:1rem">
                        {verdict_display}
                    </span>
                </div>
                <div style="font-size:0.78rem;color:#64748b;margin-top:0.3rem">{nli_text}</div>
                {"" if not v.best_chunk else f'<div class="excerpt-text">{v.excerpt()}</div>'}
                <div class="citation-text" style="margin-top:0.5rem">📖 {v.citation()}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Missing concepts ──────────────────────────────────────────────────────
    if result.scoring.missing_concepts:
        st.markdown("---")
        st.markdown(
            '<div class="section-header">💡 Concepts Not Found in Your Explanation</div>',
            unsafe_allow_html=True,
        )
        chips = "".join(
            f'<span class="concept-chip">{c}</span>'
            for c in result.scoring.missing_concepts
        )
        st.markdown(f'<div style="margin-top:0.5rem">{chips}</div>', unsafe_allow_html=True)

    # ── Linguistic analysis detail ────────────────────────────────────────────
    with st.expander("🧠 Linguistic Analysis Detail"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Extracted Concepts**")
            if result.linguistic.concepts:
                for c in result.linguistic.concepts[:20]:
                    st.markdown(f"- {c}")
            else:
                st.markdown("_None found_")
        with col_b:
            st.markdown("**Named Entities**")
            for e in result.linguistic.entities:
                st.markdown(f"- **{e.text}** (`{e.label}`)")

    # ── Download report ───────────────────────────────────────────────────────
    st.markdown("---")
    report_json = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
    st.download_button(
        label="📥 Download Full Report (JSON)",
        data=report_json,
        file_name=f"factlens_report_{int(time.time())}.json",
        mime="application/json",
    )

    st.markdown(
        f"<p style='color:#475569;font-size:0.8rem;text-align:right'>"
        f"Analysis completed in {result.elapsed_seconds:.1f}s</p>",
        unsafe_allow_html=True,
    )

elif analyze_clicked:
    st.warning("Please enter some text to analyze.")
