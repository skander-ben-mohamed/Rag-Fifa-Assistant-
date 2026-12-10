"""Streamlit front end for the football rules RAG assistant."""
import html

import streamlit as st

from src.config import (
    CHROMA_DIR,
    DOCUMENTS,
    EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
    RERANKER_MODEL_NAME,
    TOP_K,
    doc_label,
)
from src.pipeline import ask, get_cache
from src.step5_vector_store import read_manifest
from src.step8_generator import MissingApiKeyError

st.set_page_config(page_title="Laws of the Game assistant", page_icon="⚽", layout="wide")

# One colour per document, used for the citation tabs and chunk cards
DOC_COLOURS = ["#1F7A4D", "#3E66B8", "#B5651D", "#7A3E9D", "#0F7C86"]
STAGES = [
    ("rewrite", "Rewrite", "#8E6CC0"),
    ("dense", "Dense", "#3E66B8"),
    ("bm25", "BM25", "#0F7C86"),
    ("fusion", "RRF", "#6B8F71"),
    ("rerank", "Rerank", "#1F7A4D"),
    ("generation", "LLM", "#C9A227"),
]
EXAMPLES = [
    "How long can a goalkeeper hold the ball before a corner kick is awarded?",
    "What does the referee do when a team delays a throw-in under the 2026/27 Laws?",
    "Which incidents can the VAR now review in 2026/27?",
    "How are points awarded in the 8v8 regional tournament?",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --pitch: #1F7A4D;
  --yellow-card: #F2C230;
  --red-card: #D23B3B;
  --line: rgba(128, 140, 130, 0.28);
  --soft: rgba(128, 140, 130, 0.08);
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea {
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
}
h1, h2, h3, .display { font-family: 'Barlow Semi Condensed', 'IBM Plex Sans', sans-serif !important; letter-spacing: 0.01em; }
.block-container { padding-top: 2.2rem; max-width: 980px; }
#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; }

/* Masthead: mown-grass stripes with the halfway line */
.masthead {
  position: relative; overflow: hidden; border-radius: 14px; padding: 1.6rem 1.8rem 1.4rem;
  color: #F4F7F2;
  background:
    linear-gradient(90deg, transparent calc(78% - 1px), rgba(255,255,255,.55) calc(78% - 1px), rgba(255,255,255,.55) calc(78% + 1px), transparent calc(78% + 1px)),
    repeating-linear-gradient(90deg, #1E6B45 0 56px, #23774D 56px 112px);
  margin-bottom: 1.4rem;
}
.masthead::after {
  content: ""; position: absolute; right: calc(22% - 70px); top: 50%; width: 140px; height: 140px;
  transform: translateY(-50%); border: 2px solid rgba(255,255,255,.55); border-radius: 50%;
}
.masthead h1 { color: #fff; font-size: 2.3rem; font-weight: 700; margin: 0 0 .35rem; line-height: 1.05; padding: 0; }
.masthead p { margin: 0; max-width: 34rem; font-size: .98rem; line-height: 1.5; color: rgba(244,247,242,.9); }

/* Citation tabs: coloured edge identifies the document */
.cites { display: flex; flex-wrap: wrap; gap: .45rem; margin: .7rem 0 .2rem; }
.cite {
  display: inline-flex; align-items: center; gap: .5rem; font-size: .82rem; line-height: 1;
  padding: .42rem .7rem .42rem .55rem; border: 1px solid var(--line); border-left: 4px solid var(--doc);
  border-radius: 6px; background: var(--soft);
}
.cite b { font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 700; font-size: .9rem; color: var(--doc); }
.cite .pg { opacity: .7; font-variant-numeric: tabular-nums; }

.meta { font-size: .78rem; opacity: .65; margin-top: .35rem; }
.meta .cached { color: var(--pitch); font-weight: 600; opacity: 1; }

/* Insufficient information is shown like a yellow card */
.caution {
  display: flex; gap: .9rem; align-items: flex-start; padding: .85rem 1rem; border-radius: 8px;
  border: 1px solid rgba(242,194,48,.55); background: rgba(242,194,48,.10);
}
.caution .card { flex: 0 0 auto; width: 16px; height: 22px; border-radius: 3px; background: var(--yellow-card); transform: rotate(-8deg); margin-top: 2px; }
.caution p { margin: 0; }

/* Sidebar corpus summary */
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: .4rem; margin: .2rem 0 .8rem; }
.stat { border: 1px solid var(--line); border-radius: 8px; padding: .55rem .6rem; }
.stat .n { font-family: 'Barlow Semi Condensed', sans-serif; font-size: 1.6rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }
.stat .l { font-size: .74rem; opacity: .7; }
.doclist { margin: 0 0 .4rem; padding: 0; list-style: none; font-size: .8rem; }
.doclist li { padding: .2rem 0 .2rem .6rem; border-left: 3px solid var(--doc); margin-bottom: .35rem; line-height: 1.35; }
.doclist a { color: inherit; text-decoration: none; }
.doclist a:hover { text-decoration: underline; }
.doclist span { display: block; opacity: .6; font-size: .74rem; font-variant-numeric: tabular-nums; }
.models { font-size: .75rem; opacity: .65; line-height: 1.6; }
.models code { font-size: .72rem; }

/* Diagnostics */
.diag-h { font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 600; font-size: 1.02rem; margin: .4rem 0 .45rem; }
.rewrite { border: 1px dashed var(--line); border-radius: 8px; padding: .6rem .8rem; font-size: .88rem; margin-bottom: .9rem; }
.rewrite .from { opacity: .6; text-decoration: line-through; }
.rewrite .to { font-weight: 600; }
.timeline { display: flex; height: 12px; border-radius: 6px; overflow: hidden; background: var(--soft); }
.timeline div { height: 100%; }
.legend { display: flex; flex-wrap: wrap; gap: .35rem 1rem; margin: .45rem 0 1rem; font-size: .78rem; font-variant-numeric: tabular-nums; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: .3rem; vertical-align: 0; }
.legend .total { margin-left: auto; font-weight: 600; }

.chunk { border: 1px solid var(--line); border-left: 4px solid var(--doc); border-radius: 8px; padding: .75rem .9rem; margin-bottom: .7rem; }
.chunk-head { display: flex; align-items: baseline; gap: .6rem; margin-bottom: .55rem; font-size: .85rem; }
.chunk-head .rank { font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 700; font-size: 1.25rem; color: var(--doc); line-height: 1; }
.chunk-head .src { font-weight: 600; }
.chunk-head .pg { opacity: .65; }
.chunk-head .cited { margin-left: auto; font-size: .74rem; padding: .12rem .45rem; border-radius: 4px; background: rgba(31,122,77,.14); color: var(--pitch); font-weight: 600; }
.scores { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .35rem .9rem; margin-bottom: .6rem; }
.score { font-size: .76rem; }
.score .row { display: flex; justify-content: space-between; margin-bottom: 3px; }
.score .row span:last-child { font-variant-numeric: tabular-nums; font-weight: 600; }
.score .bar { height: 5px; border-radius: 3px; background: var(--soft); overflow: hidden; }
.score .bar div { height: 100%; background: var(--doc); }
.chunk-text { font-size: .84rem; line-height: 1.55; opacity: .9; white-space: pre-wrap; max-height: 11rem; overflow-y: auto; }

@media (max-width: 640px) {
  .masthead { padding: 1.2rem 1.1rem; }
  .masthead::after { display: none; }
  .masthead h1 { font-size: 1.8rem; }
}
</style>
"""


def doc_colour(source: str) -> str:
    names = list(DOCUMENTS) or [source]
    idx = names.index(source) if source in names else hash(source)
    return DOC_COLOURS[idx % len(DOC_COLOURS)]


def esc(text) -> str:
    return html.escape(str(text))


# --- rendering helpers -------------------------------------------------------

def render_citations(citations: list[dict]) -> str:
    if not citations:
        return ""
    tabs = "".join(
        f'<span class="cite" style="--doc:{doc_colour(c["source"])}" title="{esc(c["source"])}">'
        f'<b>{"".join(f"[{n}]" for n in c["refs"])}</b>{esc(c["label"])}<span class="pg">p. {esc(c["page"])}</span></span>'
        for c in citations
    )
    return f'<div class="cites">{tabs}</div>'


def render_meta(resp: dict) -> str:
    mode = "Hybrid search + rerank" if resp.get("mode") == "enhanced" else "Dense search"
    seconds = resp["timings_ms"].get("total", 0) / 1000
    parts = [mode, f'{len(resp.get("chunks", []))} excerpts', f"{seconds:.2f} s"]
    if resp.get("sources_filter"):
        parts.append(f'filtered to {len(resp["sources_filter"])} document(s)')
    text = ", ".join(parts)
    if resp.get("cached"):
        text += ', <span class="cached">answered from cache</span>'
    return f'<div class="meta">{text}</div>'


def render_timeline(timings: dict) -> str:
    stages = [(label, colour, timings[key]) for key, label, colour in STAGES if key in timings]
    total = sum(ms for _, _, ms in stages) or 1
    bars = "".join(
        f'<div style="width:{max(ms / total * 100, 0.8):.2f}%;background:{colour}" title="{label}: {ms:.0f} ms"></div>'
        for label, colour, ms in stages
    )
    legend = "".join(f'<span><i style="background:{c}"></i>{l} {ms:,.0f} ms</span>' for l, c, ms in stages)
    legend += f'<span class="total">Total {timings.get("total", total):,.0f} ms</span>'
    return f'<div class="timeline">{bars}</div><div class="legend">{legend}</div>'


def score_bar(label: str, value, fraction: float | None) -> str:
    shown = "—" if value is None else value
    width = 0 if fraction is None else max(0.0, min(1.0, fraction)) * 100
    return (f'<div class="score"><div class="row"><span>{label}</span><span>{shown}</span></div>'
            f'<div class="bar"><div style="width:{width:.0f}%"></div></div></div>')


def render_chunk(rank: int, chunk: dict, max_bm25: float, cited: set[int]) -> str:
    colour = doc_colour(chunk["source"])
    sim = chunk.get("similarity")
    bm25 = chunk.get("bm25_score")
    scores = [score_bar("Dense cosine", f"{sim:.3f}" if sim is not None else None, sim)]
    if "rrf_score" in chunk:
        scores.append(score_bar(f'BM25 (rank {chunk.get("bm25_rank", "—")})',
                                f"{bm25:.2f}" if bm25 is not None else None,
                                (bm25 / max_bm25) if bm25 and max_bm25 else None))
        scores.append(score_bar("RRF", f'{chunk["rrf_score"]:.4f}', chunk["rrf_score"] * 30))
    if "rerank_score" in chunk:
        scores.append(score_bar("Cross-encoder", f'{chunk["rerank_score"]:+.2f}', chunk["rerank_prob"]))

    cited_tag = '<span class="cited">cited in answer</span>' if rank in cited else ""
    return (
        f'<div class="chunk" style="--doc:{colour}">'
        f'<div class="chunk-head"><span class="rank">{rank}</span>'
        f'<span class="src">{esc(doc_label(chunk["source"]))}</span>'
        f'<span class="pg">page {esc(chunk["page"])}</span>{cited_tag}</div>'
        f'<div class="scores">{"".join(scores)}</div>'
        f'<div class="chunk-text">{esc(chunk["text"])}</div></div>'
    )


def render_diagnostics(resp: dict) -> None:
    chunks = resp.get("chunks", [])
    with st.expander(f"Diagnostics: {len(chunks)} retrieved excerpts", expanded=False):
        if resp.get("rewritten_query") and resp["rewritten_query"] != resp["question"]:
            st.markdown(
                f'<div class="diag-h">Query rewriting</div><div class="rewrite">'
                f'<span class="from">{esc(resp["question"])}</span><br>'
                f'<span class="to">{esc(resp["rewritten_query"])}</span></div>',
                unsafe_allow_html=True,
            )

        timings = resp.get("original_timings_ms") if resp.get("cached") else resp["timings_ms"]
        heading = "Latency by stage (original run, served from cache now)" if resp.get("cached") else "Latency by stage"
        st.markdown(f'<div class="diag-h">{heading}</div>{render_timeline(timings or {})}',
                    unsafe_allow_html=True)

        if not chunks:
            st.caption("No excerpts matched the current document filter.")
            return
        max_bm25 = max((c.get("bm25_score") or 0) for c in chunks)
        cited = {n for c in resp.get("citations", []) for n in c["refs"]}
        cards = "".join(render_chunk(i, c, max_bm25, cited) for i, c in enumerate(chunks, start=1))
        st.markdown(f'<div class="diag-h">Retrieved excerpts</div>{cards}', unsafe_allow_html=True)


def render_assistant(resp: dict, diagnostic: bool) -> None:
    if resp["insufficient_info"]:
        st.markdown(f'<div class="caution"><div class="card"></div><p>{esc(resp["answer"])}</p></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(resp["answer"])
        st.markdown(render_citations(resp.get("citations", [])), unsafe_allow_html=True)
    st.markdown(render_meta(resp), unsafe_allow_html=True)
    if diagnostic:
        render_diagnostics(resp)


# --- page --------------------------------------------------------------------

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="masthead"><h1>Laws of the Game assistant</h1>'
    "<p>Ask about the latest IFAB law changes, FIFA's player-status amendments or the "
    "Region III 8v8 tournament rules. Every answer cites the document and page it comes from.</p></div>",
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner="Building the document index (first start only, about a minute)...")
def ensure_index() -> bool:
    if read_manifest() is None or not CHROMA_DIR.exists():
        import build_index
        build_index.main()
    return True


ensure_index()
manifest = read_manifest()

st.session_state.setdefault("messages", [])
cache = get_cache()

with st.sidebar:
    st.markdown("### Corpus")
    totals = manifest["totals"]
    st.markdown(
        '<div class="stats">'
        f'<div class="stat"><div class="n">{totals["files"]}</div><div class="l">documents</div></div>'
        f'<div class="stat"><div class="n">{totals["pages"]}</div><div class="l">pages</div></div>'
        f'<div class="stat"><div class="n">{totals["chunks"]}</div><div class="l">chunks</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    items = "".join(
        f'<li style="--doc:{doc_colour(f["name"])}">'
        f'<a href="{esc(DOCUMENTS.get(f["name"], {}).get("url", "#"))}" target="_blank">{esc(doc_label(f["name"]))}</a>'
        f'<span>{f["pages"]} pages, {f["chunks"]} chunks</span></li>'
        for f in manifest["files"]
    )
    st.markdown(f'<ul class="doclist">{items}</ul>', unsafe_allow_html=True)

    st.markdown("### Retrieval")
    mode = st.radio(
        "Pipeline",
        options=["enhanced", "baseline"],
        format_func=lambda m: "Hybrid + rerank" if m == "enhanced" else "Dense only (baseline)",
        horizontal=True,
    )
    top_k = st.slider("Excerpts sent to the LLM (Top-k)", min_value=1, max_value=10, value=TOP_K)
    all_sources = [f["name"] for f in manifest["files"]]
    selected = st.multiselect(
        "Search in", options=all_sources, default=[], format_func=doc_label,
        placeholder="All documents",
    )
    use_cache = st.toggle("Reuse cached answers", value=True, disabled=(mode == "baseline"),
                          help=f"Repeated questions with the same settings are answered instantly. "
                               f"{len(cache)} answers saved.")
    diagnostic = st.toggle("Diagnostic mode", value=True,
                           help="Show retrieved excerpts, scores per stage and latency.")

    col1, col2 = st.columns(2)
    if col1.button("New chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    if col2.button("Clear cache", width="stretch", disabled=len(cache) == 0):
        cache.clear()
        st.rerun()

    st.markdown(
        f'<div class="models">Embeddings <code>{EMBEDDING_MODEL_NAME}</code><br>'
        f'Reranker <code>{RERANKER_MODEL_NAME.split("/")[-1]}</code><br>'
        f'LLM <code>{LLM_MODEL_NAME}</code> via Groq<br>'
        f'Index built {manifest["built_at"][:16].replace("T", " ")} UTC</div>',
        unsafe_allow_html=True,
    )

AVATARS = {"user": ":material/person:", "assistant": ":material/sports_soccer:"}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant(msg["response"], diagnostic)

pending = st.session_state.pop("pending_question", None)
if not st.session_state.messages and not pending:
    st.markdown("##### Try one of these")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"ex{i}", width="stretch"):
            st.session_state.pending_question = example
            st.rerun()

question = st.chat_input("Ask about a law, a regulation or a tournament rule") or pending
if question:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Searching the documents..."):
                response = ask(question, history, top_k=top_k, mode=mode,
                               sources=selected or None, use_cache=use_cache)
        except MissingApiKeyError as exc:
            st.error(f"{exc} Then restart the app.")
            st.stop()
        except Exception as exc:  # network errors, rate limits, model download issues
            st.error(f"The request failed: {exc}")
            st.stop()
        render_assistant(response, diagnostic)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": response["answer"], "response": response})
