"""Web interface: `uv run rag5g app` (or `uv run streamlit run app/app.py`)."""

from __future__ import annotations

import html
import os
import re

import streamlit as st

from rag5g.config import collection_docs, registry, reference_retrieval, model_path
from rag5g.generate import RAG
from rag5g.evidence import checked_answer
from rag5g.index import EMBEDDERS, emb_dir
from rag5g.llm import LLMError, QuotaExhausted
from rag5g.retrieval import CROSS_ENCODERS, RetrievalConfig, get_collection

st.set_page_config(page_title="5G Spec Assistant", page_icon="📡", layout="wide")

CSS = """
<style>
.block-container {max-width: 1100px; padding-top: 2rem;}
.hero h1 {font-size: 1.9rem; margin-bottom: 0.1rem;}
.hero p {color: #5b6472; margin-top: 0;}
.pill {display:inline-block; padding:2px 10px; margin:2px 4px 2px 0; border-radius:999px;
       background:#eef2f8; color:#1F3A68; font-size:0.78rem; border:1px solid #d6deeb;}
a.cite, span.cite {display:inline-block; padding:0 7px; margin:0 1px; border-radius:6px; font-size:0.8rem;
       background:#e6eefb; color:#1F3A68 !important; text-decoration:none !important; border:1px solid #c7d6f2;
       font-weight:600; white-space:nowrap;}
a.cite:hover {background:#1F3A68; color:#fff !important;}
span.cite.bad {background:#fdecea; color:#a12a1f !important; border-color:#f3c3bd;}
.meta {color:#6b7280; font-size:0.8rem; margin-top:0.4rem;}
.refusal {border-left:4px solid #d97706; background:#fff8eb; padding:0.7rem 1rem; border-radius:6px;}
.src-head {font-weight:600; margin:0.6rem 0 0.4rem;}
details.src {border:1px solid #e3e7ee; border-radius:8px; padding:0.45rem 0.8rem; margin:0 0 0.4rem;
             scroll-margin-top:80px; background:#fff;}
details.src.cited {border-left:4px solid #1F3A68;}
details.src:target {box-shadow:0 0 0 3px #c7d6f2;}
details.src summary {cursor:pointer; font-size:0.9rem;}
details.src[open] summary {margin-bottom:0.4rem;}
.badge {margin-left:8px; font-size:0.7rem; padding:1px 7px; border-radius:999px; background:#1F3A68; color:#fff;}
.pills {margin-bottom:0.3rem;}
.src-text {white-space:pre-wrap; font-size:0.86rem; line-height:1.45; background:#fafbfc;
           border:1px solid #eceff3; border-radius:6px; padding:0.6rem 0.8rem; max-height:260px; overflow:auto;}
.crumb {color:#6b7280; font-size:0.78rem; margin-bottom:0.3rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

COLLECTION_LABELS = {
    "core": "TS 23.501 + TS 24.501 (Rel-18)",
    "core+23502": "+ TS 23.502 procedures (Rel-18)",
    "multirel": "Rel-17 and Rel-18 side by side",
}
RERANKER_LABELS = {
    "none": "None (retrieval order)",
    "llm:claude:sonnet": "Claude Sonnet (listwise)",
    "bge-reranker": "bge-reranker-v2-m3 (local)",
    "bge-reranker-base": "bge-reranker-base (local)",
}
LLM_CHOICES = {
    "transformers:Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5 1.5B (local CUDA)",
    "claude:sonnet": "Claude Sonnet", "claude:opus": "Claude Opus", "custom": "Other…",
}
EXAMPLES = {  # button label -> question sent
    "Cause #9 in 5GMM": "What does cause #9 mean in 5GMM?",
    "Timer T3510": "What is the default value of timer T3510, and when is it started and stopped?",
    "N4 and N11 reference points": "Which network functions are connected by the N4 and N11 reference points?",
    "Registration procedure + NAS messages": (
        "Describe the registration procedure and the NAS messages exchanged between the UE and the AMF."
    ),
    "🇫🇷 Rôle du NRF": "Quel est le rôle du NRF ?",
    "Out of corpus: UE power class 3": "What is the maximum output power of a power class 3 NR UE?",
}
CITE = re.compile(r"\[(TS\s*\d{2}\.\d{3}[^\]]*?)\]")


def local_extra_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    pref = reference_retrieval()
    st.subheader("Settings")
    collection = st.selectbox("Corpus", list(registry()["collections"]), format_func=COLLECTION_LABELS.get)
    release = None
    if collection == "multirel":
        release = int(st.radio("Release", ["18", "17"], horizontal=True, format_func=lambda r: f"Rel-{r}"))
    docs = registry()["collections"][collection]
    local = local_extra_available()
    cuda_available = False
    if local:
        import torch
        cuda_available = torch.cuda.is_available()
    embedded = [k for k in EMBEDDERS if all((emb_dir(k) / f"{d}.npy").exists() for d in docs)]
    modes = ["bm25"] + (["hybrid", "dense"] if embedded and local else [])
    mode = st.selectbox(
        "Retrieval", modes, format_func=lambda m: {"bm25": "BM25", "hybrid": "Hybrid (BM25 + dense)", "dense": "Dense"}[m],
        index=modes.index(os.environ.get("RAG5G_DEFAULT_MODE", pref.get("mode", "hybrid"))) if os.environ.get("RAG5G_DEFAULT_MODE", pref.get("mode", "hybrid")) in modes else 0,
        help="Hybrid and dense appear once embeddings have been built (`rag5g index --embedder …`).",
    )
    preferred_emb = os.environ.get("RAG5G_DEFAULT_EMBEDDER", pref.get("embedder", "bge-base"))
    embedder = st.selectbox("Embedding model", embedded,
                            index=embedded.index(preferred_emb) if preferred_emb in embedded else 0) if mode != "bm25" else "bge-base"
    rerankers = ["llm:claude:sonnet", "none"] + (list(CROSS_ENCODERS) if local else [])
    preferred_rr = (pref.get("reranker") or "none") if pref else ("bge-reranker" if local else "none")
    reranker = st.selectbox("Reranker", rerankers, format_func=RERANKER_LABELS.get,
                            index=rerankers.index(preferred_rr) if preferred_rr in rerankers else rerankers.index("none"),
                            help="Reorder the candidate passages before selecting the context.")  # fmt: skip
    routing = st.toggle("Route by specification", value=pref.get("routing", True))
    k = st.slider("Passages given to the model", 3, 15, 8)
    local_id = "Qwen/Qwen2.5-1.5B-Instruct"
    preferred_llm = f"transformers:{local_id}" if cuda_available and model_path(local_id) != local_id else "claude:sonnet"
    llm_choice = st.selectbox("Answer model", list(LLM_CHOICES), format_func=LLM_CHOICES.get,
                             index=list(LLM_CHOICES).index(preferred_llm))
    llm = st.text_input("Model spec", "ollama:qwen2.5:7b-instruct") if llm_choice == "custom" else llm_choice
    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption("Expand a source to check the cited specification and section. "
               "Questions may be in English or French; answers are in English.")  # fmt: skip
    if local:
        import torch
        st.caption(f"CUDA: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CUDA unavailable")

cfg = RetrievalConfig(
    collection=collection, mode=mode, embedder=embedder, reranker=None if reranker == "none" else reranker,
    routing=routing, k=k, release=release,
)  # fmt: skip


@st.cache_resource(show_spinner="Loading index…")
def rag_for(cfg: RetrievalConfig, llm: str) -> RAG:
    get_collection(cfg.collection)
    return RAG(cfg, llm)


# ------------------------------------------------------------------ rendering
def answer_html(text: str, sources: list[dict], turn: int) -> str:
    """Escape the model output, then turn each [TS xx.xxx §y] into a chip linking to its source card."""
    rank_of = {}
    for s in sources:
        rank_of.setdefault((s["spec"], s["section"]), s["rank"])

    def chip(m: re.Match) -> str:
        label = m.group(1)
        sm = re.match(r"TS\s*(\d{2}\.\d{3}).*?§\s*(\S+)", label)
        key = (f"TS {sm.group(1)}", sm.group(2).rstrip(".")) if sm else None
        if key in rank_of:
            return f'<a class="cite" href="#src-{turn}-{rank_of[key]}">{label}</a>'
        return f'<span class="cite bad" title="not in the retrieved context">{label}</span>'

    return CITE.sub(chip, html.escape(text, quote=False))


def render_turn(turn: dict, idx: int) -> None:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar="📡"):
        if turn.get("error"):
            st.error(turn["error"])
            return
        body = answer_html(turn["answer"], turn["sources"], idx)
        if turn["refused"]:
            st.markdown(f'<div class="refusal">{body}</div>', unsafe_allow_html=True)
            st.caption("The system could not verify an answer against the retrieved excerpts.")
        else:
            st.markdown(body, unsafe_allow_html=True)
        if turn["invalid"]:
            st.warning("Cited but not in the retrieved context: " + ", ".join(turn["invalid"]))
        if not turn["refused"] and not turn["cited"]:
            st.warning("This answer has no verifiable source citations. Check it against the excerpts below.")
        st.markdown(f'<div class="meta">{html.escape(turn["meta"])}</div>', unsafe_allow_html=True)
        cited = set(turn["cited"])
        n_cited = sum(1 for s in turn["sources"] if (s["spec"], s["section"]) in cited)
        cards = []
        for s in turn["sources"]:
            is_cited = (s["spec"], s["section"]) in cited
            crumb = f'<div class="crumb">{html.escape(" › ".join(s["path"]))}</div>' if s["path"] else ""
            cards.append(
                # Cited sources start open so that a citation click lands on readable text.
                f'<details class="src{" cited" if is_cited else ""}" id="src-{idx}-{s["rank"]}"{" open" if is_cited else ""}>'
                f'<summary><b>[{s["rank"]}] {s["spec"]} §{s["section"]}</b> {html.escape(s["title"])}'
                f'{"<span class=badge>cited</span>" if is_cited else ""}</summary>'
                f"<div class='pills'><span class='pill'>V{s['version']} · Rel-{s['release']}</span>"
                f"<span class='pill'>{html.escape(s['signals'])}</span></div>{crumb}"
                f'<div class="src-text">{html.escape(s["text"])}</div></details>'
            )
        st.markdown(f"<div class='src-head'>Sources · {len(turn['sources'])} excerpts, {n_cited} cited</div>"
                    + "".join(cards), unsafe_allow_html=True)  # fmt: skip


def run_question(question: str) -> dict:
    turn = {"question": question}
    try:
        ans = checked_answer(rag_for(cfg, llm).answer(question))
    except QuotaExhausted as e:
        return {**turn, "error": f"Claude usage limit reached: {e}. Try again after the reset or choose a local model."}
    except LLMError as e:
        return {**turn, "error": str(e)}
    r, c = ans.retrieval, ans.completion
    rerank = r.timings.get("rerank")
    meta = (f"Route: {r.route.label if r.route else 'off'} · retrieval {r.timings['total']:.2f}s"
            + (f" (rerank {rerank:.1f}s)" if rerank is not None else "")
            + f" · {c.model} {c.latency_s:.1f}s · {c.input_tokens:,}→{c.output_tokens:,} tokens"
            + (" · cached" if c.cached else ""))  # fmt: skip
    sources = [
        {
            "rank": h.rank, "spec": h.chunk["spec"], "section": h.chunk["section"], "title": h.chunk["title"],
            "version": h.chunk["version"], "release": h.chunk["release"], "path": h.chunk["path"],
            "text": h.chunk["text"].partition("\n\n")[2],
            "signals": ", ".join(f"{k} {v}" for k, v in h.signals.items()),
        }
        for h in r.hits
    ]  # fmt: skip
    if "excerpt_rank" in ans.extra:
        sources.sort(key=lambda s: s["rank"] != ans.extra["excerpt_rank"])
    return {
        **turn, "answer": ans.text, "refused": ans.refused, "sources": sources, "meta": meta,
        "cited": [tuple(x) for x in ans.citations], "invalid": [f"{s} §{x}" for s, x in ans.invalid_citations],
    }  # fmt: skip


# ------------------------------------------------------------------ page
if "history" not in st.session_state:
    st.session_state.history = []

docs_txt = " ".join(f"<span class='pill'>{d.spec} V{d.version}</span>" for d in collection_docs(collection))
st.markdown(
    f"<div class='hero'><h1>📡 5G Specification Assistant</h1>"
    f"<p>Search the 3GPP specifications and check answers against the retrieved clauses.</p>{docs_txt}</div>",
    unsafe_allow_html=True,
)

for i, turn in enumerate(st.session_state.history):
    render_turn(turn, i)

if not st.session_state.history:
    st.write("")
    st.markdown("**Try a question**")
    cols = st.columns(3)
    for i, (label, q) in enumerate(EXAMPLES.items()):
        if cols[i % 3].button(label, key=f"ex{i}", help=q, use_container_width=True):
            st.session_state.pending = q
            st.rerun()

question = st.chat_input("Ask about 5G architecture, NAS procedures, messages, timers, cause values…")
if not question and st.session_state.get("pending"):
    question = st.session_state.pop("pending")
if question:
    with st.spinner("Retrieving excerpts and writing the answer…"):
        turn = run_question(question)
    st.session_state.history.append(turn)
    st.rerun()
