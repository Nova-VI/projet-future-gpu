"""Evidence from the completed local GPU experiments."""
import json

import pandas as pd
import streamlit as st

from rag5g.config import RESULTS

st.set_page_config(page_title="GPU experiments", page_icon="📊", layout="wide")
st.title("GPU experiments")
st.caption("3GPP 5G RAG benchmark. Retrieval scores cover the same 30 in-corpus questions and unchanged gold sections.")
path = RESULTS / "gpu/metadata.json"
if not path.exists():
    st.info("No GPU evaluation metadata found. Run `python scripts/run_gpu_evaluations.py` to create it.")
    st.stop()
meta = json.loads(path.read_text(encoding="utf-8"))
st.subheader(meta["gpu"])
a, b, c = st.columns(3)
a.metric("Dedicated VRAM", f"{meta['vram_bytes'] / 1024**3:.1f} GB")
b.metric("PyTorch / CUDA", f"{meta['torch']} / {meta['cuda']}")
c.metric("Completed evaluation grids", len(meta["completed"]))
st.caption(f"Inference: {meta['inference_dtype']}. Candidate pool: {meta['pool']}. Cross-encoder batch: {meta['rerank_batch_size']}.")
df = pd.read_csv(RESULTS / "retrieval/summary.csv")
left, right = st.columns(2)
collection = left.selectbox("Corpus", df.collection.unique())
lang = right.selectbox("Question language", ["en", "fr"], format_func=lambda x: {"en": "English", "fr": "French"}[x])
rows = df[(df.collection == collection) & (df.lang == lang)].copy()
rows["Pipeline"] = rows["mode"] + " / " + rows["embedder"] + " / " + rows["reranker"] + rows["routing"].map({True: " / routed", False: " / all specs"})
st.subheader("Recall@5 and MRR@10")
st.dataframe(rows[["Pipeline", "all_recall@5", "all_recall@10", "all_mrr", "latency_s"]]
             .sort_values(["all_recall@5", "all_mrr"], ascending=False).reset_index(drop=True),
             hide_index=True, width="stretch", height=420)
st.caption("Latency includes the first query's model-loading time. Historical Claude latency comes from another machine and is not a GPU speedup baseline.")
st.download_button("Download all retrieval results", df.to_csv(index=False), "retrieval-results.csv", "text/csv")
