"""Index construction: BM25 (lexical) and dense embeddings (vector store).

BM25 is built per collection (IDF depends on the collection contents).
Dense embeddings are computed per document and per embedding model and
cached on disk, so a collection's vector store is just the concatenation of
its documents' matrices. The dense part needs the optional `local` extra
(sentence-transformers, faiss) and is meant for a GPU machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

from .config import INDEX, collection_docs, model_path
from .ingest import load_chunks

# Keep 1-character tokens: "cause #9", "N2", "Rel 17" depend on them.
TOKEN_PATTERN = r"(?u)\b\w+\b"
_stemmer = Stemmer.Stemmer("english")


def tokenize(texts: list[str], return_ids: bool = True):
    return bm25s.tokenize(
        texts,
        stopwords="en",
        stemmer=_stemmer,
        token_pattern=TOKEN_PATTERN,
        show_progress=False,
        return_ids=return_ids,
    )


# --------------------------------------------------------------------------- embedders


@dataclass(frozen=True)
class Embedder:
    key: str
    hf_name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_seq_length: int = 512


EMBEDDERS = {
    e.key: e
    for e in [
        Embedder(
            "bge-base",
            "BAAI/bge-base-en-v1.5",
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
        Embedder("e5-base", "intfloat/e5-base-v2", query_prefix="query: ", passage_prefix="passage: "),
        Embedder("bge-m3", "BAAI/bge-m3"),  # multilingual (FR questions bonus)
        Embedder("minilm", "sentence-transformers/all-MiniLM-L6-v2", max_seq_length=256),
    ]
}


def _load_st(embedder: Embedder):
    from sentence_transformers import SentenceTransformer  # optional dependency

    model = SentenceTransformer(model_path(embedder.hf_name))
    if os.environ.get("RAG5G_DTYPE") == "float16" and model.device.type == "cuda":
        model.half()
    model.max_seq_length = embedder.max_seq_length
    return model


def restore_offloaded_model(model):
    if getattr(model, "_rag5g_offloaded", False):
        model.to("cuda")
        model._rag5g_offloaded = False


def emb_dir(embedder_key: str) -> Path:
    return INDEX / "emb" / re.sub(r"[^A-Za-z0-9_.-]", "_", embedder_key)

def fingerprint(chunks: list[dict]) -> str:
    """Content hash of a chunk list: caches are rebuilt whenever ingestion output changes."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c["id"].encode())
        h.update(c["text"].encode())
    return h.hexdigest()



def embed_document(doc_id: str, embedder_key: str, batch_size: int = 32) -> Path:
    """Embed every chunk of a document; cached as <doc_id>.npy (float16, L2-normalised)."""
    embedder = EMBEDDERS[embedder_key]
    out = emb_dir(embedder_key) / f"{doc_id}.npy"
    chunks = load_chunks(doc_id)
    fp_path = out.with_suffix(".fingerprint")
    if out.exists() and fp_path.exists() and fp_path.read_text() == fingerprint(chunks):
        return out
    model = _load_st(embedder)
    vecs = model.encode(
        [embedder.passage_prefix + c["text"] for c in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, vecs.astype(np.float16))
    fp_path.write_text(fingerprint(chunks))
    return out


# --------------------------------------------------------------------------- collection


class Collection:
    """Chunks of a set of documents + their BM25 index (+ optional dense matrix)."""

    def __init__(self, name: str):
        self.name = name
        self.docs = collection_docs(name)
        self.chunks: list[dict] = [c for d in self.docs for c in load_chunks(d.doc_id)]
        self.doc_ids = np.array([c["doc_id"] for c in self.chunks])
        self.bm25 = self._load_bm25()
        self._dense: dict[str, np.ndarray] = {}
        self._query_models: dict[str, object] = {}

    # -- BM25
    def _bm25_path(self) -> Path:
        return INDEX / "bm25" / self.name

    def _load_bm25(self) -> bm25s.BM25:
        path = self._bm25_path()
        meta = path / "fingerprint"
        fp = fingerprint(self.chunks)
        if meta.exists() and meta.read_text() == fp:
            return bm25s.BM25.load(str(path))
        retriever = bm25s.BM25(k1=1.2, b=0.75)
        retriever.index(tokenize([c["text"] for c in self.chunks]), show_progress=False)
        path.mkdir(parents=True, exist_ok=True)
        retriever.save(str(path))
        meta.write_text(fp)
        return retriever

    def bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize([query], return_ids=False)[0])

    # -- dense
    def dense_matrix(self, embedder_key: str) -> np.ndarray:
        if embedder_key not in self._dense:
            mats = []
            for doc in self.docs:
                path = emb_dir(embedder_key) / f"{doc.doc_id}.npy"
                fp = path.with_suffix(".fingerprint")
                if not path.exists() or not fp.exists() or fp.read_text() != fingerprint(load_chunks(doc.doc_id)):
                    raise FileNotFoundError(
                        f"missing or stale {embedder_key} embeddings for {doc.doc_id}; "
                        f"run `rag5g index {self.name} --embedder {embedder_key}`"
                    )
                mats.append(np.load(path).astype(np.float32))
            self._dense[embedder_key] = np.vstack(mats)
        return self._dense[embedder_key]

    def dense_scores(self, query: str, embedder_key: str) -> np.ndarray:
        if embedder_key not in self._query_models:
            self._query_models[embedder_key] = _load_st(EMBEDDERS[embedder_key])
        model = self._query_models[embedder_key]
        restore_offloaded_model(model)
        q = model.encode(
            [EMBEDDERS[embedder_key].query_prefix + query], normalize_embeddings=True, convert_to_numpy=True
        )[0].astype(np.float32)
        return self.dense_matrix(embedder_key) @ q
