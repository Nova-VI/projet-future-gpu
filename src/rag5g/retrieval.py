"""Retrieval: BM25 / dense / hybrid (RRF), spec routing, reranking."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from .index import Collection, restore_offloaded_model
from .config import model_path
from .llm import get_llm
from .router import Route, route

CROSS_ENCODERS = {
    "bge-reranker": "BAAI/bge-reranker-v2-m3",  # multilingual, 568M
    "bge-reranker-base": "BAAI/bge-reranker-base",  # English/Chinese, 278M (CPU-friendly)
}


@dataclass
class RetrievalConfig:
    collection: str = "core"
    mode: str = "bm25"  # bm25 | dense | hybrid
    embedder: str = "bge-base"
    reranker: str | None = None  # None | bge-reranker | bge-reranker-base | llm:<llm spec>
    routing: bool = True
    k: int = 8  # passages handed to the generator
    pool: int = 20  # candidates handed to the reranker
    release: int | None = None  # restrict to one release (multi-release collection)
    rrf_k: int = 60

    @property
    def name(self) -> str:
        parts = [self.collection, self.mode if self.mode == "bm25" else f"{self.mode}-{self.embedder}"]
        parts.append(f"rr-{self.reranker.replace(':', '-')}" if self.reranker else "norr")
        parts.append("route" if self.routing else "noroute")
        if self.release:
            parts.append(f"rel{self.release}")
        return "_".join(parts)


@dataclass
class Hit:
    chunk: dict
    rank: int
    score: float
    signals: dict = field(default_factory=dict)  # per-component ranks/scores

    @property
    def label(self) -> str:
        c = self.chunk
        return f"{c['spec']} V{c['version']} (Rel-{c['release']}) §{c['section']} {c['title']}"


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]
    route: Route | None
    timings: dict

    def to_json(self) -> dict:
        return {
            "query": self.query,
            "route": asdict(self.route) if self.route else None,
            "timings": self.timings,
            "hits": [
                {"id": h.chunk["id"], "spec": h.chunk["spec"], "section": h.chunk["section"],
                 "release": h.chunk["release"], "rank": h.rank, "score": h.score, "signals": h.signals}
                for h in self.hits
            ],
        }  # fmt: skip


@lru_cache(maxsize=8)
def get_collection(name: str) -> Collection:
    return Collection(name)


# --------------------------------------------------------------------------- rerankers


class CrossEncoderReranker:
    def __init__(self, key: str):
        from sentence_transformers import CrossEncoder  # optional dependency

        self.model = CrossEncoder(model_path(CROSS_ENCODERS[key]), max_length=512)
        if os.environ.get("RAG5G_DTYPE") == "float16" and self.model.device.type == "cuda":
            self.model.half()

    def scores(self, query: str, chunks: list[dict]) -> list[float]:
        if not chunks:
            return []
        restore_offloaded_model(self.model)
        return [float(s) for s in self.model.predict(
            [(query, c["text"]) for c in chunks],
            batch_size=int(os.environ.get("RAG5G_RERANK_BATCH_SIZE", "8")),
        )]


class LLMReranker:
    """Listwise reranking by an LLM (no local model needed)."""

    SYSTEM = (
        "You rank passages from 3GPP specifications by how useful they are for answering a question. "
        "Judge only topical relevance to the question. Reply with a JSON array of passage numbers, "
        "most useful first, listing every passage exactly once. Output the array only."
    )

    def __init__(self, llm_spec: str, passage_words: int = 160):
        self.llm = get_llm(llm_spec)
        self.passage_words = passage_words

    def scores(self, query: str, chunks: list[dict]) -> list[float]:
        blocks = []
        for i, c in enumerate(chunks, 1):
            header, _, body = c["text"].partition("\n\n")
            words = body.split()
            body = " ".join(words[: self.passage_words]) + (" ..." if len(words) > self.passage_words else "")
            blocks.append(f"[{i}] {header.splitlines()[0]}\n{body}")
        user = f"Question: {query}\n\nPassages:\n\n" + "\n\n".join(blocks)
        text = self.llm.complete(self.SYSTEM, user).text
        m = re.search(r"\[[\d,\s]*\]", text)
        order = [int(x) - 1 for x in json.loads(m.group(0))] if m else []
        seen, ranked = set(), []
        for i in order + list(range(len(chunks))):
            if 0 <= i < len(chunks) and i not in seen:
                seen.add(i)
                ranked.append(i)
        scores = [0.0] * len(chunks)
        for pos, i in enumerate(ranked):
            scores[i] = float(len(chunks) - pos)
        return scores


@lru_cache(maxsize=4)
def get_reranker(key: str):
    if key.startswith("llm:"):
        return LLMReranker(key[4:])
    return CrossEncoderReranker(key)


# --------------------------------------------------------------------------- retriever


def _top(scores: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
    s = np.where(mask, scores, -np.inf)
    idx = np.argpartition(-s, min(n, len(s) - 1))[:n]
    idx = idx[np.argsort(-s[idx])]
    return [int(i) for i in idx if np.isfinite(s[i])]


def _interleave(order: list[int], spec_of, specs: list[str]) -> list[int]:
    """Round-robin across specs, preserving each spec's internal order."""
    queues = {s: [i for i in order if spec_of(i) == s] for s in specs}
    out = []
    while any(queues.values()):
        for s in specs:
            if queues[s]:
                out.append(queues[s].pop(0))
    return out


class Retriever:
    def __init__(self, cfg: RetrievalConfig):
        self.cfg = cfg
        self.col = get_collection(cfg.collection)
        self.specs = sorted({d.spec for d in self.col.docs})
        self.spec_arr = np.array([c["spec"] for c in self.col.chunks])
        self.base_mask = np.ones(len(self.col.chunks), dtype=bool)
        if cfg.release:
            self.base_mask &= np.array([c["release"] == cfg.release for c in self.col.chunks])

    def search(self, query: str) -> RetrievalResult:
        cfg, t = self.cfg, {}
        t0 = time.time()
        r = route(query, self.specs) if cfg.routing else None
        mask = self.base_mask.copy()
        if r and r.specs:
            mask &= np.isin(self.spec_arr, r.specs)
        depth = max(cfg.pool, cfg.k) * 5
        signals: dict[int, dict] = {}
        lists = []
        if cfg.mode in ("bm25", "hybrid"):
            ts = time.time()
            lex = _top(self.col.bm25_scores(query), mask, depth)
            t["bm25"] = round(time.time() - ts, 3)
            lists.append(("bm25", lex))
        if cfg.mode in ("dense", "hybrid"):
            ts = time.time()
            den = _top(self.col.dense_scores(query, cfg.embedder), mask, depth)
            t["dense"] = round(time.time() - ts, 3)
            lists.append(("dense", den))
        if not lists:
            raise ValueError(f"unknown mode {cfg.mode!r}")
        fused: dict[int, float] = {}
        for name, lst in lists:
            for rank, i in enumerate(lst, 1):
                signals.setdefault(i, {})[name] = rank
                fused[i] = fused.get(i, 0.0) + 1.0 / (cfg.rrf_k + rank)
        order = sorted(fused, key=fused.get, reverse=True)
        balanced = bool(r and r.balanced)
        spec_of = lambda i: self.col.chunks[i]["spec"]  # noqa: E731
        if balanced:
            order = _interleave(order, spec_of, r.specs)
        score = dict(fused)
        if cfg.reranker:
            ts = time.time()
            pool = order[: cfg.pool]
            rs = get_reranker(cfg.reranker).scores(query, [self.col.chunks[i] for i in pool])
            for i, s in zip(pool, rs):
                signals[i]["rerank"] = round(s, 4)
                score[i] = s
            order = sorted(pool, key=lambda i: score[i], reverse=True)
            if balanced:
                order = _interleave(order, spec_of, r.specs)
            t["rerank"] = round(time.time() - ts, 3)
        hits = [
            Hit(self.col.chunks[i], rank, round(float(score[i]), 5), signals.get(i, {}))
            for rank, i in enumerate(order[: cfg.k], 1)
        ]
        t["total"] = round(time.time() - t0, 3)
        return RetrievalResult(query, hits, r, t)
