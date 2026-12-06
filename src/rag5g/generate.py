"""Grounded answer generation with spec+section citations and explicit refusal."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import Completion, get_llm, TransformersLocal
from .retrieval import Hit, RetrievalConfig, RetrievalResult, Retriever, get_reranker

REFUSAL = "I could not find this information in the documents."

SYSTEM_PROMPT = f"""You are an assistant for the 3GPP 5G specifications. You answer questions using ONLY the numbered context excerpts supplied with each question.

Rules:
1. Always answer in English, whatever the language of the question.
2. Use only facts stated in the context excerpts. Do not use prior knowledge, even if you are confident it is correct.
3. Support every factual sentence or bullet with a citation in the exact form [TS 24.501 §5.5.1.2.4] (specification number and section number, as shown in the excerpt header). Several citations may follow each other: [TS 23.501 §5.15.2] [TS 24.501 §4.6.1]. Cite only sections that appear in the excerpt headers.
4. If the excerpts do not contain the information needed to answer, reply with exactly this sentence and nothing else: {REFUSAL}
5. If the excerpts answer only part of the question, answer that part and then state which part is not covered by the documents.
6. Keep 3GPP terminology exactly as written (message names, information element names, cause values, timer names, states).
7. Start with a direct answer, then give the supporting details. Use bullet points for steps or lists. Be concise."""

CITATION = re.compile(
    r"TS\s*(\d{2}\.\d{3})(?:\s*\(?\s*Rel(?:ease)?[- ]?(\d+)\s*\)?)?\s*(?:,\s*)?(?:§|[Ss]ection|clause)\s*"
    r"([0-9]+[0-9A-Za-z]*(?:\.[0-9A-Za-z]+)*|[A-Z](?:\.[0-9A-Za-z]+)+|[A-Z])"
)


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    citations: list[tuple[str, str]]  # (spec, section)
    invalid_citations: list[tuple[str, str]]  # cited but absent from the context
    retrieval: RetrievalResult
    completion: Completion
    extra: dict = field(default_factory=dict)


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for h in hits:
        c = h.chunk
        body = c["text"].partition("\n\n")[2]
        blocks.append(
            f"[Excerpt {h.rank}] {c['spec']} V{c['version']} (Release {c['release']}) §{c['section']} {c['title']}\n{body}"
        )
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    return (
        f"Context excerpts:\n\n{format_context(hits)}\n\n=====\n\nQuestion: {question}\n\n"
        "Answer in English following the rules (citations [TS xx.xxx §section], or the exact refusal sentence)."
    )


def parse_citations(text: str) -> list[tuple[str, str]]:
    seen, out = set(), []
    for m in CITATION.finditer(text):
        key = (f"TS {m.group(1)}", m.group(3).rstrip("."))
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def is_refusal(text: str) -> bool:
    norm = " ".join(text.lower().split())
    return "could not find this information in the documents" in norm


class RAG:
    def __init__(self, retrieval: RetrievalConfig, llm_spec: str):
        self.retriever = Retriever(retrieval)
        self.llm = get_llm(llm_spec)

    def answer(self, question: str) -> Answer:
        # On an 8 GB card, retrieval and the unquantized local generator take turns.
        cfg = self.retriever.cfg
        local_retrieval = cfg.mode != "bm25" or (cfg.reranker and not cfg.reranker.startswith("llm:"))
        serial_gpu = isinstance(self.llm, TransformersLocal) and local_retrieval
        if serial_gpu:
            self.llm.offload()
        res = self.retriever.search(question)
        if serial_gpu:
            import torch
            models = list(self.retriever.col._query_models.values())
            if cfg.reranker and not cfg.reranker.startswith("llm:"):
                models.append(get_reranker(cfg.reranker).model)
            for model in models:
                if model.device.type == "cuda":
                    model.to("cpu")
                    model._rag5g_offloaded = True
            torch.cuda.empty_cache()
        comp = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(question, res.hits))
        cites = parse_citations(comp.text)
        in_context = {(h.chunk["spec"], h.chunk["section"]) for h in res.hits}
        invalid = [c for c in cites if c not in in_context]
        return Answer(question, comp.text, is_refusal(comp.text), cites, invalid, res, comp)
