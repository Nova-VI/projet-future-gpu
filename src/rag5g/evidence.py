"""Citation checks for interactive answers. Raw evaluation runs stay reproducible."""
import re
from dataclasses import replace

from .generate import Answer, REFUSAL
from .retrieval import Hit


def _source(answer: Answer, hit: Hit, passage: str) -> Answer:
    chunk = hit.chunk
    ref = chunk["spec"], chunk["section"]
    return replace(answer, text=f"Source excerpt [{ref[0]} §{ref[1]}]\n{passage}",
                   refused=False, citations=[ref], invalid_citations=[],
                   extra={**answer.extra, "excerpt_rank": hit.rank})


def _terms(text: str) -> list[str]:
    return re.findall(r"[\w-]+", text.casefold())


def _windows(tokens: list[str]) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + 8]) for i in range(len(tokens) - 7)}


def checked_answer(answer: Answer) -> Answer:
    """Prefer a matching numbered definition for cause lookups.

    For an uncited answer, show a short verbatim passage only if it also
    contains a query term and an eight-word span from the generated text.
    This checks evidence availability, not entailment of every claim.
    """
    refusal = replace(answer, text=REFUSAL, refused=True, citations=[], invalid_citations=[])
    if answer.refused:
        return refusal
    question = answer.question
    causes = re.findall(r"\bcause\s*#?\s*(\d+)\b", question, re.I)
    protocols = set(re.findall(r"\b5G(?:MM|SM)\b", question.upper()))
    hits = [(h, h.chunk["text"].partition("\n\n")[2]) for h in answer.retrieval.hits]
    if len(causes) == 1 and len(protocols) == 1 and re.search(
            r"\b(mean|meaning|definition|describe|explain|what is)\b", question, re.I):
        protocol = next(iter(protocols))
        for hit, body in hits:
            for block in re.split(r"(?im)(?=^cause\s*#\s*\d+\b)", body):
                if (re.match(rf"(?i)^cause\s*#\s*{causes[0]}\b", block)
                        and protocol in block.upper() and 2 <= len(block.splitlines()) <= 6
                        and len(block) <= 750):
                    return _source(answer, hit, block.strip())
    if answer.citations and not answer.invalid_citations:
        return answer
    terms = {t for t in _terms(question) if len(t) >= 3} - {
        "the", "what", "are", "how", "does", "for", "and", "from", "with", "which",
        "describe", "explain", "that", "this", "where", "when", "why", "can", "into",
    }
    spans = _windows(_terms(answer.text))
    if not terms or not spans:
        return refusal
    for hit, body in hits:
        lines = body.splitlines()
        for i in range(len(lines)):
            passage = "\n".join(lines[i:i + 5]).strip()
            tokens = _terms(passage)
            if len(passage) <= 680 and terms.intersection(tokens) and spans & _windows(tokens):
                return _source(answer, hit, passage)
    return refusal
