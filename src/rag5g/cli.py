"""Command-line entry point: `rag5g <command>`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from .config import ROOT, collection_docs, documents, registry, reference_retrieval, model_path


def _retrieval_args(p: argparse.ArgumentParser) -> None:
    pref = reference_retrieval()
    p.add_argument("--collection", default="core", choices=sorted(registry()["collections"]))
    p.add_argument("--mode", default=pref.get("mode", "bm25"), choices=["bm25", "dense", "hybrid"])
    p.add_argument("--embedder", default=pref.get("embedder", "bge-base"))
    p.add_argument("--reranker", default=pref.get("reranker"), help="bge-reranker | bge-reranker-base | llm:claude:sonnet")
    p.add_argument("--no-routing", action="store_true", default=not pref.get("routing", True))
    p.add_argument("--routing", dest="no_routing", action="store_false")
    p.add_argument("--release", type=int, default=None)
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--pool", type=int, default=20)


def _cfg(a):
    from .retrieval import RetrievalConfig

    return RetrievalConfig(
        collection=a.collection, mode=a.mode, embedder=a.embedder, reranker=None if a.reranker in (None, "none") else a.reranker,
        routing=not a.no_routing, k=a.k, pool=a.pool, release=a.release,
    )  # fmt: skip


def cmd_ingest(a) -> None:
    from .ingest import ingest, load_chunks, stats

    docs = documents()
    for doc_id in a.docs or list(docs):
        ingest(docs[doc_id])
        print(doc_id, stats(load_chunks(doc_id)))


def cmd_index(a) -> None:
    from .index import embed_document
    from .retrieval import get_collection

    for name in a.collections:
        col = get_collection(name)
        print(f"BM25 {name}: {len(col.chunks)} chunks")
        for emb in a.embedder or []:
            for doc in collection_docs(name):
                print(f"  {emb} <- {doc.doc_id}: {embed_document(doc.doc_id, emb, a.batch_size)}")


def cmd_search(a) -> None:
    from .retrieval import Retriever

    res = Retriever(_cfg(a)).search(a.query)
    if res.route:
        print(f"route: {res.route.label} {res.route.scores}")
    for h in res.hits:
        print(f"\n#{h.rank} {h.chunk['id']}  score={h.score} {h.signals}\n   {h.label}")
        if a.show:
            print("   " + h.chunk["text"].partition("\n\n")[2][: a.show].replace("\n", "\n   "))


def cmd_ask(a) -> None:
    from .evidence import checked_answer
    from .generate import RAG

    ans = checked_answer(RAG(_cfg(a), a.llm).answer(a.question))
    print(ans.text)
    print("\nRoute:", ans.retrieval.route.label if ans.retrieval.route else "off")
    print("Sources:")
    for h in ans.retrieval.hits:
        print(f"  [{h.rank}] {h.label}")
    if ans.invalid_citations:
        print("Citations not in context:", ans.invalid_citations)
    c = ans.completion
    print(f"\n{c.model} in={c.input_tokens} out={c.output_tokens} {c.latency_s}s cached={c.cached}")


def cmd_app(a) -> None:
    app = str(ROOT / "app" / "app.py")
    # cwd=ROOT so that .streamlit/config.toml (theme) is picked up
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", app, *a.rest], cwd=ROOT))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rag5g", description="RAG chatbot over 3GPP 5G specifications")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="download + parse + chunk documents")
    p.add_argument("docs", nargs="*", help="document ids from corpus.yaml (default: all)")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("index", help="build BM25 (+ optional dense embeddings)")
    p.add_argument("collections", nargs="+")
    p.add_argument("--embedder", action="append", help="bge-base | e5-base | bge-m3 | minilm (repeatable)")
    p.add_argument("--batch-size", type=int, default=32)
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("search", help="retrieval only")
    p.add_argument("query")
    p.add_argument("--show", type=int, default=0, help="print N characters of each chunk")
    _retrieval_args(p)
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("ask", help="retrieve + generate")
    p.add_argument("question")
    local_model = "Qwen/Qwen2.5-1.5B-Instruct"
    local_cuda = False
    if model_path(local_model) != local_model:
        try:
            import torch
            local_cuda = torch.cuda.is_available()
        except ImportError:
            pass
    p.add_argument("--llm", default=f"transformers:{local_model}" if local_cuda else "claude:sonnet")
    _retrieval_args(p)
    p.set_defaults(fn=cmd_ask)

    # Pass-through commands: their own options are parsed downstream.
    p = sub.add_parser("app", help="launch the Streamlit demo (extra args go to streamlit)")
    p.set_defaults(fn=cmd_app, passthrough=True)

    evals = {
        "eval-retrieval": "retrieval metrics + ablations",
        "eval-generation": "generation metrics (LLM judge, citations, refusal)",
        "eval-judge": "(re)judge saved generation runs",
        "eval-multirelease": "Rel-17 vs Rel-18 answers",
    }
    for name, help_ in evals.items():
        p = sub.add_parser(name, help=help_, add_help=False)
        p.set_defaults(fn=lambda a, n=name: _eval(n, a.rest), passthrough=True)

    a, rest = ap.parse_known_args(argv)
    if rest and not getattr(a, "passthrough", False):
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    a.rest = rest
    a.fn(a)


def _eval(name: str, rest: list[str]) -> None:
    from . import evaluation
    from .llm import QuotaExhausted, stats_line

    try:
        getattr(evaluation, name.removeprefix("eval-") + "_main")(rest)
    except QuotaExhausted as e:
        print(f"\nSTOPPED: {e}\nCompleted calls are cached; re-run the same command later to resume at no cost.")
        print(stats_line())
        sys.exit(2)
    print(stats_line())


if __name__ == "__main__":
    main()
