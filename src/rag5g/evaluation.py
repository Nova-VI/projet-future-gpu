"""Evaluation: retrieval metrics (recall@k, MRR), generation metrics (LLM judge +
deterministic citation/refusal checks), multi-release comparison.

All runs write per-question records and a summary under results/ so that a
later run (GPU machine, local models) only adds rows to the same tables.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from .config import EVAL_DIR, RESULTS, reference_retrieval
from .generate import RAG, format_context
from .llm import get_llm
from .retrieval import RetrievalConfig, Retriever

KS = (1, 3, 5, 10)
SEC = re.compile(r"^(TS \d{2}\.\d{3}) §(\S+)$")


def _map(fn, items: list, workers: int) -> list:
    """Sequential by default: parallel `claude -p` processes burn a subscription window in bursts."""
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


# --------------------------------------------------------------------------- helpers


def load_testset(path: Path = EVAL_DIR / "testset.yaml") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_section(s: str) -> tuple[str, str]:
    m = SEC.match(s.strip())
    if not m:
        raise ValueError(f"bad section reference {s!r}")
    return m.group(1), m.group(2)


def sec_match(spec: str, section: str, gold: tuple[str, str]) -> bool:
    """Chunk/citation (spec, section) matches a gold entry: same clause or a sub-clause of it."""
    return spec == gold[0] and (section == gold[1] or section.startswith(gold[1] + "."))


def groups_of(item: dict, key: str = "gold") -> list[list[tuple[str, str]]]:
    return [[parse_section(s) for s in g] for g in item.get(key) or []]


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "-", s).strip("-")


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(df.to_markdown(index=False, floatfmt=".3f"))


def _append_summary(row: dict, path: Path, key: list[str]) -> pd.DataFrame:
    csv = path.with_suffix(".csv")
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    if not df.empty:
        mask = pd.Series(True, index=df.index)
        for k in key:
            mask &= df[k].astype(str) == str(row[k])
        df = df[~mask]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    _write_table(df, path)
    return df


# --------------------------------------------------------------------------- retrieval


def retrieval_scores(hits: list, groups: list[list[tuple[str, str]]]) -> dict:
    rel = [any(sec_match(h.chunk["spec"], h.chunk["section"], g) for grp in groups for g in grp) for h in hits]
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    out = {"first_rank": first, "mrr": 1.0 / first if first else 0.0}
    for k in KS:
        top = hits[:k]
        covered = [any(sec_match(h.chunk["spec"], h.chunk["section"], g) for h in top for g in grp) for grp in groups]
        out[f"recall@{k}"] = sum(covered) / len(groups)
        out[f"hit@{k}"] = float(any(covered))
    return out


def route_ok(route, specs: list[str]) -> bool | None:
    if route is None:
        return None
    if not route.specs:  # searched everything: nothing filtered out
        return True
    return set(specs) <= set(route.specs)


def run_retrieval(cfg: RetrievalConfig, items: list[dict], lang: str = "en") -> pd.DataFrame:
    cfg = replace(cfg, k=max(KS))
    retriever = Retriever(cfg)
    qkey = "question_fr" if lang == "fr" else "question"

    def one(item):
        res = retriever.search(item[qkey])
        row = {"id": item["id"], "type": item["type"], **retrieval_scores(res.hits, groups_of(item))}
        if item.get("gold_23502") and "TS 23.502" in retriever.specs:
            g = [[parse_section(s) for s in item["gold_23502"]]]
            row["hit23502@10"] = retrieval_scores(res.hits, g)["hit@10"]
        row["route"] = res.route.label if res.route else "off"
        row["route_ok"] = route_ok(res.route, item["specs"])
        row["latency_s"] = res.timings["total"]
        row["top"] = " ".join(f"{h.chunk['spec'][3:]}§{h.chunk['section']}" for h in res.hits[:5])
        return row

    return pd.DataFrame(_map(one, items, workers=1))


def summarize_retrieval(df: pd.DataFrame) -> dict:
    out = {}
    for name, sub in [("all", df), ("simple", df[df.type == "simple"]), ("cross", df[df.type == "cross"])]:
        if sub.empty:
            continue
        for k in KS:
            out[f"{name}_recall@{k}"] = sub[f"recall@{k}"].mean()
        out[f"{name}_mrr"] = sub["mrr"].mean()
    if "hit23502@10" in df:
        out["cross_hit23502@10"] = df["hit23502@10"].mean()
    if df["route_ok"].notna().any():
        out["route_ok"] = df["route_ok"].dropna().astype(float).mean()
    out["latency_s"] = df["latency_s"].mean()
    return out


GRIDS = {
    # runnable without local models (BM25 + Claude listwise reranker)
    "now": [
        dict(mode="bm25", reranker=None, routing=False),
        dict(mode="bm25", reranker=None, routing=True),
        dict(mode="bm25", reranker="llm:claude:sonnet", routing=False),
        dict(mode="bm25", reranker="llm:claude:sonnet", routing=True),
    ],
    "bm25": [dict(mode="bm25", reranker=None, routing=False), dict(mode="bm25", reranker=None, routing=True)],
    # full ablation for the GPU machine: {bm25, dense, hybrid} x {no rerank, cross-encoder} x {routing on/off}
    "full": [
        dict(mode=m, reranker=r, routing=ro)
        for m in ("bm25", "dense", "hybrid")
        for r in (None, "bge-reranker")
        for ro in (False, True)
    ],
}


def retrieval_main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="rag5g eval-retrieval")
    ap.add_argument("--grid", default="now", choices=sorted(GRIDS))
    ap.add_argument("--collection", default="core")
    ap.add_argument("--embedder", action="append", help="dense/hybrid embedder(s) (default bge-base)")
    ap.add_argument("--reranker", default=None, help="override the reranker used by grid rows that rerank")
    ap.add_argument("--lang", default="en", choices=["en", "fr"])
    ap.add_argument("--pool", type=int, default=20)
    a = ap.parse_args(argv)

    items = [i for i in load_testset() if i["type"] != "ooc"]
    summary_path = RESULTS / "retrieval" / "summary"
    for emb in a.embedder or ["bge-base"]:
        for row in GRIDS[a.grid]:
            if row["mode"] == "bm25" and emb != (a.embedder or ["bge-base"])[0]:
                continue  # BM25 rows do not depend on the embedder
            reranker = (a.reranker or row["reranker"]) if row["reranker"] else None
            cfg = RetrievalConfig(collection=a.collection, mode=row["mode"], embedder=emb,
                                  reranker=reranker, routing=row["routing"], pool=a.pool)  # fmt: skip
            df = run_retrieval(cfg, items, a.lang)
            run = f"{cfg.name}__{a.lang}"
            _write_table(df, RESULTS / "retrieval" / "runs" / run)
            s = summarize_retrieval(df)
            meta = {"run": run, "collection": a.collection, "mode": cfg.mode,
                    "embedder": emb if cfg.mode != "bm25" else "-", "reranker": reranker or "-",
                    "routing": cfg.routing, "lang": a.lang}  # fmt: skip
            _append_summary({**meta, **{k: round(v, 4) for k, v in s.items()}}, summary_path, ["run"])
            print(f"{run}: R@5={s['all_recall@5']:.3f} R@10={s['all_recall@10']:.3f} MRR={s['all_mrr']:.3f}")


# --------------------------------------------------------------------------- generation

JUDGE_SYSTEM = """You are a strict evaluator of a retrieval-augmented question answering system over 3GPP specifications.
You receive a question, a reference answer written by an expert from the specification, the context excerpts that the system retrieved, and the system's answer.
Score the system's answer with three numbers in [0, 1]:
- faithfulness: fraction of the factual claims in the answer that are supported by the context excerpts (not by your own knowledge). 1.0 if every claim is supported.
- correctness: how well the answer matches the reference answer's key facts: 1.0 all key facts present and nothing contradicting; about 0.5 partially correct or incomplete; 0.0 wrong, missing, or an unjustified refusal.
- citation_accuracy: fraction of the answer's citations [TS xx.xxx §section] whose cited excerpt actually supports the statement it is attached to. Use 0.0 if the answer contains claims but no citations.
Reply with a single JSON object only: {"faithfulness": x, "correctness": x, "citation_accuracy": x, "rationale": "one or two sentences"}"""


def judge_user_prompt(item: dict, question: str, context: str, answer: str) -> str:
    return (
        f"Question: {question}\n\nReference answer: {item.get('reference', '')}\n\n"
        f"Context excerpts given to the system:\n\n{context}\n\n=====\n\nSystem answer:\n{answer}"
    )


def parse_judge(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        # Models occasionally emit invalid escapes (\'); recover the fields individually.
        d = {k: v for k, v in re.findall(r'"(faithfulness|correctness|citation_accuracy)"\s*:\s*([0-9.]+)', text)}
        if r := re.search(r'"rationale"\s*:\s*"(.*)', text, re.S):
            d["rationale"] = r.group(1).rstrip('"} \n')
    out = {}
    for k in ("faithfulness", "correctness", "citation_accuracy"):
        try:
            out[k] = min(1.0, max(0.0, float(d[k])))
        except (KeyError, TypeError, ValueError):
            out[k] = math.nan
    out["rationale"] = d.get("rationale", text[:300])
    return out


def cite_scores(citations, invalid, groups) -> dict:
    n = len(citations)
    out = {"n_citations": n, "citation_validity": (n - len(invalid)) / n if n else math.nan}
    if groups:
        hit = [any(sec_match(s, sec, g) or sec_match(g[0], g[1], (s, sec)) for s, sec in citations for g in grp)
               for grp in groups]  # fmt: skip
        out["citation_gold_recall"] = sum(hit) / len(groups)
    return out


def generate_row(rag: RAG, item: dict, lang: str) -> tuple[dict, str]:
    question = item["question_fr" if lang == "fr" else "question"]
    ans = rag.answer(question)
    groups = groups_of(item)
    row = {
        "id": item["id"], "type": item["type"], "question": question, "answer": ans.text,
        "refused": ans.refused, "citations": [f"{s} §{x}" for s, x in ans.citations],
        "invalid_citations": [f"{s} §{x}" for s, x in ans.invalid_citations],
        "hits": [h.chunk["id"] for h in ans.retrieval.hits],
        "route": ans.retrieval.route.label if ans.retrieval.route else "off",
        "model": ans.completion.model, "input_tokens": ans.completion.input_tokens,
        "output_tokens": ans.completion.output_tokens, "latency_s": ans.completion.latency_s,
        "retrieval_latency_s": ans.retrieval.timings["total"],
    }  # fmt: skip
    row.update(retrieval_scores(ans.retrieval.hits, groups) if groups else {})
    row.update(cite_scores(ans.citations, ans.invalid_citations, groups))
    row["refusal_correct"] = float(ans.refused == (item["type"] == "ooc"))
    row.update(faithfulness=math.nan, correctness=math.nan, citation_accuracy=math.nan, rationale="not judged")
    return row, format_context(ans.retrieval.hits)


def judge_row(judge, item: dict, row: dict, context: str) -> dict:
    ooc = item["type"] == "ooc"
    if row["refused"]:
        # A refusal states nothing unsupported; it is correct only out of corpus.
        row.update(faithfulness=1.0, correctness=float(ooc), citation_accuracy=math.nan, rationale="refusal")
        return row
    j = judge.complete(JUDGE_SYSTEM, judge_user_prompt(item, row["question"], context, row["answer"]))
    row.update(parse_judge(j.text))
    if ooc:
        row["correctness"] = 0.0  # answered a question whose answer is not in the corpus
    return row


def _chunk_lookup() -> dict[str, dict]:
    from .config import documents
    from .ingest import load_chunks

    return {c["id"]: c for d in documents() for c in load_chunks(d)}


def context_from_ids(ids: list[str], lookup: dict[str, dict]) -> str:
    from .retrieval import Hit

    return format_context([Hit(lookup[i], rank, 0.0) for rank, i in enumerate(ids, 1)])


def _save_run(run: str, rows: list[dict], meta: dict) -> dict:
    out_dir = RESULTS / "generation" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{run}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (out_dir / f"{run}.meta.json").write_text(json.dumps(meta, indent=2))
    s = summarize_generation(pd.DataFrame(rows))
    _append_summary({"run": run, **meta, "n": len(rows), **s}, RESULTS / "generation" / "summary", ["run"])
    return s


GEN_METRICS = ["correctness", "faithfulness", "citation_accuracy", "citation_validity",
               "citation_gold_recall", "refusal_correct", "recall@5", "latency_s", "output_tokens"]  # fmt: skip


def summarize_generation(df: pd.DataFrame) -> dict:
    out = {}
    for name, sub in [("all", df), ("simple", df[df.type == "simple"]), ("cross", df[df.type == "cross"]),
                      ("ooc", df[df.type == "ooc"])]:  # fmt: skip
        if sub.empty:
            continue
        for m in GEN_METRICS:
            if m in sub and sub[m].notna().any():
                out[f"{name}_{m}"] = round(float(sub[m].mean()), 4)
    return out


def generation_main(argv: list[str]) -> None:
    pref = reference_retrieval()
    ap = argparse.ArgumentParser(prog="rag5g eval-generation")
    ap.add_argument("--llm", action="append", help="generator(s), e.g. claude:sonnet claude:opus ollama:qwen2.5:7b")
    ap.add_argument("--judge", default="claude:sonnet")
    ap.add_argument("--collection", default="core")
    ap.add_argument("--mode", default=pref.get("mode", "bm25"), choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--embedder", default=pref.get("embedder", "bge-base"))
    ap.add_argument("--reranker", default=pref.get("reranker"))
    ap.add_argument("--no-routing", action="store_true", default=not pref.get("routing", True))
    ap.add_argument("--routing", dest="no_routing", action="store_false")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--pool", type=int, default=20)
    ap.add_argument("--lang", default="en", choices=["en", "fr"])
    ap.add_argument("--ids", nargs="*", help="subset of question ids")
    ap.add_argument("--types", nargs="*", help="subset of question types (simple cross ooc)")
    ap.add_argument("--workers", type=int, default=1, help="parallel calls (keep 1 on a subscription)")
    ap.add_argument("--tag", default="", help="suffix for the run name")
    a = ap.parse_args(argv)

    items = load_testset()
    if a.ids:
        items = [i for i in items if i["id"] in a.ids]
    if a.types:
        items = [i for i in items if i["type"] in a.types]
    cfg = RetrievalConfig(collection=a.collection, mode=a.mode, embedder=a.embedder, reranker=None if a.reranker in (None, "none") else a.reranker,
                          routing=not a.no_routing, k=a.k, pool=a.pool)  # fmt: skip
    judge = None if a.judge == "none" else get_llm(a.judge)
    for llm_spec in a.llm or ["claude:sonnet"]:
        rag = RAG(cfg, llm_spec)

        def one(item):
            row, context = generate_row(rag, item, a.lang)
            print(f"{item['id']}: generated, refused={row['refused']}", flush=True)
            return judge_row(judge, item, row, context) if judge else row

        rows = _map(one, items, a.workers)
        run = f"{cfg.name}__{_slug(llm_spec)}__{a.lang}" + (f"__{a.tag}" if a.tag else "")
        meta = {"llm": llm_spec, "judge": a.judge, "retrieval": cfg.name, "lang": a.lang}
        s = _save_run(run, rows, meta)
        print(f"{run}: correctness={s.get('all_correctness')} faithfulness={s.get('all_faithfulness')} "
              f"refusal_ok={s.get('all_refusal_correct')} cite_valid={s.get('all_citation_validity')}")  # fmt: skip


def judge_main(argv: list[str]) -> None:
    """(Re)judge saved generation runs, e.g. runs produced with `--judge none` on a machine without Claude."""
    ap = argparse.ArgumentParser(prog="rag5g eval-judge")
    ap.add_argument("runs", nargs="+", help="run names (results/generation/runs/<run>.jsonl)")
    ap.add_argument("--judge", default="claude:sonnet")
    ap.add_argument("--force", action="store_true", help="re-judge rows that already have scores")
    ap.add_argument("--workers", type=int, default=1, help="parallel calls (keep 1 on a subscription)")
    a = ap.parse_args(argv)
    judge = get_llm(a.judge)
    items = {i["id"]: i for i in load_testset()}
    lookup = _chunk_lookup()
    for run in a.runs:
        run = Path(run).name.removesuffix(".jsonl")
        path = RESULTS / "generation" / "runs" / f"{run}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        meta = json.loads(path.with_suffix(".meta.json").read_text())

        def one(row):
            if not a.force and row.get("rationale") != "not judged":
                return row
            return judge_row(judge, items[row["id"]], row, context_from_ids(row["hits"], lookup))

        rows = _map(one, rows, a.workers)
        s = _save_run(run, rows, {**meta, "judge": a.judge})
        print(f"{run}: correctness={s.get('all_correctness')} faithfulness={s.get('all_faithfulness')}")


# --------------------------------------------------------------------------- multi-release


def multirelease_main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="rag5g eval-multirelease")
    ap.add_argument("--llm", default="claude:sonnet")
    ap.add_argument("--judge", default="claude:sonnet")
    ap.add_argument("--mode", default="bm25")
    ap.add_argument("--embedder", default="bge-base")
    ap.add_argument("--reranker", default=None)
    a = ap.parse_args(argv)
    with open(EVAL_DIR / "multirelease.yaml", encoding="utf-8") as f:
        items = yaml.safe_load(f)
    judge = get_llm(a.judge)
    rows = []

    def one(args):
        item, rel = args
        cfg = RetrievalConfig(collection="multirel", mode=a.mode, embedder=a.embedder, reranker=a.reranker,
                              routing=True, release=rel)  # fmt: skip
        rag = RAG(cfg, a.llm)
        ans = rag.answer(item["question"])
        gold = [parse_section(s) for s in item.get(f"gold_r{rel}") or []]
        found = any(sec_match(h.chunk["spec"], h.chunk["section"], g) for h in ans.retrieval.hits for g in gold)
        expected = item[f"expected_r{rel}"]
        jitem = {"reference": expected}
        j = parse_judge(judge.complete(JUDGE_SYSTEM, judge_user_prompt(
            jitem, item["question"], format_context(ans.retrieval.hits), ans.text)).text)  # fmt: skip
        return {"id": item["id"], "release": rel, "question": item["question"], "answer": ans.text,
                "refused": ans.refused, "gold_retrieved": found if gold else None,
                "citations": [f"{s} §{x}" for s, x in ans.citations], "correctness": j["correctness"],
                "faithfulness": j["faithfulness"], "rationale": j["rationale"],
                "expected": expected, "difference": item.get("difference", "")}  # fmt: skip

    rows = _map(one, [(i, r) for i in items for r in (17, 18)], workers=1)
    df = pd.DataFrame(rows)
    out = RESULTS / "multirelease" / f"{_slug(a.llm)}_{a.mode}"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(out.with_suffix(".jsonl"), orient="records", lines=True, force_ascii=False)
    _write_table(df[["id", "release", "refused", "gold_retrieved", "correctness", "faithfulness", "citations"]], out)
    print(df.groupby("release")[["refused", "correctness", "faithfulness"]].mean())


__all__ = ["retrieval_main", "generation_main", "multirelease_main"]
