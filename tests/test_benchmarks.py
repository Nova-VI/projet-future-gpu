"""Check published experiment coverage without downloading model weights."""
import csv
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def rows(section):
    with (ROOT / "benchmarks" / section / "summary.csv").open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def test_evaluation_questions():
    items = yaml.safe_load((ROOT / "eval/testset.yaml").read_text(encoding="utf-8"))
    assert len({q["id"] for q in items}) == len(items) == 33
    assert Counter(q["type"] for q in items) == {"simple": 20, "cross": 10, "ooc": 3}
    assert Counter(q["specs"][0] for q in items if q["type"] == "simple") == {
        "TS 23.501": 10, "TS 24.501": 10,
    }
    assert all(len(q["gold"]) >= 2 for q in items if q["type"] == "cross")


def test_factorial_retrieval_comparison():
    core = [r for r in rows("retrieval") if r["collection"] == "core" and r["lang"] == "en"]
    for mode in ("bm25", "dense", "hybrid"):
        for routing in ("True", "False"):
            for reranker in ("-", "bge-reranker"):
                selected = [r for r in core if r["mode"] == mode and r["routing"] == routing
                            and r["reranker"] == reranker and r["embedder"] in ("-", "bge-base")]
                assert len(selected) == 1
                for key in ("all_recall@5", "all_mrr"):
                    assert 0 <= float(selected[0][key]) <= 1


def test_generation_scores_and_missing_judgments():
    runs = rows("generation")
    assert Counter(int(r["n"]) for r in runs) == {33: 6, 13: 2}
    for r in runs:
        for key in ("all_faithfulness", "all_correctness", "all_citation_accuracy"):
            if r["judge"] == "none":
                assert not r[key]
            else:
                assert 0 <= float(r[key]) <= 1
