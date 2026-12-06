"""Evaluate local Qwen on BM25 and the measured GPU reference, without paid calls."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gpu"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1",
               HF_HOME=str(ROOT / "data/cache/huggingface"), HF_HUB_OFFLINE="1",
               RAG5G_DTYPE="float16", RAG5G_RERANK_BATCH_SIZE="8", RAG5G_MAX_NEW_TOKENS="1024")
    common = ["eval-generation", "--llm", "transformers:Qwen/Qwen2.5-1.5B-Instruct", "--judge", "none", "--workers", "1"]
    cases = [
        ("local-bm25", ["--mode", "bm25", "--reranker", "none", "--routing", "--tag", "gpu-bm25"]),
        ("local-reference", ["--mode", "dense", "--embedder", "bge-base", "--reranker", "bge-reranker",
                             "--routing", "--tag", "gpu-ref"]),
    ]
    for name, extra in cases:
        print("RUN", name, flush=True)
        with (OUT / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", "-m", "rag5g.cli", *common, *extra],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print("DONE", name, flush=True)


if __name__ == "__main__":
    main()
