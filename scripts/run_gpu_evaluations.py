"""Reproduce GPU retrieval ablations in separate processes to bound VRAM use."""
from __future__ import annotations

import importlib.metadata
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gpu"


def main():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Install a CUDA build of PyTorch first.")
    OUT.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", help="core-en-bge-base, core-en-e5-base, core-en-bge-m3, core-fr-bge-m3, core+23502-en-bge-base")
    options = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1",
               HF_HOME=str(ROOT / "data/cache/huggingface"),
               HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_SYMLINKS_WARNING="1", RAG5G_DTYPE="float16",
               RAG5G_RERANK_BATCH_SIZE="8")
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "gpu": torch.cuda.get_device_name(0), "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "packages": {p: importlib.metadata.version(p) for p in ["sentence-transformers", "transformers", "numpy", "bm25s", "pandas"]},
        "inference_dtype": "float16", "index_batch_size": 16, "rerank_batch_size": 8,
        "k_evaluation": 10, "k_generation": 8, "pool": 20,
        "testset_changed": False,
        "latency_note": "Per-run mean includes first-query model loading. Historical Claude times use different hardware and are not speedup baselines.",
        "completed": [],
    }
    previous = OUT / "metadata.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        metadata["started_utc"] = old["started_utc"]
        metadata["completed"] = old["completed"]
    for collection, lang, embedders in [
        ("core", "en", ["bge-base", "e5-base", "bge-m3"]),
        ("core", "fr", ["bge-m3"]),
        ("core+23502", "en", ["bge-base"]),
    ]:
        for emb in embedders:
            case = f"{collection}-{lang}-{emb}"
            if options.case and case not in options.case:
                continue
            args = ["eval-retrieval", "--grid", "full", "--collection", collection,
                    "--embedder", emb, "--lang", lang]
            print("RUN", " ".join(args), flush=True)
            with (OUT / f"{collection}-{lang}-{emb}.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-u", "-m", "rag5g.cli", *args], cwd=ROOT,
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if args not in metadata["completed"]:
                metadata["completed"].append(args)
            (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            print("DONE", collection, lang, emb, flush=True)
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
