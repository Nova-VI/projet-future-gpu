# 5G specification RAG with local CUDA inference

A question-answering app over 3GPP TS 23.501 and TS 24.501, with optional TS 23.502
and Release 17 documents. Supports BM25, dense and hybrid retrieval, specification
routing, cross-encoder reranking, source excerpts and local Qwen generation.

Based on [GGh41th/projet-future](https://github.com/GGh41th/projet-future), with
local CUDA inference and GPU evaluation workflows. Original author metadata and
evaluation questions are preserved.

## Windows GPU setup

Tested on Python 3.12 with an RTX 4060 (8 GB), PyTorch 2.5.1 CUDA 12.1 and FP16.
Run these commands from the repository directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe scripts/download_gpu_models.py BAAI/bge-base-en-v1.5 BAAI/bge-reranker-v2-m3 Qwen/Qwen2.5-1.5B-Instruct
.\.venv\Scripts\rag5g.exe ingest
$env:HF_HOME = "$PWD/data/cache/huggingface"
$env:RAG5G_DTYPE = "float16"
.\.venv\Scripts\rag5g.exe index core --embedder bge-base --batch-size 16
.\run-demo.ps1
```

Open http://127.0.0.1:8501. With CUDA and the downloaded Qwen snapshot available,
the app selects local Qwen without an API key. When the core BGE-base index is
available, retrieval defaults to dense BGE-base, the local BGE reranker and
specification routing. Retrieval and generation move model weights between CPU
and GPU between stages to fit the 8 GB card.

Downloads pin upstream model revisions and verify official LFS SHA-256 hashes.
Partial model downloads resume; corpus archives and response-cache records recover
from interrupted writes. Model weights, documents, indexes, caches and evaluation
outputs are generated locally under `data/` and `results/`.

## Command-line use

```powershell
.\.venv\Scripts\rag5g.exe search "What does cause #9 mean in 5GMM?" --mode bm25 --reranker none
.\.venv\Scripts\rag5g.exe ask "What does cause #9 mean in 5GMM?" --llm transformers:Qwen/Qwen2.5-1.5B-Instruct --mode dense --embedder bge-base --reranker bge-reranker
.\.venv\Scripts\python.exe -m pytest -q
```

Other generation backends are `claude:<model>` through an authenticated Claude CLI,
`ollama:<model>` through Ollama, and `openai:<model>` through an OpenAI-compatible
endpoint configured with `OPENAI_BASE_URL` and `OPENAI_API_KEY`.

The local generator uses greedy FP16 inference. `RAG5G_MAX_NEW_TOKENS` controls
the answer limit; the demo launcher sets it to 1024. The app warns when an answer
has no recognized source citations. Verify generated answers against the excerpts:
small local models can omit citations, cite unsuitable passages or fail to refuse
unsupported questions.

## GPU evaluation

For the complete retrieval grids, first download all five pinned model snapshots
and build the additional indexes:

```powershell
.\.venv\Scripts\python.exe scripts/download_gpu_models.py
$env:HF_HOME = "$PWD/data/cache/huggingface"
$env:RAG5G_DTYPE = "float16"
.\.venv\Scripts\rag5g.exe index core core+23502 multirel --embedder bge-base --embedder e5-base --embedder bge-m3 --batch-size 16
.\.venv\Scripts\python.exe scripts/run_gpu_evaluations.py
.\.venv\Scripts\python.exe scripts/run_local_generation.py
```

The retrieval runner runs grids in separate processes to release VRAM. It covers
BGE-base, E5-base, BGE-M3, dense/hybrid modes and cross-encoder reranking. The GPU
results page reads the generated metadata and retrieval CSV files.

The generation runner compares routed BM25 with the routed dense BGE-base/BGE
reranker pipeline on the 33 questions in `eval/testset.yaml`, using Qwen and one
worker. It sets `--judge none`, reporting citation and refusal metrics while leaving
correctness and faithfulness unjudged. Cross-model quality comparisons need a
consistent judge or human evaluation. The six multi-release questions are in
`eval/multirelease.yaml`.

## Source layout

- `src/rag5g/`: ingestion, indexes, routing, retrieval, generation and evaluation.
- `app/`: Streamlit interface and GPU results page.
- `scripts/`: verified model downloader and GPU evaluation runners.
- `eval/`: evaluation questions and gold sections.
- `tests/`: download recovery and local-backend/cache regression tests.
- `corpus.yaml`: document versions, archive URLs and collections.
