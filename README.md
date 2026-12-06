# 5G specification search and question answering

A question-answering app over 3GPP TS 23.501 and TS 24.501, with optional TS 23.502
and Release 17 documents. Supports BM25, dense and hybrid retrieval, specification
routing, cross-encoder reranking, source excerpts and local Qwen generation.

Ali Dridi, Aymen Chahed, Ghaith Gtari and Rayenne Abid

INSAT, RT5, Future Mobile Networks

This implementation extends [GGh41th/projet-future](https://github.com/GGh41th/projet-future)
with local CUDA inference and GPU evaluation. The core documents are TS 23.501
V18.12.0 and TS 24.501 V18.14.0 (Release 18). The [corpus registry](corpus.yaml)
specifies all versions and archive URLs. The parser preserves the specification,
release, clause number and title for each chunk.

## Evaluation

The [33 English questions](eval/testset.yaml) include ten from each specification,
ten that require both documents and three outside the corpus. The app's GPU
experiments page includes the [retrieval](benchmarks/retrieval/summary.csv)
and [generation](benchmarks/generation/summary.csv) tables. The tables can also
be read without downloading any models.

| Retrieval on the 30 in-corpus questions | Routing | BGE reranking | Recall@5 | MRR@10 |
|---|---|---|---:|---:|
| BM25 | Off | Off | 0.517 | 0.439 |
| Dense BGE-base | Off | Off | 0.733 | 0.676 |
| Hybrid BM25 + BGE-base | Off | Off | 0.733 | 0.620 |
| Hybrid BM25 + BGE-base | Off | On | 0.817 | 0.791 |
| Hybrid BM25 + BGE-base | On | On | 0.817 | 0.761 |
| Dense BGE-base | Off | On | 0.867 | 0.793 |
| Dense BGE-base | On | On | 0.883 | 0.809 |

Routing helped dense retrieval after reranking. For hybrid search, routing left
recall@5 unchanged and reduced MRR. The 56 retrieval runs also include French
questions, additional encoders and a larger corpus.

With routed BM25 and Sonnet reranking, Sonnet scored 0.799 for correctness,
0.971 for faithfulness and 0.966 for citation accuracy. Sonnet also judged these
answers, which limits independent validation. The local Qwen runs have no judge
scores. With routed dense retrieval and reranking, Qwen cited a source for 13 of
30 in-corpus questions and refused two of three out-of-corpus questions.
A valid clause identifier can still point to an irrelevant passage.

The generation table includes six 33-question runs and two 13-question runs
focused on the additional TS 23.502 document. Each run identifies the generator,
judge and retrieval configuration. The [GPU settings](benchmarks/gpu/metadata.json)
record the hardware, package versions and model revisions.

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
from interrupted writes. Model weights, documents, indexes, caches and new evaluation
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
the answer limit; the demo launcher sets it to 1024. The demo and the
`ask` command check citation identifiers against the retrieved clauses. For a
numbered 5GMM or 5GSM cause lookup, a matching definition takes priority. When
a citation is missing or invalid, the interface shows a labelled source excerpt
if it matches a query term and eight consecutive words of the answer. Otherwise
it returns the refusal. These checks cannot establish factual support by themselves.
The published generation scores measure raw model responses before this display
check. The evaluation commands still use those raw responses.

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
experiments page can switch between the published tables and local runs.

The generation runner compares routed BM25 with the routed dense BGE-base/BGE
reranker pipeline on the 33 questions in `eval/testset.yaml`, using Qwen and one
worker. It sets `--judge none`, reporting citation and refusal metrics while leaving
correctness and faithfulness unjudged. Cross-model quality comparisons need a
consistent judge or human evaluation. The six multi-release questions are in
`eval/multirelease.yaml`.

## Verification

Run the tests with the installed environment from the repository root.

~~~sh
python -m pytest -q
~~~

After ingestion, use this CPU-only check to retrieve sections without a generator.

~~~sh
python -m rag5g.cli search "What does cause #9 mean in 5GMM?" --mode bm25 --reranker none --routing -k 5
~~~

When the excerpts do not answer the question, the required response is
“I could not find this information in the documents.” The prompt requests it
explicitly. The measured refusal rates above show the remaining failure cases.

## Source layout

- `src/rag5g/`: ingestion, indexes, routing, retrieval, generation and evaluation.
- `app/`: Streamlit interface and GPU results page.
- `scripts/`: verified model downloader and GPU evaluation runners.
- `eval/`: evaluation questions and gold sections.
- `tests/`: download recovery and local-backend/cache regression tests.
- `corpus.yaml`: document versions, archive URLs and collections.
