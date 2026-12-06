$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
$env:PYTHONUTF8 = '1'
$env:HF_HOME = Join-Path $PSScriptRoot 'data/cache/huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RAG5G_DTYPE = 'float16'
$env:RAG5G_RERANK_BATCH_SIZE = '8'
$env:RAG5G_MAX_NEW_TOKENS = '1024'
& (Join-Path $PSScriptRoot '.venv/Scripts/python.exe') -m streamlit run app/app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
