"""Download pinned model snapshots over resumable HTTP and verify LFS SHA-256."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import sys
import os

import requests

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2", "BAAI/bge-m3", "BAAI/bge-reranker-v2-m3", "Qwen/Qwen2.5-1.5B-Instruct"]
REVISIONS = {
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "intfloat/e5-base-v2": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}


def download_ranges(url, partial, total):
    offset = partial.stat().st_size if partial.exists() else 0
    ranges = [(start, min(start + 32 * 1024 * 1024, total) - 1)
              for start in range(offset, total, 32 * 1024 * 1024)]
    segments = partial.parent / (partial.name + ".segments")
    segments.mkdir(exist_ok=True)

    def segment(bounds):
        start, end = bounds
        path = segments / str(start)
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        for attempt in range(5):
            try:
                r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 60))
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != end - start + 1:
                    raise OSError("Server returned an invalid range")
                with path.open("wb") as stream:
                    stream.write(r.content)
                    stream.flush()
                    os.fsync(stream.fileno())
                print("RANGE", partial.parent.name, end + 1, "/", total, flush=True)
                return path
            except (OSError, requests.RequestException) as error:
                print("RETRY RANGE", partial.parent.name, start, str(error), flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(segment, ranges))
    with partial.open("ab") as out:
        for path in paths:
            with path.open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    out.write(block)
        out.flush()
        os.fsync(out.fileno())
    # Interrupted assembly can leave segments below the new resume offset.
    for path in segments.iterdir():
        if path.is_file() and path.name.isdecimal():
            path.unlink()
    segments.rmdir()


def fetch(model):
    revision = f"/revision/{REVISIONS[model]}" if model in REVISIONS else ""
    response = requests.get(f"https://huggingface.co/api/models/{model}{revision}?blobs=true", timeout=60)
    response.raise_for_status()
    meta = response.json()
    target = ROOT / "data/models" / model.replace("/", "--")
    target.mkdir(parents=True, exist_ok=True)
    for entry in meta["siblings"]:
        name = entry["rfilename"]
        is_weight = name == "pytorch_model.bin" and model == "BAAI/bge-m3"
        if name.split("/")[0] in {"onnx", "openvino"} or not (is_weight or name.endswith((".json", ".safetensors", ".txt", ".model", ".jinja"))):
            continue
        out = target / name
        size = entry.get("size")
        digest = (entry.get("lfs") or {}).get("sha256")
        if out.exists() and (size is None or out.stat().st_size == size):
            if not digest or hashlib.file_digest(out.open("rb"), "sha256").hexdigest() == digest:
                continue
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(out.suffix + ".part")
        for attempt in range(5):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                print("FETCH", model, name, offset, flush=True)
                url = f"https://huggingface.co/{model}/resolve/{meta['sha']}/{name}?download=true"
                if size and size > 100 * 1024 * 1024:
                    download_ranges(url, partial, size)
                else:
                    with requests.get(url, headers=headers, stream=True, timeout=(30, 60)) as r:
                        r.raise_for_status()
                        mode = "ab" if offset and r.status_code == 206 else "wb"
                        with partial.open(mode) as stream:
                            for chunk in r.iter_content(1024 * 1024):
                                stream.write(chunk)
                if size is not None and partial.stat().st_size != size:
                    raise OSError(f"Incomplete {name}: {partial.stat().st_size}/{size}")
                if digest:
                    with partial.open("rb") as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    if actual != digest:
                        partial.unlink()
                        raise OSError(f"SHA-256 mismatch: {name}")
                partial.replace(out)
                print("OK", model, name, out.stat().st_size, flush=True)
                break
            except (OSError, requests.RequestException) as error:
                print("RETRY", model, name, str(error), flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)
    if model == "BAAI/bge-m3" and not (target / "model.safetensors").exists():
        import torch
        from safetensors.torch import save_file
        # The official SHA-256-verified BGE-M3 snapshot only publishes PyTorch weights.
        # Convert that exact state dict locally for Transformers' safetensors loader.
        state = torch.load(target / "pytorch_model.bin", map_location="cpu", weights_only=True)
        converted = target / "model.safetensors.part"
        save_file({k: v.contiguous() for k, v in state.items()}, str(converted), metadata={"format": "pt"})
        converted.replace(target / "model.safetensors")
        del state
    provenance = target / "snapshot-provenance.json.tmp"
    with provenance.open("w", encoding="utf-8") as stream:
        json.dump({"model": model, "revision": meta["sha"]}, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    provenance.replace(target / "snapshot-provenance.json")
    print("COMPLETE", model, flush=True)


if __name__ == "__main__":
    for model in sys.argv[1:] or MODELS:
        fetch(model)
