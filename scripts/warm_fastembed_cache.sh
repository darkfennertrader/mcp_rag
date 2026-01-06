#!/usr/bin/env bash
set -euo pipefail

echo "Warming FastEmbed cache inside container..."

python - << "PY"
from pathlib import Path
import os

cache_dir = Path(os.environ.get("FASTEMBED_CACHE_PATH", "/app/artifacts/models"))
cache_dir.mkdir(parents=True, exist_ok=True)

dense_model = os.environ.get("DENSE_MODEL", "").strip()
sparse_model = os.environ.get("SPARSE_MODEL", "").strip()


def is_cached(model_name: str) -> bool:
    if not model_name:
        return True
    marker = model_name.replace("/", "__")
    return any(p.is_dir() for p in cache_dir.rglob(marker))


missing = []
if dense_model and not is_cached(dense_model):
    missing.append(("dense", dense_model))
if sparse_model and not is_cached(sparse_model):
    missing.append(("sparse", sparse_model))

if not missing:
    print("FastEmbed cache already warm")
    raise SystemExit(0)

from fastembed import TextEmbedding, SparseTextEmbedding

for kind, model_name in missing:
    if kind == "dense":
        TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
    else:
        SparseTextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
    print(f"Downloaded {kind} model {model_name} into {cache_dir}")
PY
