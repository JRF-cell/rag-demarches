"""Dense retrieval with a sentence-transformers model and exact dot-product search (D3, D14).

Chunk vectors are cached in `data/embeddings/<name>.npy` (not versioned) with the list of
hash of the encoded texts, so the corpus is encoded once per model revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.config import CONFIG_DIR, load_config, results_dir
from src.evaluation.split import CHUNKS

EMBEDDINGS = Path("data/embeddings")


def load_model(config: dict) -> SentenceTransformer:
    torch.manual_seed(config["seed"])
    model = SentenceTransformer(
        config["model"], revision=config["revision"], device=config["device"]
    )
    model.max_seq_length = config["max_seq_length"]
    return model


def encode(
    model: SentenceTransformer, texts: list[str], prefix: str, batch_size: int
) -> np.ndarray:
    """L2-normalised float32 vectors of the prefixed texts."""
    vectors = model.encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 1000,
    )
    return vectors.astype(np.float32)


def texts_hash(texts: list[str]) -> str:
    return hashlib.sha256("\n\0".join(texts).encode("utf-8")).hexdigest()


def corpus_vectors(model: SentenceTransformer, texts: list[str], config: dict) -> np.ndarray:
    """Cached chunk vectors; recomputed when the texts or the model revision change."""
    path = EMBEDDINGS / f"{config['name']}.npy"
    meta_path = path.with_suffix(".json")
    meta = {"model": config["model"], "revision": config["revision"], "texts": texts_hash(texts)}
    if path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == meta:
        return np.load(path)
    vectors = encode(model, texts, config["passage_prefix"], config["batch_size"])
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    return vectors


def top_k(vectors: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest dot products, best first."""
    scores = vectors @ query
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]
    return best[np.argsort(-scores[best], kind="stable")]


def build_dense(texts: list[str], config: dict) -> Callable[[str, int], np.ndarray]:
    """Encode (or load) the corpus; return a search giving the indices of the top k texts."""
    model = load_model(config)
    vectors = corpus_vectors(model, texts, config)

    def search(query: str, k: int) -> np.ndarray:
        q = encode(model, [query], config["query_prefix"], 1)[0]
        return top_k(vectors, q, k)

    return search


def benchmark(config: dict, config_path: Path) -> dict:
    """Encode a fixed sample of chunks and report the throughput on this machine."""
    chunks = pd.read_parquet(CHUNKS, columns=["chunk_id", "text"])
    sample = chunks.sample(config["benchmark_chunks"], random_state=config["seed"])["text"].tolist()
    model = load_model(config)
    encode(model, sample[:32], config["passage_prefix"], config["batch_size"])  # warm-up
    started = time.perf_counter()
    encode(model, sample, config["passage_prefix"], config["batch_size"])
    seconds = time.perf_counter() - started
    rate = len(sample) / seconds
    stats = {
        "device": config["device"],
        "chunks": len(sample),
        "seconds": round(seconds, 1),
        "chunks_per_second": round(rate, 1),
        "corpus_chunks": len(chunks),
        "projected_corpus_minutes": round(len(chunks) / rate / 60, 1),
    }
    out = results_dir(config, config_path)
    (out / "encoding_benchmark.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure encoding throughput on a sample.")
    parser.add_argument("name", help="config name in configs/")
    args = parser.parse_args()
    path = CONFIG_DIR / f"{args.name}.yaml"
    print(json.dumps(benchmark(load_config(path), path), indent=1))


if __name__ == "__main__":
    main()
