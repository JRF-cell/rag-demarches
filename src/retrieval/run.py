"""Run one retrieval experiment from `configs/<name>.yaml` and write its results.

Outputs in `results/<name>/`: the config, the top-k ranking of every question
(`rankings.jsonl`), per-question metrics and a summary per evaluation subset (`metrics.json`),
with the median search latency measured per query on this machine.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG_DIR, load_config, results_dir
from src.evaluation.metrics import eval_questions, question_metrics, subsets, summarize
from src.evaluation.split import CHUNKS

Search = Callable[[str, int], list[str]]


def build_search(config: dict, chunks: pd.DataFrame) -> Search:
    """Search function returning chunk ids, for the method named in the config."""
    ids = chunks["chunk_id"].to_numpy()
    texts = chunks["text"].tolist()
    method = config["method"]
    if method == "bm25":
        from src.retrieval.bm25 import build_bm25

        bm25 = build_bm25(texts, stem=config["stem"])
        return lambda query, k: ids[bm25(query, k)].tolist()
    if method == "dense":
        from src.retrieval.dense import build_dense

        dense = build_dense(texts, config)
        return lambda query, k: ids[dense(query, k)].tolist()
    if method == "hybrid":
        from src.retrieval.hybrid import rrf

        configs = [load_config(CONFIG_DIR / f"{name}.yaml") for name in config["fuse"]]
        parts = [build_search(c, chunks) for c in configs]
        depth = config["depth"]
        return lambda query, k: rrf([s(query, depth) for s in parts], config["rrf_k"])[:k]
    raise ValueError(f"unknown method {method!r}")


def run(config: dict, config_path: Path) -> dict:
    chunks = pd.read_parquet(CHUNKS, columns=["chunk_id", "text"])
    questions = eval_questions()
    started = time.perf_counter()
    search = build_search(config, chunks)
    build_seconds = time.perf_counter() - started
    top_k = config["top_k"]
    rankings, latencies, per_question = {}, [], {}
    for q in questions:
        t0 = time.perf_counter()
        ranking = search(q["question"], top_k)
        latencies.append(time.perf_counter() - t0)
        rankings[q["id"]] = ranking
        per_question[q["id"]] = question_metrics(ranking, q["relevant_chunk_ids"])
    out = results_dir(config, config_path)
    with (out / "rankings.jsonl").open("w", encoding="utf-8") as f:
        for qid, ranking in rankings.items():
            f.write(json.dumps({"id": qid, "ranking": ranking}) + "\n")
    metrics = {
        "name": config["name"],
        "chunks_indexed": len(chunks),
        "questions": len(questions),
        "build_seconds": round(build_seconds, 1),
        "median_latency_ms": round(float(np.median(latencies)) * 1000, 2),
        "machine": f"{platform.machine()} {platform.processor()} {platform.system()}",
        "summary": summarize(per_question, subsets(questions)),
        "per_question": per_question,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="config name in configs/")
    args = parser.parse_args()
    path = CONFIG_DIR / f"{args.name}.yaml"
    metrics = run(load_config(path), path)
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_question"}, indent=1))


if __name__ == "__main__":
    main()
