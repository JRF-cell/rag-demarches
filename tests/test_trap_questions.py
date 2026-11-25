import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.split import CHUNKS

TRAPS = Path("eval/questions_pieges.jsonl")
NO_TARGET = {"out_of_corpus", "vague"}


def traps() -> list[dict]:
    return [json.loads(line) for line in TRAPS.read_text(encoding="utf-8").splitlines() if line]


def test_trap_file_is_well_formed():
    rows = traps()
    assert len({r["id"] for r in rows}) == len(rows)
    assert Counter(r["category"] for r in rows) == {
        "out_of_corpus": 6,
        "vague": 4,
        "colloquial": 5,
        "false_premise": 5,
    }
    for r in rows:
        assert bool(r["relevant_chunk_ids"]) == (r["category"] not in NO_TARGET), r["id"]
        assert bool(r["correction"]) == (r["category"] == "false_premise"), r["id"]
        fiches = sorted({c.split("-")[0] for c in r["relevant_chunk_ids"]})
        assert r["target_fiche_ids"] == fiches, r["id"]


@pytest.mark.skipif(not CHUNKS.exists(), reason="processed corpus not built")
def test_trap_relevant_chunks_exist_in_the_corpus():
    known = set(pd.read_parquet(CHUNKS, columns=["chunk_id"])["chunk_id"])
    for r in traps():
        assert set(r["relevant_chunk_ids"]) <= known, r["id"]
