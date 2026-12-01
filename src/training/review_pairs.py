"""Hand review of a random sample of training pairs (D16).

`--sample` writes `data/pairs/review_sample.md`: each pair shows the question, the sheet title
and the chunk text, followed by a `Verdict:` line to fill with `ok` or `bad: <reason>`.
`--stats` reads the filled file and writes `results/pairs/review_stats.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, load_config
from src.evaluation.split import CHUNKS
from src.training.generate_pairs import CONFIG, PAIRS

SAMPLE = Path("data/pairs/review_sample.md")
STATS = RESULTS_DIR / "pairs" / "review_stats.json"
ITEM = re.compile(r"^## (\d+)\. (\S+)$", re.M)
VERDICT = re.compile(r"^Verdict:[ \t]*(.*)$", re.M)


def draw(pairs: list[dict], size: int, seed: int) -> list[dict]:
    """Random train-side pairs, in a reproducible order."""
    train = [p for p in pairs if p["side"] == "train"]
    rng = np.random.default_rng(seed)
    return [train[i] for i in sorted(rng.choice(len(train), size=size, replace=False))]


def render(sample: list[dict], chunks: pd.DataFrame) -> str:
    info = chunks.set_index("chunk_id")
    out = [
        "# Training pair review",
        "",
        "For each pair, write `ok` after `Verdict:` if the chunk answers the question and the",
        "question names its procedure; otherwise write `bad: <reason>`.",
        "",
    ]
    for n, pair in enumerate(sample, start=1):
        chunk = info.loc[pair["chunk_id"]]
        out += [
            f"## {n}. {pair['chunk_id']}",
            "",
            f"Question: {pair['question']}",
            "",
            f"Sheet: {chunk['title']}",
            "",
            "```text",
            chunk["text"].strip(),
            "```",
            "",
            "Verdict:",
            "",
        ]
    return "\n".join(out)


def parse_verdicts(text: str) -> dict[str, str]:
    """Verdict of each reviewed chunk id, `""` when not filled yet."""
    heads = list(ITEM.finditer(text))
    verdicts = {}
    for head, nxt in zip(heads, [*heads[1:], None], strict=True):
        block = text[head.end() : nxt.start() if nxt else len(text)]
        found = VERDICT.findall(block)
        verdicts[head.group(2)] = found[-1].strip() if found else ""
    return verdicts


def review_stats(verdicts: dict[str, str]) -> dict:
    labels = Counter(v.split(":", 1)[0].strip().lower() for v in verdicts.values() if v)
    reasons = [v.split(":", 1)[1].strip() for v in verdicts.values() if v.lower().startswith("bad")]
    reviewed = sum(labels.values())
    return {
        "size": len(verdicts),
        "reviewed": reviewed,
        "ok": labels["ok"],
        "bad": labels["bad"],
        "bad_rate": round(labels["bad"] / reviewed, 3) if reviewed else None,
        "bad_reasons": reasons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="write the review file")
    parser.add_argument("--stats", action="store_true", help="count the filled verdicts")
    args = parser.parse_args()
    config = load_config(CONFIG)
    if args.sample:
        if SAMPLE.exists():
            raise SystemExit(f"{SAMPLE} exists; it may hold verdicts, remove it by hand first")
        pairs = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines()]
        sample = draw(pairs, config["review_sample"], config["seed"])
        chunks = pd.read_parquet(CHUNKS, columns=["chunk_id", "title", "text"])
        SAMPLE.write_text(render(sample, chunks), encoding="utf-8")
        print(f"Wrote {len(sample)} pairs to {SAMPLE}")
    if args.stats:
        stats = review_stats(parse_verdicts(SAMPLE.read_text(encoding="utf-8")))
        STATS.parent.mkdir(parents=True, exist_ok=True)
        STATS.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
