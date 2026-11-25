"""Split the train sheets of `eval/split.json` into fine-tuning train and dev sheets (D17).

Same method as the train/test split: sheets that share a chunk text form a group, and whole
groups are drawn per theme. The result is frozen in `eval/dev_split.json`; the test sheets
are never read.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import load_config, results_dir
from src.evaluation.split import (
    CHUNKS,
    FICHES,
    SPLIT,
    link_groups,
    shared_body_leak,
    split_groups,
)

CONFIG = Path("configs/dev_split.yaml")
DEV_SPLIT = Path("eval/dev_split.json")


def build_dev_split(fiches: pd.DataFrame, chunks: pd.DataFrame, config: dict) -> dict:
    """Dev split record over the given (train) sheets only."""
    ids = list(fiches["id"])
    groups = link_groups(chunks, ids, config["link_min_words"])
    themes = dict(zip(fiches["id"], fiches["theme"], strict=True))
    train, dev = split_groups(groups, themes, config["dev_fraction"], config["seed"])
    return {
        "seed": config["seed"],
        "dev_fraction": config["dev_fraction"],
        "link_min_words": config["link_min_words"],
        "train": train,
        "dev": dev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    train_ids = set(json.loads(SPLIT.read_text())["train"])
    fiches = pd.read_parquet(FICHES)
    fiches = fiches[fiches["id"].isin(train_ids)]
    chunks = pd.read_parquet(CHUNKS)
    chunks = chunks[chunks["fiche_id"].isin(train_ids)]
    split = build_dev_split(fiches, chunks, config)
    if DEV_SPLIT.exists():
        if json.loads(DEV_SPLIT.read_text()) != split:
            raise SystemExit(f"{DEV_SPLIT} exists and differs from the recomputed split")
        print(f"{DEV_SPLIT} already exists and matches the recomputed split")
    else:
        DEV_SPLIT.write_text(json.dumps(split, indent=1) + "\n")
        print(f"Wrote {DEV_SPLIT}")
    dev = set(split["dev"])
    side = fiches["id"].isin(dev).map({True: "dev", False: "train"})
    stats = {
        "fiches": dict(Counter(side)),
        "chunks": dict(Counter(chunks["fiche_id"].isin(dev).map({True: "dev", False: "train"}))),
        "leak": shared_body_leak(chunks, dev, config["link_min_words"]),
        "dev_fiches_by_theme": {
            theme: {"dev": int(sum(g == "dev")), "total": len(g)}
            for theme, g in side.groupby(fiches["theme"])
        },
    }
    out = results_dir(config, args.config)
    (out / "dev_split_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
