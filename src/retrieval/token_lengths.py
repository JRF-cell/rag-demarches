"""Token length of every prefixed chunk with the tokenizer of a dense config (D3).

Writes `results/token_lengths/<config name>.json`, next to a copy of the config: length
percentiles and the number of chunks longer than the model's input limit, which are
truncated at encoding time.
"""

from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from src.config import CONFIG_DIR, RESULTS_DIR, load_config
from src.evaluation.split import CHUNKS


def token_length_stats(lengths: np.ndarray, limit: int) -> dict:
    return {
        "chunks": int(len(lengths)),
        "limit": limit,
        "over_limit": int((lengths > limit).sum()),
        "over_limit_share": round(float((lengths > limit).mean()), 4),
        **{f"p{p}": int(np.percentile(lengths, p)) for p in (50, 90, 99)},
        "max": int(lengths.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="dense config name in configs/")
    args = parser.parse_args()
    config_path = CONFIG_DIR / f"{args.name}.yaml"
    config = load_config(config_path)
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    texts = pd.read_parquet(CHUNKS, columns=["text"])["text"]
    encoded = tokenizer([config["passage_prefix"] + t for t in texts], add_special_tokens=True)
    lengths = np.array([len(ids) for ids in encoded["input_ids"]])
    stats = {"model": config["model"], "revision": config["revision"]}
    stats |= token_length_stats(lengths, config["max_seq_length"])
    out = RESULTS_DIR / "token_lengths"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, out / f"{args.name}.config.yaml")
    (out / f"{args.name}.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
