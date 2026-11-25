"""Paired bootstrap confidence intervals on the difference between two retrieval runs (D15).

Both runs are scored on the same questions, so questions are resampled with replacement and
the difference of means is recomputed on each resample. The interval is the 2.5 and 97.5
percentiles; `share_not_better` is the share of resamples where B does not beat A.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from src.config import CONFIG_DIR, RESULTS_DIR, load_config, results_dir
from src.evaluation.metrics import eval_questions, subsets


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int, seed: int) -> dict:
    """Mean of b - a with a 95 % percentile interval over question resamples."""
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "delta": round(float(diff.mean()), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
        "share_not_better": round(float((means <= 0).mean()), 4),
        "b_wins": int((diff > 0).sum()),
        "a_wins": int((diff < 0).sum()),
    }


def per_question(name: str) -> dict[str, dict[str, float]]:
    return json.loads((RESULTS_DIR / name / "metrics.json").read_text())["per_question"]


def compare(config: dict) -> list[dict]:
    """One row per (comparison, subset, metric)."""
    groups = subsets(eval_questions())
    rows = []
    for a_name, b_name in config["comparisons"]:
        a, b = per_question(a_name), per_question(b_name)
        for subset in config["subsets"]:
            ids = groups[subset]
            for metric in config["metrics"]:
                stats = paired_bootstrap(
                    np.array([a[i][metric] for i in ids]),
                    np.array([b[i][metric] for i in ids]),
                    config["n_resamples"],
                    config["seed"],
                )
                row = {"a": a_name, "b": b_name, "subset": subset, "n": len(ids)}
                rows.append({**row, "metric": metric, **stats})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="bootstrap", help="config name in configs/")
    args = parser.parse_args()
    path = CONFIG_DIR / f"{args.name}.yaml"
    config = load_config(path)
    rows = compare(config)
    out = results_dir(config, path)
    (out / "comparisons.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(f"{r['b']} - {r['a']} [{r['subset']}] {r['metric']}: {r['delta']} {r['ci95']}")


if __name__ == "__main__":
    main()
