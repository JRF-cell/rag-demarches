"""Generate (question, chunk) fine-tuning pairs from train sheets with an LLM (D16).

Without `--call`, the script only plans the prompts and estimates calls and tokens (dry run).
With `--call`, it queries the API for prompts that are not cached yet, paced on requests and
tokens per minute, then rebuilds `data/pairs/pairs.jsonl` from the cache. Pairs of dev sheets
(`eval/dev_split.json`) are written with `side: dev` and are never trained on.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, results_dir
from src.env import load_env
from src.evaluation.gemini import (
    GeminiClient,
    QuotaExhausted,
    ServiceUnavailable,
    response_text,
    usage_counts,
)
from src.evaluation.generate_questions import CACHE_DIR, EXCLUDED, parse_questions, word_overlap
from src.evaluation.split import CHUNKS, SPLIT, normalize_body
from src.training.dev_split import DEV_SPLIT

CONFIG = Path("configs/pairs.yaml")
PAIRS = Path("data/pairs/pairs.jsonl")
TRAPS = Path("eval/questions_pieges.jsonl")

PROMPT = """Tu prépares des données d'entraînement pour un moteur de recherche sur les démarches \
administratives françaises. Voici des extraits d'une fiche de Service-Public.fr, chacun précédé \
de son identifiant entre crochets.

Pour chaque extrait, écris une question qu'un particulier pourrait poser et dont la réponse se \
trouve dans cet extrait :
- formule la question avec tes propres mots, comme un usager qui ne connaît pas le vocabulaire \
administratif ; ne recopie pas les phrases de l'extrait ;
- la question doit se comprendre seule, sans voir la fiche : nomme la démarche ou la situation.

Réponds uniquement par un tableau JSON avec exactement une question par extrait, de la forme :
[{{"chunk_id": "...", "question": "..."}}]

Fiche : {title}

Extraits :
{excerpts}"""

FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def eligible_chunks(chunks: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Train-side chunks that may serve as a pair source, one per distinct text (D16)."""
    split = json.loads(SPLIT.read_text())
    train_side = set(split["train"])
    excluded = set(json.loads(EXCLUDED.read_text())["chunk_ids"])
    traps = {
        f for t in map(json.loads, TRAPS.read_text().splitlines()) for f in t["target_fiche_ids"]
    }
    norm = chunks["body"].map(normalize_body)
    test_bodies = set(norm[chunks["fiche_id"].isin(set(split["test"]))])
    keep = (
        chunks["fiche_id"].isin(train_side)
        & ~chunks["fiche_id"].isin(traps)
        & ~chunks["chunk_id"].isin(excluded)
        & (chunks["n_words"] >= config["min_chunk_words"])
        & ~norm.isin(test_bodies)
    )
    kept = chunks[keep].sort_values("chunk_id", kind="stable")
    return kept[~kept["body"].map(normalize_body).duplicated()]


def sample_chunks(eligible: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """One chunk per sheet first, then the rest at random, up to `n` chunks."""
    rng = np.random.default_rng(seed)
    first = [
        group.index[rng.integers(len(group))]
        for _, group in eligible.groupby("fiche_id", sort=True)
    ]
    rest = eligible.index.difference(first)
    extra = list(rest[rng.permutation(len(rest))][: max(n - len(first), 0)])
    return eligible.loc[sorted(first[:n] + extra)]


def plan_prompts(sampled: pd.DataFrame, per_call: int) -> list[dict]:
    """Prompts of up to `per_call` chunks of the same sheet, in document order."""
    plans = []
    for fid, group in sampled.groupby("fiche_id", sort=True):
        group = group.sort_values("chunk_id")
        for start in range(0, len(group), per_call):
            part = group.iloc[start : start + per_call]
            excerpts = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in part.itertuples())
            prompt = PROMPT.format(title=part["title"].iloc[0], excerpts=excerpts)
            plans.append({"fiche_id": fid, "chunk_ids": list(part["chunk_id"]), "prompt": prompt})
    return plans


def generation_config(config: dict) -> dict:
    """Generation options in the format of the provider named in the config."""
    if config.get("provider", "gemini") == "chat":
        gen = {"temperature": config["temperature"]}
        if config.get("send_seed", True):
            gen["seed"] = config["seed"]
        if config.get("json_mode", True):
            gen["response_format"] = {"type": "json_object"}
        return gen
    gen = {"temperature": config["temperature"]}
    if config.get("send_seed", True):
        gen["seed"] = config["seed"]
    if config.get("json_mode", True):
        gen["responseMimeType"] = "application/json"
    if config.get("thinking_level"):
        gen["thinkingConfig"] = {"thinkingLevel": config["thinking_level"]}
    return gen


def expected_tokens(plan: dict, config: dict) -> int:
    """Input plus output tokens of one call, estimated from characters (dry run and pacing)."""
    tokens_in = len(plan["prompt"]) / config["chars_per_token"]
    per_question = config["output_tokens_per_question"] + config.get(
        "thinking_tokens_per_question", 0
    )
    return round(tokens_in + len(plan["chunk_ids"]) * per_question)


def estimate(plans: list[dict], client: GeminiClient, config: dict) -> dict:
    """Calls still to make, estimated tokens and duration, before spending any quota."""
    gen = generation_config(config)
    todo = [p for p in plans if not client.is_cached(p["prompt"], gen)]
    tokens = [expected_tokens(p, config) for p in todo]
    per_call = float(np.mean(tokens)) if tokens else 0.0
    calls_per_minute = min(
        config["requests_per_minute"], config["tokens_per_minute"] / max(per_call, 1)
    )
    return {
        "model": config["model"],
        "prompts": len(plans),
        "chunks": sum(len(p["chunk_ids"]) for p in plans),
        "cached": len(plans) - len(todo),
        "calls_to_make": len(todo),
        "calls_this_run": min(len(todo), config["max_calls_per_run"], config["requests_per_day"]),
        "estimated_tokens_per_call": round(per_call),
        "estimated_total_tokens": int(sum(tokens)),
        "paced_calls_per_minute": round(calls_per_minute, 1),
        "estimated_hours": round(len(todo) / max(calls_per_minute, 1e-9) / 60, 2),
        "limits": {
            k: config[k] for k in ("requests_per_minute", "tokens_per_minute", "requests_per_day")
        },
    }


def parse_response(text: str, allowed: set[str]) -> tuple[list[dict], Counter]:
    """Questions of one response, at most one per chunk.

    Code fences and an object wrapping the array (`{"questions": [...]}`) are tolerated.
    """
    text = FENCE.sub("", text.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    lists = [v for v in data.values() if isinstance(v, list)] if isinstance(data, dict) else []
    if len(lists) == 1:  # JSON object mode may wrap the array in an object
        text = json.dumps(lists[0])
    items, dropped = parse_questions(text, allowed)
    seen: set[str] = set()
    kept = []
    for item in items:
        if item["chunk_id"] in seen:
            dropped["second_question_same_chunk"] += 1
            continue
        seen.add(item["chunk_id"])
        kept.append(item)
    return kept, dropped


def build_pairs(
    plans: list[dict], client: GeminiClient, chunks: pd.DataFrame, config: dict
) -> tuple[list[dict], dict]:
    """Pairs from cached responses, with overlap and duplicate filtering."""
    gen = generation_config(config)
    info = chunks.set_index("chunk_id")
    dev = set(json.loads(DEV_SPLIT.read_text())["dev"])
    pairs, dropped, usage, seen = [], Counter(), Counter(), set()
    missing = 0
    for plan in plans:
        if not client.is_cached(plan["prompt"], gen):
            missing += 1
            continue
        record = client.generate(plan["prompt"], gen)
        usage.update(usage_counts(record["response"]))
        items, bad = parse_response(response_text(record["response"]), set(plan["chunk_ids"]))
        dropped.update(bad)
        dropped["no_question_for_chunk"] += len(plan["chunk_ids"]) - len(items)
        for item in items:
            overlap = word_overlap(item["question"], info.loc[item["chunk_id"], "body"])
            key = " ".join(item["question"].lower().split())
            if overlap >= config["overlap_drop"]:
                dropped["high_overlap"] += 1
            elif key in seen:
                dropped["duplicate_question"] += 1
            else:
                seen.add(key)
                pairs.append(
                    {
                        "chunk_id": item["chunk_id"],
                        "fiche_id": plan["fiche_id"],
                        "side": "dev" if plan["fiche_id"] in dev else "train",
                        "question": item["question"],
                        "word_overlap": round(overlap, 3),
                        "model": config["model"],
                        "prompt_version": config["prompt_version"],
                    }
                )
    stats = {
        "prompts": len(plans),
        "prompts_without_response": missing,
        "pairs": len(pairs),
        "pairs_by_side": dict(Counter(p["side"] for p in pairs)),
        "sheets_by_side": {
            side: len({p["fiche_id"] for p in pairs if p["side"] == side})
            for side in ("train", "dev")
        },
        "dropped": dict(dropped),
        "usage_tokens": {k: v for k, v in usage.items() if isinstance(v, int)},
    }
    return pairs, stats


def call_missing(plans: list[dict], client: GeminiClient, config: dict) -> str:
    """Query the API for uncached prompts, up to the call budget.

    Returns "done", "quota" (rate-limit errors persisted) or "unavailable" (server errors
    persisted); responses obtained before an error stay cached.
    """
    gen = generation_config(config)
    todo = [p for p in plans if not client.is_cached(p["prompt"], gen)]
    budget = min(len(todo), config["max_calls_per_run"], config["requests_per_day"])
    for n, plan in enumerate(todo[:budget], start=1):
        try:
            client.generate(plan["prompt"], gen, expected_tokens(plan, config))
        except (QuotaExhausted, ServiceUnavailable) as err:
            print(err, flush=True)
            print(f"Stopped after {n - 1} new responses", flush=True)
            return "quota" if isinstance(err, QuotaExhausted) else "unavailable"
        if n % 10 == 0 or n == budget:
            print(f"[{n}/{budget}] {plan['fiche_id']}", flush=True)
    return "done"


def call_with_resumes(
    plans: list[dict],
    client: GeminiClient,
    config: dict,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Rerun `call_missing` after a pause while the server stays unavailable.

    Stops on "done", on "quota" (no resume, the daily cap may be reached) or after
    `max_resumes` pauses of `resume_wait_minutes`.
    """
    resumes = config.get("max_resumes", 0)
    for attempt in range(resumes + 1):
        status = call_missing(plans, client, config)
        if status != "unavailable" or attempt == resumes:
            return status
        wait = config["resume_wait_minutes"]
        print(f"Server unavailable; resume {attempt + 1}/{resumes} in {wait} min", flush=True)
        sleep(wait * 60)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--call", action="store_true", help="actually call the API")
    parser.add_argument(
        "--max-calls", type=int, help="override max_calls_per_run (e.g. 1 to probe)"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_calls is not None:
        config["max_calls_per_run"] = args.max_calls
    load_env()
    chunks = pd.read_parquet(CHUNKS)
    eligible = eligible_chunks(chunks, config)
    plans = plan_prompts(
        sample_chunks(eligible, config["n_chunks"], config["seed"]), config["chunks_per_call"]
    )
    provider = config.get("provider", "gemini")
    key_name = config.get("api_key_env", "GEMINI_API_KEY")
    api_key = os.environ.get(key_name, "")
    client = GeminiClient(
        config["model"],
        api_key,
        CACHE_DIR,
        config["requests_per_minute"],
        tokens_per_minute=config["tokens_per_minute"],
        provider=provider,
        api_url=config.get("api_url"),
    )
    out = results_dir(config, args.config)
    est = {"eligible_chunks": len(eligible), "eligible_sheets": int(eligible["fiche_id"].nunique())}
    est |= estimate(plans, client, config)
    (out / "estimate.json").write_text(json.dumps(est, indent=2) + "\n")
    print(json.dumps(est, indent=2))
    if args.call:
        if not api_key:
            raise SystemExit(f"{key_name} is missing from the environment or .env")
        print(f"Call status: {call_with_resumes(plans, client, config)}", flush=True)
    pairs, stats = build_pairs(plans, client, chunks, config)
    if not pairs:
        print("No cached response yet; nothing written")
        return
    PAIRS.parent.mkdir(parents=True, exist_ok=True)
    PAIRS.write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8"
    )
    (out / "pairs_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
