import json

import pandas as pd

from src.evaluation.gemini import GeminiClient, ServiceUnavailable, response_text
from src.training.generate_pairs import (
    build_pairs,
    call_with_resumes,
    generation_config,
    parse_response,
    plan_prompts,
    sample_chunks,
)

CONFIG = {
    "model": "m",
    "seed": 0,
    "temperature": 0.7,
    "overlap_drop": 0.7,
    "prompt_version": "v1",
}


def chunks_frame(spec: dict[str, int]) -> pd.DataFrame:
    rows = [
        {
            "chunk_id": f"{f}-{i:03d}",
            "fiche_id": f,
            "title": f"Titre {f}",
            "text": f"texte {f} {i}",
            "body": f"corps {f} {i}",
        }
        for f, n in spec.items()
        for i in range(n)
    ]
    return pd.DataFrame(rows)


def test_sample_covers_every_sheet_then_fills_at_random():
    eligible = chunks_frame({"F1": 6, "F2": 1, "F3": 3})
    sampled = sample_chunks(eligible, 5, seed=0)
    assert len(sampled) == 5 and set(sampled["fiche_id"]) == {"F1", "F2", "F3"}
    assert sampled.equals(sample_chunks(eligible, 5, seed=0))
    assert set(sample_chunks(eligible, 2, seed=0)["fiche_id"]) < {"F1", "F2", "F3"}


def test_plan_groups_chunks_of_one_sheet_per_call():
    plans = plan_prompts(chunks_frame({"F1": 7, "F2": 2}), per_call=5)
    assert [(p["fiche_id"], len(p["chunk_ids"])) for p in plans] == [
        ("F1", 5),
        ("F1", 2),
        ("F2", 2),
    ]
    assert "[F1-000] texte F1 0" in plans[0]["prompt"] and "Titre F1" in plans[0]["prompt"]


def test_parse_response_strips_fences_and_keeps_one_question_per_chunk():
    items = [{"chunk_id": "F1-000", "question": "A ?"}, {"chunk_id": "F1-000", "question": "B ?"}]
    text = f"```json\n{json.dumps(items)}\n```"
    items, dropped = parse_response(text, {"F1-000"})
    assert [i["question"] for i in items] == ["A ?"]
    assert dropped["second_question_same_chunk"] == 1


def test_build_pairs_drops_overlap_and_duplicates_and_marks_dev(tmp_path, monkeypatch):
    chunks = chunks_frame({"F1": 3})
    chunks.loc[0, "body"] = "délai préavis locataire logement"
    dev_file = tmp_path / "dev.json"
    dev_file.write_text(json.dumps({"dev": ["F1"]}))
    monkeypatch.setattr("src.training.generate_pairs.DEV_SPLIT", dev_file)
    answer = [
        {"chunk_id": "F1-000", "question": "Le délai de préavis du locataire ?"},
        {"chunk_id": "F1-001", "question": "Combien de temps avant de partir ?"},
        {"chunk_id": "F1-002", "question": "combien de temps  avant de partir ?"},
    ]
    response = {"candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}}]}
    client = GeminiClient(
        "m", "k", tmp_path, 60.0, post=lambda u, b, k: response, sleep=lambda s: None
    )
    plans = plan_prompts(chunks, per_call=5)
    client.generate(plans[0]["prompt"], generation_config(CONFIG))
    pairs, stats = build_pairs(plans, client, chunks, CONFIG)
    assert [p["chunk_id"] for p in pairs] == ["F1-001"]
    assert pairs[0]["side"] == "dev"
    assert stats["dropped"]["high_overlap"] == 1 and stats["dropped"]["duplicate_question"] == 1


def test_generation_config_sets_thinking_level_only_when_given():
    assert "thinkingConfig" not in generation_config(CONFIG)
    gen = generation_config({**CONFIG, "thinking_level": "minimal"})
    assert gen["thinkingConfig"] == {"thinkingLevel": "minimal"}


class FlakyClient:
    """Fails with a server error on the first `failures` calls, then answers."""

    def __init__(self, failures: int):
        self.failures, self.cache = failures, set()

    def is_cached(self, prompt, gen):
        return prompt in self.cache

    def generate(self, prompt, gen, expected=0):
        if self.failures:
            self.failures -= 1
            raise ServiceUnavailable("503")
        self.cache.add(prompt)


RESUME_CONFIG = {
    **CONFIG,
    "max_calls_per_run": 10,
    "requests_per_day": 10,
    "chars_per_token": 4.0,
    "output_tokens_per_question": 50,
    "resume_wait_minutes": 15,
}


def test_call_with_resumes_waits_then_finishes():
    plans = plan_prompts(chunks_frame({"F1": 2, "F2": 2}), per_call=5)
    client, waits = FlakyClient(failures=2), []
    status = call_with_resumes(plans, client, {**RESUME_CONFIG, "max_resumes": 3}, waits.append)
    assert status == "done" and waits == [900, 900] and len(client.cache) == 2


def test_call_with_resumes_gives_up_after_max_resumes():
    plans = plan_prompts(chunks_frame({"F1": 2}), per_call=5)
    client, waits = FlakyClient(failures=5), []
    status = call_with_resumes(plans, client, {**RESUME_CONFIG, "max_resumes": 2}, waits.append)
    assert status == "unavailable" and waits == [900, 900] and not client.cache


def test_chat_generation_config_and_wrapped_array():
    gen = generation_config({**CONFIG, "provider": "chat", "thinking_level": "minimal"})
    assert gen == {
        "temperature": 0.7,
        "seed": 0,
        "response_format": {"type": "json_object"},
    }
    text = json.dumps({"questions": [{"chunk_id": "F1-000", "question": "A ?"}]})
    items, _ = parse_response(text, {"F1-000"})
    assert [i["question"] for i in items] == ["A ?"]


def test_chat_client_sends_chat_body_and_reads_choice(tmp_path):
    sent = []

    def post(url, body, key):
        sent.append((url, body))
        return {
            "choices": [{"message": {"content": '[{"chunk_id": "F1-000", "question": "B ?"}]'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    client = GeminiClient(
        "vendor/model-x",
        "k",
        tmp_path,
        60.0,
        post=post,
        sleep=lambda s: None,
        provider="chat",
        api_url="https://example.test/v1/chat/completions",
    )
    record = client.generate("prompt", {"temperature": 0.7})
    url, body = sent[0]
    assert url == "https://example.test/v1/chat/completions"
    assert body["model"] == "vendor/model-x" and body["messages"][0]["content"] == "prompt"
    assert body["temperature"] == 0.7
    assert response_text(record["response"]).startswith("[")
    assert client.token_window[-1][1] == 15
