"""LLM API calls with a disk cache, request pacing and backoff on rate-limit errors.

Two request formats: the Gemini API (`provider="gemini"`) and OpenAI-compatible chat
completions (`provider="chat"`, with the endpoint given as `api_url`).

Every response is stored under the hash of (model, prompt, generation config), so a call is
never paid twice in quota and a stopped run resumes where it left off. Calls are paced on
requests per minute and, optionally, on tokens per minute over a sliding 60 s window.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRY_STATUS = {429, 500, 503}

PostFn = Callable[[str, dict, str], dict]


class QuotaExhausted(RuntimeError):
    """Raised when rate-limit errors persist after every retry."""


class ServiceUnavailable(RuntimeError):
    """Raised when server or network errors persist after every retry; a later run resumes."""


def error_detail(err: urllib.error.HTTPError) -> str:
    """First characters of the error body, which says why the call failed."""
    try:
        return " ".join(err.read().decode("utf-8", "replace").split())[:300]
    except Exception:  # the body is a diagnostic only
        return ""


def cache_key(model: str, prompt: str, generation_config: dict) -> str:
    """Stable hash of everything that determines the response."""
    payload = json.dumps([model, prompt, generation_config], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def http_post(url: str, body: dict, api_key: str) -> dict:
    """POST a JSON body and return the decoded JSON response."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def bearer_post(url: str, body: dict, api_key: str) -> dict:
    """POST a JSON body with a bearer token (chat APIs) and return the decoded JSON response."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def request_body(provider: str, model: str, prompt: str, generation_config: dict) -> dict:
    """Request body of one single-turn prompt, in the format of the provider."""
    if provider == "chat":
        return {"model": model, "messages": [{"role": "user", "content": prompt}]} | (
            generation_config
        )
    return {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": generation_config}


def usage_counts(response: dict) -> dict:
    """Token counts reported by the provider (`usageMetadata` for Gemini, `usage` for chat APIs)."""
    return response.get("usageMetadata") or response.get("usage") or {}


def total_tokens(response: dict) -> int | None:
    usage = usage_counts(response)
    return usage.get("totalTokenCount", usage.get("total_tokens"))


def response_text(response: dict) -> str:
    """Answer text of the first candidate or choice, without the model's thinking parts."""
    if "choices" in response:
        content = response["choices"][0]["message"]["content"]
        if isinstance(content, str):
            return content
        return "".join(c.get("text", "") for c in content if c.get("type") == "text")
    parts = response["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


class GeminiClient:
    """Cached, paced client. `post` is injectable so that tests never touch the network."""

    def __init__(
        self,
        model: str,
        api_key: str,
        cache_dir: Path,
        requests_per_minute: float,
        max_retries: int = 5,
        backoff_seconds: float = 20.0,
        post: PostFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
        tokens_per_minute: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        provider: str = "gemini",
        api_url: str | None = None,
    ) -> None:
        if provider not in ("gemini", "chat"):
            raise ValueError(f"unknown provider {provider!r}")
        if provider == "chat" and not api_url:
            raise ValueError("a chat provider needs api_url")
        self.api_url = api_url or API_URL.format(model=model)
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.min_interval = 60.0 / requests_per_minute
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.post = post or (bearer_post if provider == "chat" else http_post)
        self.sleep = sleep
        self.tokens_per_minute = tokens_per_minute
        self.clock = clock
        self.token_window: deque[tuple[float, int]] = deque()
        self.last_call = float("-inf")
        self.calls_made = 0

    def cache_path(self, prompt: str, generation_config: dict) -> Path:
        return self.cache_dir / f"{cache_key(self.model, prompt, generation_config)}.json"

    def is_cached(self, prompt: str, generation_config: dict) -> bool:
        return self.cache_path(prompt, generation_config).exists()

    def generate(self, prompt: str, generation_config: dict, expected_tokens: int = 0) -> dict:
        """Return the cached response, or call the API (paced, with retries) and cache it.

        `expected_tokens` (input plus output) is only used for token pacing.
        """
        path = self.cache_path(prompt, generation_config)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        body = request_body(self.provider, self.model, prompt, generation_config)
        self._wait_for_tokens(expected_tokens)
        response = self._post_with_retries(body)
        used = total_tokens(response) or expected_tokens
        self.token_window.append((self.clock(), int(used)))
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"model": self.model, "prompt": prompt, "response": response}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return record

    def _wait_for_tokens(self, expected: int) -> None:
        """Sleep until the tokens used in the last 60 s leave room for `expected` more."""
        if self.tokens_per_minute is None:
            return
        while True:
            now = self.clock()
            while self.token_window and self.token_window[0][0] <= now - 60.0:
                self.token_window.popleft()
            used = sum(t for _, t in self.token_window)
            if not self.token_window or used + expected <= self.tokens_per_minute:
                return
            self.sleep(self.token_window[0][0] + 60.0 - now)

    def _post_with_retries(self, body: dict) -> dict:
        url = self.api_url
        for attempt in range(self.max_retries + 1):
            wait = self.last_call + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
            self.last_call = self.clock()
            self.calls_made += 1
            try:
                return self.post(url, body, self.api_key)
            except urllib.error.HTTPError as err:
                detail = error_detail(err)
                if err.code not in RETRY_STATUS:
                    raise RuntimeError(f"HTTP {err.code}: {detail}") from err
                if attempt == self.max_retries:
                    if err.code == 429:
                        raise QuotaExhausted(f"rate limit still hit: {detail}") from err
                    raise ServiceUnavailable(f"HTTP {err.code} after retries: {detail}") from err
                delay = self.backoff_seconds * 2**attempt
                print(f"HTTP {err.code}, retrying in {delay:.0f} s: {detail}", flush=True)
                self.sleep(delay)
            except (OSError, http.client.HTTPException) as err:
                # dropped connections and timeouts: same handling as a server error
                if attempt == self.max_retries:
                    raise ServiceUnavailable(f"network error after retries: {err!r}") from err
                delay = self.backoff_seconds * 2**attempt
                print(f"Network error, retrying in {delay:.0f} s: {err!r}", flush=True)
                self.sleep(delay)
        raise AssertionError("unreachable")
