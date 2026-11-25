from src.evaluation.gemini import GeminiClient


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


def response(tokens: int) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": "[]"}]}}],
        "usageMetadata": {"totalTokenCount": tokens},
    }


def test_token_pacing_waits_for_the_window_to_free_up(tmp_path):
    clock = FakeClock()
    client = GeminiClient(
        "m",
        "key",
        tmp_path,
        requests_per_minute=600.0,  # 0.1 s between calls, so tokens are the binding limit
        post=lambda url, body, key: response(600),
        sleep=clock.sleep,
        tokens_per_minute=1000,
        clock=clock,
    )
    client.generate("p1", {}, expected_tokens=600)
    assert clock.sleeps == []
    client.generate("p2", {}, expected_tokens=600)
    # 600 + 600 > 1000: wait until the first call leaves the 60 s window.
    assert clock.sleeps == [60.0]
    client.generate("p2", {}, expected_tokens=600)  # cached: no wait, no call
    assert (clock.sleeps, client.calls_made) == ([60.0], 2)


def test_no_token_pacing_by_default(tmp_path):
    clock = FakeClock()
    client = GeminiClient(
        "m",
        "key",
        tmp_path,
        600.0,
        post=lambda u, b, k: response(10**6),
        sleep=clock.sleep,
        clock=clock,
    )
    client.generate("a", {})
    client.generate("b", {})
    assert clock.sleeps == [0.1]
