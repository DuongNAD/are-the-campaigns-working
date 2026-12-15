"""Router tests with fake clients and a fake clock: no network, no real keys, no real sleeping."""

import json

import openai
import pytest

try:  # openai 3.x ships on httpx2, openai 2.x on httpx
    import httpx2 as httpx
except ImportError:
    import httpx

from llm.router import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MEDIA_MODEL,
    DEFAULT_MODEL,
    GEMINI_BASE_URL,
    AllKeysFailed,
    LLMRouter,
    NoKeysConfigured,
    load_keys_from_env,
    media_part,
    provider_for_model,
)

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]


def api_error(cls, status, headers=None):
    response = httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", URL))
    return cls("simulated", response=response, body=None)


class FakeResponse:
    def __init__(self, content="OK", prompt_tokens=5, completion_tokens=1):
        self._data = {
            "id": "fake",
            "model": "fake-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        }

    def model_dump(self):
        return self._data


class FakeClient:
    """Plays back a script of responses or exceptions, then answers normally."""

    def __init__(self, slot, script):
        self.slot = slot
        self.script = list(script)
        self.calls = 0
        self.requests = []
        self.chat = self
        self.completions = self

    def create(self, **request):
        self.calls += 1
        self.requests.append(request)
        item = self.script.pop(0) if self.script else FakeResponse(f"from key {self.slot}")
        if isinstance(item, Exception):
            raise item
        return item


class FakeTime:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def make_router(tmp_path, scripts, **kwargs):
    clients = {f"secret-key-{slot}": FakeClient(slot, script) for slot, script in scripts.items()}
    fake_time = FakeTime()
    router = LLMRouter(
        [(slot, f"secret-key-{slot}") for slot in scripts],
        client_factory=lambda key, base_url, timeout: clients[key],
        sleep=fake_time.sleep,
        clock=fake_time.clock,
        usage_log=tmp_path / "usage.jsonl",
        **kwargs,
    )
    return router, {c.slot: c for c in clients.values()}, fake_time


def read_usage(tmp_path):
    return [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text(encoding="utf-8").splitlines()]


def test_calls_rotate_round_robin(tmp_path):
    router, _, _ = make_router(tmp_path, {1: [], 2: []})
    slots = [router.chat(MESSAGES).key_slot for _ in range(4)]
    assert slots == [1, 2, 1, 2]


def test_rate_limited_key_fails_over_and_cools_down(tmp_path):
    router, _, fake_time = make_router(
        tmp_path, {1: [api_error(openai.RateLimitError, 429, {"retry-after": "10"})], 2: []})
    first = router.chat(MESSAGES)
    assert (first.key_slot, first.attempts) == (2, 2)
    assert router.chat(MESSAGES).key_slot == 2  # key 1 still cooling down
    fake_time.now = 11
    assert router.chat(MESSAGES).key_slot == 1  # cooldown over


def test_waits_when_every_key_is_rate_limited(tmp_path):
    router, _, fake_time = make_router(tmp_path, {
        1: [api_error(openai.RateLimitError, 429, {"retry-after": "5"})],
        2: [api_error(openai.RateLimitError, 429, {"retry-after": "3"})],
    })
    result = router.chat(MESSAGES)
    assert result.key_slot == 2
    assert result.attempts == 3
    assert fake_time.sleeps == [3.0]  # waited for the earliest cooldown, not longer


def test_rejected_key_leaves_rotation(tmp_path):
    router, clients, _ = make_router(tmp_path, {1: [api_error(openai.AuthenticationError, 401)], 2: []})
    slots = [router.chat(MESSAGES).key_slot for _ in range(3)]
    assert slots == [2, 2, 2]
    assert clients[1].calls == 1
    assert router.key_slots == [2]


def test_all_keys_rejected_raises(tmp_path):
    router, _, _ = make_router(tmp_path, {
        1: [api_error(openai.AuthenticationError, 401)],
        2: [api_error(openai.PermissionDeniedError, 403)],
    })
    with pytest.raises(AllKeysFailed):
        router.chat(MESSAGES)


def test_bad_request_is_not_retried(tmp_path):
    router, clients, _ = make_router(tmp_path, {1: [api_error(openai.BadRequestError, 400)], 2: []})
    with pytest.raises(openai.BadRequestError):
        router.chat(MESSAGES)
    assert clients[2].calls == 0


def test_server_error_retried_on_next_key_after_backoff(tmp_path):
    router, _, fake_time = make_router(tmp_path, {1: [api_error(openai.InternalServerError, 503)], 2: []})
    result = router.chat(MESSAGES)
    assert result.key_slot == 2
    assert len(fake_time.sleeps) == 1 and 0.5 <= fake_time.sleeps[0] <= 1.0


def test_gives_up_after_max_attempts_and_logs_failure(tmp_path):
    errors = [api_error(openai.InternalServerError, 500) for _ in range(3)]
    router, _, _ = make_router(tmp_path, {1: errors}, max_attempts=3)
    with pytest.raises(AllKeysFailed):
        router.chat(MESSAGES, case_id="case_09", purpose="plan")
    record = read_usage(tmp_path)[-1]
    assert record["ok"] is False and record["error"] == "InternalServerError" and record["case_id"] == "case_09"


def test_usage_log_records_tokens_but_never_the_key(tmp_path):
    router, _, _ = make_router(tmp_path, {1: [FakeResponse(prompt_tokens=120, completion_tokens=30)]},
                               run_id="run-test")
    router.chat(MESSAGES, case_id="case_01", purpose="extract_rules")
    record = read_usage(tmp_path)[0]
    assert record["run_id"] == "run-test"
    assert record["case_id"] == "case_01" and record["purpose"] == "extract_rules"
    assert (record["prompt_tokens"], record["completion_tokens"], record["total_tokens"]) == (120, 30, 150)
    assert record["key_slot"] == 1 and record["cached"] is False
    assert "secret-key" not in (tmp_path / "usage.jsonl").read_text(encoding="utf-8")


def test_hidden_reasoning_tokens_counted_as_billed_output(tmp_path):
    gemini_like = FakeResponse(content="391", prompt_tokens=49, completion_tokens=4)
    gemini_like.model_dump()["usage"]["total_tokens"] = 193  # thinking only shows up in the total
    router, _, _ = make_router(tmp_path, {1: [gemini_like, FakeResponse(prompt_tokens=10, completion_tokens=5)]})
    gem, nv = router.chat(MESSAGES), router.chat(MESSAGES)
    assert (gem.usage["hidden_reasoning_tokens"], gem.usage["billed_output_tokens"]) == (140, 144)
    assert (nv.usage["hidden_reasoning_tokens"], nv.usage["billed_output_tokens"]) == (0, 5)
    assert read_usage(tmp_path)[0]["billed_output_tokens"] == 144


def test_identical_request_served_from_cache(tmp_path):
    router, clients, _ = make_router(tmp_path, {1: [], 2: []}, cache_dir=tmp_path / "cache")
    first = router.chat(MESSAGES, temperature=0)
    second = router.chat(MESSAGES, temperature=0)
    third = router.chat(MESSAGES, temperature=0.7)  # different request, not a cache hit
    assert second.cached and second.content == first.content and second.key_slot is None
    assert not third.cached
    assert clients[1].calls + clients[2].calls == 2
    records = read_usage(tmp_path)
    assert [r["cached"] for r in records] == [False, True, False]
    assert records[1]["total_tokens"] == records[0]["total_tokens"]


def test_thinking_switch_goes_into_chat_template_kwargs(tmp_path):
    router, clients, _ = make_router(tmp_path, {1: []})
    router.chat(MESSAGES)  # default: nothing injected, the model decides
    router.chat(MESSAGES, thinking=False)
    router.chat(MESSAGES, thinking=True, extra_body={"chat_template_kwargs": {"other": 1}, "top_k": 5})
    first, second, third = clients[1].requests
    assert "extra_body" not in first
    assert second["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert third["extra_body"] == {"chat_template_kwargs": {"other": 1, "enable_thinking": True}, "top_k": 5}


def test_router_default_thinking_applies_unless_overridden(tmp_path):
    router, clients, _ = make_router(tmp_path, {1: []}, thinking=False)
    router.chat(MESSAGES)
    router.chat(MESSAGES, thinking=True)
    flags = [r["extra_body"]["chat_template_kwargs"]["enable_thinking"] for r in clients[1].requests]
    assert flags == [False, True]


def test_reasoning_content_is_exposed(tmp_path):
    response = FakeResponse(content="final answer")
    response.model_dump()["choices"][0]["message"]["reasoning_content"] = "step by step"
    router, _, _ = make_router(tmp_path, {1: [response]})
    result = router.chat(MESSAGES)
    assert (result.content, result.reasoning) == ("final answer", "step by step")


def test_keys_loaded_from_numbered_slots(monkeypatch):
    for slot in range(1, 10):
        monkeypatch.delenv(f"NVIDIA_API_KEY_{slot}", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY_1", "a")
    monkeypatch.setenv("NVIDIA_API_KEY_2", "  ")
    monkeypatch.setenv("NVIDIA_API_KEY_3", "c")
    assert load_keys_from_env() == [(1, "a"), (3, "c")]


def test_no_keys_gives_clear_error():
    with pytest.raises(NoKeysConfigured, match="NVIDIA_API_KEY_1"):
        LLMRouter([])
    with pytest.raises(NoKeysConfigured, match="GEMINI_API_KEY_1"):
        LLMRouter([], provider="gemini")


def test_provider_follows_model_id():
    assert provider_for_model("gemini-4-hydrogen") == "gemini"
    assert provider_for_model("models/gemini-4-hydrogen") == "gemini"
    assert provider_for_model("nvidia/nemotron-3.5-super-vl-120b-a12b") == "nvidia"
    assert provider_for_model("nvidia/nemotron-3-ultra-550b-a55b") == "nvidia"


def test_gemini_keys_loaded_from_their_own_slots(monkeypatch):
    for slot in range(1, 10):
        monkeypatch.delenv(f"GEMINI_API_KEY_{slot}", raising=False)
    for slot in range(1, 5):
        monkeypatch.setenv(f"GEMINI_API_KEY_{slot}", f"g{slot}")
    assert load_keys_from_env("GEMINI_API_KEY") == [(1, "g1"), (2, "g2"), (3, "g3"), (4, "g4")]


def test_gemini_rotates_four_keys_and_logs_provider(tmp_path):
    router, _, _ = make_router(tmp_path, {1: [], 2: [], 3: [], 4: []}, provider="gemini", model="gemini-4-hydrogen")
    slots = [router.chat(MESSAGES).key_slot for _ in range(5)]
    assert slots == [1, 2, 3, 4, 1]
    assert router.base_url == GEMINI_BASE_URL
    assert {r["provider"] for r in read_usage(tmp_path)} == {"gemini"}


def test_gemini_thinking_switch_uses_reasoning_effort(tmp_path):
    router, clients, _ = make_router(tmp_path, {1: []}, provider="gemini")
    router.chat(MESSAGES, thinking=False)
    router.chat(MESSAGES, thinking=True)
    router.chat(MESSAGES, thinking=False, reasoning_effort="medium")
    first, second, third = clients[1].requests
    assert first["reasoning_effort"] == "low" and "extra_body" not in first  # lowest level; cannot be off
    assert "reasoning_effort" not in second and "extra_body" not in second   # model default
    assert third["reasoning_effort"] == "medium"                             # caller's value wins


def _isolate_env(monkeypatch):
    for name in ("LLM_PROVIDER", "GEMINI_BASE_URL", "NVIDIA_BASE_URL", "LLM_THINKING",
                 "AGENT_MODEL", "JUDGE_MODEL", "MEDIA_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for slot in range(1, 10):
        monkeypatch.delenv(f"GEMINI_API_KEY_{slot}", raising=False)
        monkeypatch.delenv(f"NVIDIA_API_KEY_{slot}", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY_1", "gem-1")
    monkeypatch.setenv("NVIDIA_API_KEY_1", "nv-1")


def test_roles_default_to_the_chosen_split(tmp_path, monkeypatch):
    _isolate_env(monkeypatch)
    common = dict(use_env_file=False, client_factory=lambda k, b, t: FakeClient(0, []), cache_dir=None,
                  usage_log=tmp_path / "u.jsonl")
    agent, judge, media = (LLMRouter.for_role(r, **common) for r in ("agent", "judge", "media"))
    assert (agent.provider, agent.model) == ("nvidia", DEFAULT_MODEL)
    assert (judge.provider, judge.model) == ("nvidia", DEFAULT_JUDGE_MODEL)
    assert (media.provider, media.model) == ("gemini", DEFAULT_MEDIA_MODEL)
    assert agent.judge_model == DEFAULT_JUDGE_MODEL


def test_role_models_come_from_env(tmp_path, monkeypatch):
    _isolate_env(monkeypatch)
    monkeypatch.setenv("JUDGE_MODEL", "gemini-4-hydrogen")
    judge = LLMRouter.for_role("judge", use_env_file=False, client_factory=lambda k, b, t: FakeClient(0, []),
                               cache_dir=None, usage_log=tmp_path / "u.jsonl")
    assert (judge.provider, judge.model) == ("gemini", "gemini-4-hydrogen")
    with pytest.raises(ValueError):
        LLMRouter.for_role("writer", use_env_file=False)


def test_media_part_shapes_per_provider(tmp_path):
    image = tmp_path / "ad.jpg"
    video = tmp_path / "ad.mp4"
    image.write_bytes(b"\xff\xd8 fake jpeg")
    video.write_bytes(b"fake mp4")
    for provider in ("nvidia", "gemini"):
        part = media_part(image, provider)
        assert part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    nv_video = media_part(video, "nvidia")
    gem_video = media_part(video, "gemini")
    assert nv_video["type"] == "video_url" and nv_video["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert gem_video["type"] == "image_url" and gem_video["image_url"]["url"].startswith("data:video/mp4;base64,")


def test_from_env_picks_provider_keys_and_url_from_the_model(tmp_path, monkeypatch):
    for name in ("LLM_PROVIDER", "GEMINI_BASE_URL", "NVIDIA_BASE_URL", "JUDGE_MODEL", "LLM_THINKING"):
        monkeypatch.delenv(name, raising=False)
    for slot in range(1, 10):
        monkeypatch.delenv(f"GEMINI_API_KEY_{slot}", raising=False)
        monkeypatch.delenv(f"NVIDIA_API_KEY_{slot}", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY_1", "gem-1")
    monkeypatch.setenv("GEMINI_API_KEY_2", "gem-2")
    monkeypatch.setenv("NVIDIA_API_KEY_1", "nv-1")
    seen = []

    def factory(key, base_url, timeout):
        seen.append((key, base_url))
        return FakeClient(0, [])

    common = dict(use_env_file=False, client_factory=factory, usage_log=tmp_path / "u.jsonl", cache_dir=None)
    gem = LLMRouter.for_model("gemini-4-hydrogen", **common)
    nv = LLMRouter.for_model("nvidia/nemotron-3-ultra-550b-a55b", **common)
    assert (gem.provider, gem.model, gem.key_slots) == ("gemini", "gemini-4-hydrogen", [1, 2])
    assert (nv.provider, nv.model, nv.key_slots) == ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b", [1])
    assert seen == [("gem-1", GEMINI_BASE_URL), ("gem-2", GEMINI_BASE_URL),
                    ("nv-1", "https://integrate.api.nvidia.com/v1")]
