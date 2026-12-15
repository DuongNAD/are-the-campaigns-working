"""Route chat-completion calls across several NVIDIA API keys.

Every model call in the project goes through LLMRouter so that:

- calls rotate across keys (round-robin) and fail over to the next key when one
  is rate limited (HTTP 429); a rate-limited key cools down before it is reused,
- a key rejected with 401/403 is taken out of rotation for the rest of the run,
- timeouts, connection errors and 5xx responses are retried with exponential
  backoff and jitter; 400-type errors are raised at once, since resending the
  same request cannot fix them,
- each call appends one JSON line to a usage log (run id, case id, purpose,
  model, key slot, tokens, latency, cache hit), which the usage report is built from,
- identical requests can be answered from a local disk cache, so reruns are
  cheap and repeat the same answers.

Key values are never logged or printed. Only the slot number (1, 2, ...) is.

Providers: NVIDIA (NVIDIA_API_KEY_n) and Google Gemini (GEMINI_API_KEY_n), both through
their OpenAI-compatible endpoints. The provider follows the model ID: gemini-* goes to
Gemini, everything else to NVIDIA. One router serves one provider; use
LLMRouter.for_model(model) to get the router for any model.

Quick check of every key (run from the repository root):
    .venv\\Scripts\\python code\\llm\\router.py --ping
    .venv\\Scripts\\python code\\llm\\router.py --ping --model gemini-4-hydrogen
    .venv\\Scripts\\python code\\llm\\router.py --ping --image dataset\\media\\<brand>\\<file>.jpg
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import openai
from dotenv import find_dotenv, load_dotenv

CODE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"  # text, tool calls and image input
DEFAULT_JUDGE_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_MEDIA_MODEL = "gemini-4-hydrogen"
MAX_KEY_SLOTS = 9
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi"}

# Model roles chosen by the participant on 2026-12-12 (see docs/chon-model.md):
# agent = the per-request loop, judge = tier-3 evaluator, media = one-off image/video analysis.
ROLE_MODELS = {
    "agent": ("AGENT_MODEL", DEFAULT_MODEL),
    "judge": ("JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
    "media": ("MEDIA_MODEL", DEFAULT_MEDIA_MODEL),
}


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    key_prefix: str  # keys are read from <prefix>_1 .. <prefix>_9
    base_url_env: str
    default_base_url: str
    # How the thinking switch is sent:
    # "chat_template_kwargs": extra_body.chat_template_kwargs.enable_thinking (Nemotron on NVIDIA)
    # "reasoning_effort": OpenAI-style reasoning_effort; Gemini 3/4 cannot switch reasoning off,
    #                     so thinking=False asks for the lowest level ("low").
    thinking_style: str


PROVIDERS = {
    "nvidia": ProviderSpec("nvidia", "NVIDIA_API_KEY", "NVIDIA_BASE_URL", DEFAULT_BASE_URL, "chat_template_kwargs"),
    "gemini": ProviderSpec("gemini", "GEMINI_API_KEY", "GEMINI_BASE_URL", GEMINI_BASE_URL, "reasoning_effort"),
}


def provider_for_model(model: str) -> str:
    """Provider that serves a model ID: Gemini IDs start with 'gemini', everything else is NVIDIA."""
    return "gemini" if model.lower().removeprefix("models/").startswith("gemini") else "nvidia"


class NoKeysConfigured(RuntimeError):
    """No API key was found in the environment or the .env file."""


class AllKeysFailed(RuntimeError):
    """Every attempt failed, or every key was rejected."""


@dataclass
class LLMResult:
    content: str | None
    reasoning: str | None  # the model's separate reasoning text (reasoning_content), when it returns one
    message: dict[str, Any]
    usage: dict[str, int]
    model: str
    key_slot: int | None  # None when the answer came from the cache
    cached: bool
    attempts: int
    latency_ms: int
    raw: dict[str, Any]


@dataclass
class _KeyState:
    slot: int
    client: Any
    cooldown_until: float = 0.0
    rate_limit_streak: int = 0
    disabled_reason: str | None = None


def load_keys_from_env(prefix: str = "NVIDIA_API_KEY") -> list[tuple[int, str]]:
    """Return (slot, key) pairs for <prefix>_1..9 that are set and non-empty.

    A plain <prefix> (for example NVIDIA_API_KEY) is accepted as slot 1 when no numbered key is set.
    """
    keys = []
    for slot in range(1, MAX_KEY_SLOTS + 1):
        value = os.getenv(f"{prefix}_{slot}", "").strip()
        if value:
            keys.append((slot, value))
    if not keys and os.getenv(prefix, "").strip():
        keys.append((1, os.environ[prefix].strip()))
    return keys


def load_env() -> None:
    """Load the nearest .env, searching upward from the working directory.

    Variables already set in the environment win over the file.
    """
    load_dotenv(find_dotenv(usecwd=True), override=False)


def image_part(path: str | Path) -> dict[str, Any]:
    """Build an OpenAI-style image content part from a local file (base64 data URL)."""
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def media_part(path: str | Path, provider: str = "nvidia") -> dict[str, Any]:
    """Content part for a local image or video, in the shape each provider accepts.

    Images: an image_url data URL for both providers.
    Videos: NVIDIA (Nemotron Super VL) takes a video_url part. Gemini's OpenAI-compatible
    endpoint rejects video_url (HTTP 400) but accepts a video/mp4 data URL inside an
    image_url part. Found by testing on 2026-12-12; Google does not document it.
    """
    path = Path(path)
    is_video = path.suffix.lower() in VIDEO_SUFFIXES
    mime = mimetypes.guess_type(path.name)[0] or ("video/mp4" if is_video else "image/jpeg")
    url = f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
    if is_video and provider != "gemini":
        return {"type": "video_url", "video_url": {"url": url}}
    return {"type": "image_url", "image_url": {"url": url}}


def _openai_client_factory(api_key: str, base_url: str, timeout: float) -> Any:
    # max_retries=0: the router owns retries, so failover can switch keys.
    return openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)


def _retry_after_seconds(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    if response is None:
        return None
    try:
        value = response.headers.get("retry-after")
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


class LLMRouter:
    def __init__(
        self,
        keys: list[tuple[int, str]],
        *,
        provider: str = "nvidia",
        base_url: str | None = None,
        model: str = DEFAULT_MODEL,
        judge_model: str | None = None,
        timeout: float = 120.0,
        max_attempts: int = 8,
        max_cooldown: float = 60.0,
        usage_log: Path | None = None,
        cache_dir: Path | None = None,
        run_id: str | None = None,
        thinking: bool | None = None,
        client_factory: Callable[[str, str, float], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        spec = PROVIDERS.get(provider)
        if not keys:
            prefix = spec.key_prefix if spec else "API_KEY"
            raise NoKeysConfigured(
                f"No {provider} API key found. Fill {prefix}_1 (more slots: {prefix}_2, ...) "
                "in the .env file at the repository root."
            )
        base_url = base_url or (spec.default_base_url if spec else DEFAULT_BASE_URL)
        factory = client_factory or _openai_client_factory
        self._keys = [_KeyState(slot, factory(key, base_url, timeout)) for slot, key in keys]
        self.base_url = base_url
        self.provider = provider or (urlparse(base_url).hostname or base_url)
        self.thinking_style = spec.thinking_style if spec else "chat_template_kwargs"
        self.model = model
        self.judge_model = judge_model or model
        self.max_attempts = max_attempts
        self.max_cooldown = max_cooldown
        self.usage_log = Path(usage_log) if usage_log else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.run_id = run_id or datetime.now().strftime("%Y%m%dT%H%M%S")
        self.thinking = thinking
        self._sleep = sleep
        self._clock = clock
        self._rng = random.Random()
        self._next = 0
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()

    @classmethod
    def from_env(cls, provider: str | None = None, *, use_env_file: bool = True, **overrides: Any) -> "LLMRouter":
        """Build a router from .env / environment variables.

        The provider is taken from the argument, else LLM_PROVIDER, else inferred from the
        model ID (gemini-* goes to Gemini, the rest to NVIDIA). Keys and base URL then come
        from that provider's variables: NVIDIA_API_KEY_1..9 + NVIDIA_BASE_URL, or
        GEMINI_API_KEY_1..9 + GEMINI_BASE_URL.
        Also read: AGENT_MODEL, JUDGE_MODEL, LLM_TIMEOUT, LLM_MAX_ATTEMPTS, LLM_USAGE_LOG,
        LLM_CACHE (0 turns the cache off), LLM_RUN_ID, LLM_THINKING (on/off; unset keeps
        the model's default).
        """
        if use_env_file:
            load_env()
        model = overrides.pop("model", None) or os.getenv("AGENT_MODEL") or DEFAULT_MODEL
        provider = provider or os.getenv("LLM_PROVIDER") or provider_for_model(model)
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}; known: {sorted(PROVIDERS)}")
        spec = PROVIDERS[provider]
        thinking_env = (os.getenv("LLM_THINKING") or "").strip().lower()
        thinking = {"1": True, "on": True, "true": True, "0": False, "off": False, "false": False}.get(thinking_env)
        settings: dict[str, Any] = {
            "provider": provider,
            "base_url": os.getenv(spec.base_url_env) or spec.default_base_url,
            "model": model,
            "judge_model": os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL,
            "timeout": float(os.getenv("LLM_TIMEOUT") or 120),
            "max_attempts": int(os.getenv("LLM_MAX_ATTEMPTS") or 8),
            "usage_log": Path(os.getenv("LLM_USAGE_LOG") or CODE_DIR / "runs" / "usage.jsonl"),
            "cache_dir": None if os.getenv("LLM_CACHE", "1") == "0" else CODE_DIR / ".cache" / "llm",
            "run_id": os.getenv("LLM_RUN_ID") or None,
            "thinking": thinking,
        }
        settings.update(overrides)
        return cls(load_keys_from_env(spec.key_prefix), **settings)

    @classmethod
    def for_model(cls, model: str, **overrides: Any) -> "LLMRouter":
        """Router for the provider that serves `model`, with `model` as its default.

        Example: judge = LLMRouter.for_model(agent_router.judge_model)
        """
        return cls.from_env(provider_for_model(model), model=model, **overrides)

    @classmethod
    def for_role(cls, role: str, *, use_env_file: bool = True, **overrides: Any) -> "LLMRouter":
        """Router for a model role: "agent" (AGENT_MODEL), "judge" (JUDGE_MODEL) or
        "media" (MEDIA_MODEL), each falling back to the default chosen for that role."""
        if role not in ROLE_MODELS:
            raise ValueError(f"Unknown role {role!r}; known: {sorted(ROLE_MODELS)}")
        if use_env_file:
            load_env()
        env_name, default = ROLE_MODELS[role]
        return cls.for_model(os.getenv(env_name) or default, use_env_file=False, **overrides)

    def media_part(self, path: str | Path) -> dict[str, Any]:
        """Image or video content part in the shape this router's provider accepts."""
        return media_part(path, self.provider)

    @property
    def key_slots(self) -> list[int]:
        return [k.slot for k in self._keys if k.disabled_reason is None]

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        purpose: str = "",
        case_id: str | None = None,
        use_cache: bool = True,
        thinking: bool | None = None,
        **params: Any,
    ) -> LLMResult:
        """Send one chat-completion request. Extra params (temperature, tools,
        response_format, max_tokens, extra_body, ...) are passed to the API unchanged.

        thinking=False / True switches the model's separate reasoning off or on.
        NVIDIA (Nemotron): sent as chat_template_kwargs.enable_thinking; a system prompt
        such as /no_think does not work. Gemini 3/4: reasoning cannot be switched off, so
        thinking=False sends reasoning_effort="low" (the lowest level) and thinking=True
        leaves the model's default. A reasoning_effort passed by the caller always wins.
        None uses the router default, then the model's.
        Reasoning tokens count toward max_tokens (and toward Gemini's billed output), so a
        small max_tokens with thinking on can end with finish_reason "length" and no content.
        """
        model = model or self.model
        thinking = self.thinking if thinking is None else thinking
        if thinking is not None and self.thinking_style == "chat_template_kwargs":
            extra_body = dict(params.pop("extra_body", None) or {})
            template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
            template_kwargs.setdefault("enable_thinking", thinking)
            extra_body["chat_template_kwargs"] = template_kwargs
            params["extra_body"] = extra_body
        elif thinking is False and self.thinking_style == "reasoning_effort":
            params.setdefault("reasoning_effort", "low")
        request = {"model": model, "messages": messages, **params}

        cache_path = self._cache_path(request) if (use_cache and self.cache_dir) else None
        if cache_path is not None and cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            result = self._to_result(raw, model, key_slot=None, cached=True, attempts=0, latency_ms=0)
            self._log_usage(result, purpose, case_id)
            return result

        started = self._clock()
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            key = self._acquire_key(last_error)
            try:
                response = key.client.chat.completions.create(**request)
            except openai.RateLimitError as error:
                last_error = error
                self._cool_down(key, _retry_after_seconds(error))
                continue
            except (openai.AuthenticationError, openai.PermissionDeniedError) as error:
                last_error = error
                self._disable(key, f"{type(error).__name__} (HTTP {error.status_code})")
                continue
            except (openai.APIConnectionError, openai.InternalServerError) as error:
                # APITimeoutError is a subclass of APIConnectionError.
                last_error = error
                self._sleep(self._backoff(attempt))
                continue
            # Anything else (BadRequestError, NotFoundError, ...) propagates: resending will not help.

            latency_ms = int((self._clock() - started) * 1000)
            raw = response.model_dump()
            self._mark_ok(key)
            result = self._to_result(raw, model, key.slot, cached=False, attempts=attempt, latency_ms=latency_ms)
            if cache_path is not None:
                self._write_cache(cache_path, raw)
            self._log_usage(result, purpose, case_id)
            return result

        self._log_failure(model, purpose, case_id, self.max_attempts, last_error)
        raise AllKeysFailed(f"LLM call failed after {self.max_attempts} attempts: {last_error!r}") from last_error

    # --- key rotation -------------------------------------------------------

    def _acquire_key(self, last_error: Exception | None) -> _KeyState:
        """Next usable key in round-robin order; waits if every key is cooling down."""
        while True:
            with self._lock:
                active = [k for k in self._keys if k.disabled_reason is None]
                if not active:
                    reasons = ", ".join(f"key {k.slot}: {k.disabled_reason}" for k in self._keys)
                    raise AllKeysFailed(f"Every API key was rejected ({reasons}).") from last_error
                now = self._clock()
                count = len(self._keys)
                for offset in range(count):
                    index = (self._next + offset) % count
                    key = self._keys[index]
                    if key.disabled_reason is None and key.cooldown_until <= now:
                        self._next = (index + 1) % count
                        return key
                wait = min(k.cooldown_until for k in active) - now
            self._sleep(max(wait, 0.05))

    def _cool_down(self, key: _KeyState, retry_after: float | None) -> None:
        with self._lock:
            key.rate_limit_streak += 1
            delay = retry_after if retry_after is not None else 2.0 ** key.rate_limit_streak
            key.cooldown_until = self._clock() + min(delay, self.max_cooldown)

    def _disable(self, key: _KeyState, reason: str) -> None:
        with self._lock:
            key.disabled_reason = reason

    def _mark_ok(self, key: _KeyState) -> None:
        with self._lock:
            key.rate_limit_streak = 0

    def _backoff(self, attempt: int) -> float:
        base = min(30.0, 2.0 ** (attempt - 1))
        return base * (0.5 + self._rng.random() / 2)

    # --- results, cache, usage log -------------------------------------------

    @staticmethod
    def _to_result(raw: dict[str, Any], model: str, key_slot: int | None, *, cached: bool,
                   attempts: int, latency_ms: int) -> LLMResult:
        choices = raw.get("choices") or [{}]
        message = choices[0].get("message") or {}
        usage = raw.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or 0)
        # Gemini's OpenAI-compatible endpoint leaves thinking tokens out of completion_tokens
        # and only counts them in total_tokens, yet bills them as output. NVIDIA already
        # includes reasoning in completion_tokens, so the gap is 0 there.
        hidden_reasoning = max(0, total - prompt - completion)
        return LLMResult(
            content=message.get("content"),
            reasoning=message.get("reasoning_content") or message.get("reasoning"),
            message=message,
            usage={
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "hidden_reasoning_tokens": hidden_reasoning,
                "billed_output_tokens": completion + hidden_reasoning,
                "total_tokens": total,
            },
            model=model,
            key_slot=key_slot,
            cached=cached,
            attempts=attempts,
            latency_ms=latency_ms,
            raw=raw,
        )

    def _cache_path(self, request: dict[str, Any]) -> Path:
        blob = json.dumps(request, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"

    @staticmethod
    def _write_cache(path: Path, raw: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def _append_usage(self, record: dict[str, Any]) -> None:
        if self.usage_log is None:
            return
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._log_lock:
            self.usage_log.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_log.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line)

    def _base_record(self, model: str, purpose: str, case_id: str | None) -> dict[str, Any]:
        return {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "case_id": case_id,
            "purpose": purpose,
            "provider": self.provider,
            "model": model,
        }

    def _log_usage(self, result: LLMResult, purpose: str, case_id: str | None) -> None:
        record = self._base_record(result.model, purpose, case_id)
        record.update(
            ok=True,
            key_slot=result.key_slot,
            cached=result.cached,
            attempts=result.attempts,
            latency_ms=result.latency_ms,
            **result.usage,
        )
        self._append_usage(record)

    def _log_failure(self, model: str, purpose: str, case_id: str | None, attempts: int,
                     error: Exception | None) -> None:
        record = self._base_record(model, purpose, case_id)
        record.update(ok=False, attempts=attempts, error=type(error).__name__ if error else None)
        self._append_usage(record)


def _describe_error(error: Exception) -> str:
    """Short reason for a failed call, using the server's 'detail' or 'message' when present."""
    cause = error.__cause__ if isinstance(error, AllKeysFailed) and error.__cause__ else error
    body = getattr(cause, "body", None)
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("message") or (body.get("error") or {}).get("message")
        if detail:
            return f"HTTP {getattr(cause, 'status_code', '?')}: {detail}"
    return f"{type(error).__name__}: {error}"


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send one small request through each NVIDIA key.")
    parser.add_argument("--ping", action="store_true", help="check every configured key")
    parser.add_argument("--image", type=Path, help="also send this image, to check image input")
    parser.add_argument("--model", help="model to use instead of AGENT_MODEL")
    parser.add_argument("--thinking", choices=["on", "off"], help="switch the model's reasoning on or off")
    args = parser.parse_args(argv)
    thinking = None if args.thinking is None else args.thinking == "on"
    if not args.ping:
        parser.print_help()
        return 0

    load_env()
    model = args.model or os.getenv("AGENT_MODEL") or DEFAULT_MODEL
    provider = provider_for_model(model)
    spec = PROVIDERS[provider]
    keys = load_keys_from_env(spec.key_prefix)
    if not keys:
        print(f"No key found: fill {spec.key_prefix}_1 (and more slots) in .env at the repository root.")
        return 1
    base_url = os.getenv(spec.base_url_env) or spec.default_base_url
    if args.image:
        content: Any = [{"type": "text", "text": "Describe this image in one sentence."}, image_part(args.image)]
    else:
        content = "Reply with the single word OK."
    print(f"provider={provider} ({base_url}) model={model} keys={[slot for slot, _ in keys]}")

    failures = 0
    for slot, key in keys:
        router = LLMRouter([(slot, key)], provider=provider, base_url=base_url, model=model, max_attempts=2)
        try:
            # Room for reasoning tokens, which count toward max_tokens.
            result = router.chat([{"role": "user", "content": content}], max_tokens=2048,
                                 temperature=0, purpose="ping", use_cache=False, thinking=thinking)
            finish = result.raw.get("choices", [{}])[0].get("finish_reason")
            reasoned = "yes" if result.reasoning else "no"
            print(f"key {slot}: ok in {result.latency_ms} ms, tokens {result.usage}, finish={finish}, "
                  f"reasoning={reasoned}, reply: {result.content!r}")
        except Exception as error:  # report and keep checking the other keys
            failures += 1
            print(f"key {slot}: FAILED {_describe_error(error)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
