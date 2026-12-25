"""Provider adapters: Grok (xAI), OpenAI, Anthropic, OpenAI-compatible and mock.

All providers implement ``Provider.complete(request) -> ChatResult`` and report
token usage, TTFT (time to first token) and total latency. Streaming (SSE) is
used when ``request.stream`` is true so TTFT is a real measurement; without
streaming TTFT equals total latency.

HTTP goes through a small transport object so tests can mock the network.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .errors import ConfigError, ProviderError

PROVIDERS = ("grok", "openai", "anthropic", "openai_compat", "mock")

DEFAULT_BASE_URLS = {
    "grok": "https://api.x.ai/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}
BASE_URL_ENV = {
    "grok": "XAI_BASE_URL",
    "openai": "OPENAI_BASE_URL",
    "anthropic": "ANTHROPIC_BASE_URL",
    "openai_compat": "OPENAI_COMPAT_BASE_URL",
}
API_KEY_ENV = {
    "grok": ("XAI_API_KEY", "GROK_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai_compat": ("OPENAI_COMPAT_API_KEY",),
}

ANTHROPIC_VERSION = "2023-06-01"

RETRYABLE_STATUS = {408, 409, 425, 429}


def estimate_tokens(text: str) -> int:
    """Crude deterministic token estimate: ~4 characters per token."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def messages_text(messages: List[Dict[str, str]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


@dataclass
class ChatRequest:
    model: str
    messages: List[Dict[str, str]]
    max_tokens: int = 512
    temperature: float = 0.0
    stream: bool = True
    timeout_s: float = 60.0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    finish_reason: Optional[str] = None
    usage_estimated: bool = False
    model: str = ""
    provider: str = ""
    request_id: Optional[str] = None


@dataclass
class HttpResponse:
    status: int
    headers: Dict[str, str]
    body: str


# ---------------------------------------------------------------------------
# stdlib transport
# ---------------------------------------------------------------------------
def _headers_lower(headers: Any) -> Dict[str, str]:
    return {str(k).lower(): str(v) for k, v in (headers.items() if headers else [])}


def classify_http_error(status: int, body: str, headers: Optional[Dict[str, str]] = None) -> ProviderError:
    snippet = " ".join((body or "").split())[:300]
    hdrs = _headers_lower(headers)
    retry_after = None
    if "retry-after" in hdrs:
        try:
            retry_after = float(hdrs["retry-after"])
        except ValueError:
            retry_after = None
    retryable = status in RETRYABLE_STATUS or status >= 500
    if status in (401, 403):
        kind = "auth"
    elif status == 429:
        kind = "rate_limit"
    elif status == 404:
        kind = "not_found"
    elif status >= 500:
        kind = "server_error"
    else:
        kind = "bad_request"
    err = ProviderError(f"HTTP {status}: {snippet or '(empty body)'}", status_code=status,
                        retryable=retryable, kind=kind)
    if retry_after is not None:
        setattr(err, "retry_after", retry_after)
    return err


class UrllibTransport:
    """Real HTTP transport built on urllib.request (no third-party deps)."""

    def post(self, url: str, headers: Dict[str, str], json_body: Dict[str, Any], timeout: float) -> HttpResponse:
        data = json.dumps(json_body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", "replace")
                return HttpResponse(getattr(resp, "status", 200), _headers_lower(resp.headers), body)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", "replace") if exc.fp is not None else ""
            except Exception:
                body = ""
            raise classify_http_error(exc.code, body, getattr(exc, "headers", None))
        except (socket.timeout, TimeoutError) as exc:
            raise ProviderError(f"request timed out after {timeout}s", retryable=True, kind="timeout")
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise ProviderError(f"request timed out after {timeout}s", retryable=True, kind="timeout")
            raise ProviderError(f"connection error: {reason}", retryable=True, kind="connection")
        except OSError as exc:
            raise ProviderError(f"connection error: {exc}", retryable=True, kind="connection")

    def stream(self, url: str, headers: Dict[str, str], json_body: Dict[str, Any],
               timeout: float) -> Iterator[Tuple[float, str]]:
        """Yield ``(monotonic_time, line)`` tuples as SSE lines arrive."""
        data = json.dumps(json_body).encode("utf-8")
        hdrs = dict(headers)
        hdrs.setdefault("Accept", "text/event-stream")
        req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", "replace") if exc.fp is not None else ""
            except Exception:
                body = ""
            raise classify_http_error(exc.code, body, getattr(exc, "headers", None))
        except (socket.timeout, TimeoutError):
            raise ProviderError(f"request timed out after {timeout}s", retryable=True, kind="timeout")
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise ProviderError(f"request timed out after {timeout}s", retryable=True, kind="timeout")
            raise ProviderError(f"connection error: {reason}", retryable=True, kind="connection")
        except OSError as exc:
            raise ProviderError(f"connection error: {exc}", retryable=True, kind="connection")
        try:
            with resp:
                status = getattr(resp, "status", 200)
                if status >= 400:  # defensive: some servers return error status without raising
                    body = resp.read().decode("utf-8", "replace")
                    raise classify_http_error(status, body, dict(resp.headers))
                while True:
                    try:
                        raw = resp.readline()
                    except (socket.timeout, TimeoutError):
                        raise ProviderError(f"stream timed out after {timeout}s", retryable=True, kind="timeout")
                    if not raw:
                        break
                    yield time.perf_counter(), raw.decode("utf-8", "replace")
        except ProviderError:
            raise
        except OSError as exc:
            raise ProviderError(f"stream connection error: {exc}", retryable=True, kind="connection")


# ---------------------------------------------------------------------------
# OpenAI-compatible family (xAI Grok, OpenAI, Ollama / vLLM / LM Studio ...)
# ---------------------------------------------------------------------------
def _content_to_text(content: Any) -> str:
    """Handle string content and list-of-parts content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if isinstance(p, dict):
                if isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif p.get("type") == "text" and isinstance(p.get("content"), str):
                    parts.append(p["content"])
            elif isinstance(p, str):
                parts.append(p)
        return "".join(parts)
    return str(content)


class OpenAICompatibleProvider:
    name = "openai_compat"

    def __init__(self, provider: str, base_url: str, api_key: Optional[str], transport: Optional[Any] = None,
                 extra_headers: Optional[Dict[str, str]] = None):
        self.provider = provider
        self.name = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.transport = transport or UrllibTransport()
        self.extra_headers = extra_headers or {}

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json", "User-Agent": "model-arena-cli/0.1"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        h.update(self.extra_headers)
        return h

    def build_body(self, req: ChatRequest, stream: bool) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": req.model,
            "messages": req.messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return body

    def complete(self, req: ChatRequest) -> ChatResult:
        if req.stream:
            return self._complete_stream(req)
        return self._complete_once(req)

    # -- non-streaming ---------------------------------------------------
    def _complete_once(self, req: ChatRequest) -> ChatResult:
        t0 = time.perf_counter()
        resp = self.transport.post(self.endpoint, self.headers(), self.build_body(req, False), req.timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        try:
            data = json.loads(resp.body)
        except ValueError as exc:
            raise ProviderError(f"Invalid JSON response: {exc}", status_code=resp.status, retryable=True,
                                kind="bad_response")
        if not isinstance(data, dict):
            raise ProviderError("Invalid JSON response: expected an object", status_code=resp.status,
                                retryable=True, kind="bad_response")
        if data.get("error"):
            err = data["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise ProviderError(f"API error: {msg}", status_code=resp.status, retryable=False, kind="api_error")
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("Response has no choices", status_code=resp.status, retryable=True,
                                kind="bad_response")
        choice = choices[0] or {}
        msg = choice.get("message") or {}
        text = _content_to_text(msg.get("content"))
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        estimated = False
        if prompt_tokens <= 0 or completion_tokens <= 0:
            prompt_tokens = prompt_tokens or estimate_tokens(messages_text(req.messages))
            completion_tokens = completion_tokens or estimate_tokens(text)
            estimated = True
        return ChatResult(
            text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cached_tokens=cached,
            ttft_ms=round(latency_ms, 3), latency_ms=round(latency_ms, 3),
            finish_reason=choice.get("finish_reason"), usage_estimated=estimated,
            model=data.get("model") or req.model, provider=self.provider, request_id=data.get("id"),
        )

    # -- streaming (SSE) --------------------------------------------------
    def _complete_stream(self, req: ChatRequest) -> ChatResult:
        t0 = time.perf_counter()
        text_parts: List[str] = []
        first_token_at: Optional[float] = None
        prompt_tokens = completion_tokens = cached = 0
        finish_reason = None
        model_name = req.model
        request_id = None
        saw_any_data = False
        usage_seen = False
        for ts, line in self.transport.stream(self.endpoint, self.headers(), self.build_body(req, True), req.timeout_s):
            s = line.strip()
            if not s or s.startswith(":"):
                continue
            if not s.startswith("data:"):
                continue  # "event:" lines, comments, blank keep-alives
            payload = s[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except ValueError as exc:
                raise ProviderError(f"Malformed SSE chunk: {exc}: {payload[:120]!r}", retryable=True,
                                    kind="bad_response")
            if not isinstance(obj, dict):
                raise ProviderError("Malformed SSE chunk: expected an object", retryable=True, kind="bad_response")
            if obj.get("error"):
                err = obj["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise ProviderError(f"Stream error: {msg}", retryable=False, kind="api_error")
            saw_any_data = True
            if obj.get("model"):
                model_name = obj["model"]
            if obj.get("id"):
                request_id = obj["id"]
            usage = obj.get("usage")
            if isinstance(usage, dict):
                usage_seen = True
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens or 0)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or cached or 0)
            for choice in obj.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                piece = _content_to_text(delta.get("content"))
                if piece:
                    if first_token_at is None:
                        first_token_at = ts
                    text_parts.append(piece)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = "".join(text_parts)
        if not saw_any_data and not text:
            raise ProviderError("Stream ended without any data chunks", retryable=True, kind="bad_response")
        estimated = False
        if not usage_seen or prompt_tokens <= 0 or completion_tokens <= 0:
            prompt_tokens = prompt_tokens or estimate_tokens(messages_text(req.messages))
            completion_tokens = completion_tokens or estimate_tokens(text)
            estimated = True
        ttft_ms = ((first_token_at or time.perf_counter()) - t0) * 1000.0
        return ChatResult(
            text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cached_tokens=cached,
            ttft_ms=round(ttft_ms, 3), latency_ms=round(latency_ms, 3), finish_reason=finish_reason,
            usage_estimated=estimated, model=model_name, provider=self.provider, request_id=request_id,
        )


# ---------------------------------------------------------------------------
# Anthropic Messages API
# ---------------------------------------------------------------------------
class AnthropicProvider:
    name = "anthropic"

    def __init__(self, base_url: str, api_key: Optional[str], transport: Optional[Any] = None):
        self.provider = "anthropic"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.transport = transport or UrllibTransport()

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/v1/messages"

    def headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json", "anthropic-version": ANTHROPIC_VERSION,
             "User-Agent": "model-arena-cli/0.1"}
        if self.api_key:
            h["x-api-key"] = self.api_key
        return h

    def build_body(self, req: ChatRequest, stream: bool) -> Dict[str, Any]:
        system_parts = [m["content"] for m in req.messages if m.get("role") == "system"]
        convo = [{"role": m["role"], "content": m["content"]} for m in req.messages if m.get("role") != "system"]
        # Anthropic requires alternating user/assistant starting with user; merge consecutive same-role turns
        merged: List[Dict[str, str]] = []
        for m in convo:
            if merged and merged[-1]["role"] == m["role"]:
                merged[-1]["content"] += "\n\n" + m["content"]
            else:
                merged.append(dict(m))
        if not merged:
            merged = [{"role": "user", "content": ""}]
        body: Dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "messages": merged,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if stream:
            body["stream"] = True
        return body

    def complete(self, req: ChatRequest) -> ChatResult:
        if req.stream:
            return self._complete_stream(req)
        return self._complete_once(req)

    def _complete_once(self, req: ChatRequest) -> ChatResult:
        t0 = time.perf_counter()
        resp = self.transport.post(self.endpoint, self.headers(), self.build_body(req, False), req.timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        try:
            data = json.loads(resp.body)
        except ValueError as exc:
            raise ProviderError(f"Invalid JSON response: {exc}", status_code=resp.status, retryable=True,
                                kind="bad_response")
        if not isinstance(data, dict):
            raise ProviderError("Invalid JSON response: expected an object", retryable=True, kind="bad_response")
        if data.get("type") == "error" or data.get("error"):
            err = data.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise ProviderError(f"API error: {msg}", status_code=resp.status, retryable=False, kind="api_error")
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        cached = int(usage.get("cache_read_input_tokens") or 0)
        estimated = False
        if prompt_tokens <= 0 or completion_tokens <= 0:
            prompt_tokens = prompt_tokens or estimate_tokens(messages_text(req.messages))
            completion_tokens = completion_tokens or estimate_tokens(text)
            estimated = True
        return ChatResult(
            text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cached_tokens=cached,
            ttft_ms=round(latency_ms, 3), latency_ms=round(latency_ms, 3), finish_reason=data.get("stop_reason"),
            usage_estimated=estimated, model=data.get("model") or req.model, provider="anthropic",
            request_id=data.get("id"),
        )

    def _complete_stream(self, req: ChatRequest) -> ChatResult:
        t0 = time.perf_counter()
        parts: List[str] = []
        first_token_at: Optional[float] = None
        prompt_tokens = completion_tokens = cached = 0
        finish_reason = None
        model_name = req.model
        request_id = None
        saw_event = False
        for ts, line in self.transport.stream(self.endpoint, self.headers(), self.build_body(req, True), req.timeout_s):
            s = line.strip()
            if not s.startswith("data:"):
                continue
            payload = s[5:].strip()
            if not payload:
                continue
            try:
                obj = json.loads(payload)
            except ValueError as exc:
                raise ProviderError(f"Malformed SSE chunk: {exc}: {payload[:120]!r}", retryable=True,
                                    kind="bad_response")
            if not isinstance(obj, dict):
                raise ProviderError("Malformed SSE chunk: expected an object", retryable=True, kind="bad_response")
            etype = obj.get("type")
            saw_event = True
            if etype == "message_start":
                msg = obj.get("message") or {}
                usage = msg.get("usage") or {}
                prompt_tokens = int(usage.get("input_tokens") or 0)
                cached = int(usage.get("cache_read_input_tokens") or 0)
                model_name = msg.get("model") or model_name
                request_id = msg.get("id") or request_id
            elif etype == "content_block_delta":
                delta = obj.get("delta") or {}
                if delta.get("type") in ("text_delta", None) and isinstance(delta.get("text"), str) and delta["text"]:
                    if first_token_at is None:
                        first_token_at = ts
                    parts.append(delta["text"])
            elif etype == "message_delta":
                usage = obj.get("usage") or {}
                if usage.get("output_tokens") is not None:
                    completion_tokens = int(usage.get("output_tokens") or 0)
                delta = obj.get("delta") or {}
                if delta.get("stop_reason"):
                    finish_reason = delta["stop_reason"]
            elif etype == "error":
                err = obj.get("error") or {}
                msg = err.get("message") if isinstance(err, dict) else str(err)
                err_type = err.get("type") if isinstance(err, dict) else ""
                retryable = err_type in ("overloaded_error", "api_error", "rate_limit_error")
                raise ProviderError(f"Stream error ({err_type}): {msg}", retryable=retryable, kind="stream_error")
            elif etype == "message_stop":
                break
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = "".join(parts)
        if not saw_event:
            raise ProviderError("Stream ended without any events", retryable=True, kind="bad_response")
        estimated = False
        if prompt_tokens <= 0 or completion_tokens <= 0:
            prompt_tokens = prompt_tokens or estimate_tokens(messages_text(req.messages))
            completion_tokens = completion_tokens or estimate_tokens(text)
            estimated = True
        ttft_ms = ((first_token_at or time.perf_counter()) - t0) * 1000.0
        return ChatResult(
            text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cached_tokens=cached,
            ttft_ms=round(ttft_ms, 3), latency_ms=round(latency_ms, 3), finish_reason=finish_reason,
            usage_estimated=estimated, model=model_name, provider="anthropic", request_id=request_id,
        )


# ---------------------------------------------------------------------------
# Offline deterministic mock provider
# ---------------------------------------------------------------------------
MOCK_PROFILES: Dict[str, Dict[str, Any]] = {
    "mock-frontier": {"tier": "perfect", "ttft_ms": 380.0, "ms_per_token": 14.0, "base_ms": 240.0},
    "mock-strong": {"tier": "accurate", "ttft_ms": 280.0, "ms_per_token": 10.0, "base_ms": 180.0},
    "mock-mid": {"tier": "good", "ttft_ms": 140.0, "ms_per_token": 6.0, "base_ms": 90.0},
    "mock-mid-plus": {"tier": "good", "ttft_ms": 150.0, "ms_per_token": 6.5, "base_ms": 95.0},
    "mock-fast": {"tier": "partial", "ttft_ms": 55.0, "ms_per_token": 2.5, "base_ms": 40.0},
    "mock-cheap": {"tier": "basic", "ttft_ms": 45.0, "ms_per_token": 2.0, "base_ms": 30.0},
    "mock-weak": {"tier": "weak", "ttft_ms": 40.0, "ms_per_token": 1.8, "base_ms": 28.0},
}
DEFAULT_MOCK_PROFILE = {"tier": "good", "ttft_ms": 100.0, "ms_per_token": 5.0, "base_ms": 70.0}


def mock_tier(model: str) -> str:
    return MOCK_PROFILES.get(model, DEFAULT_MOCK_PROFILE)["tier"]


def mock_model_names() -> List[str]:
    return list(MOCK_PROFILES.keys())


class MockProvider:
    """Deterministic, offline provider. Never sleeps: latency is simulated
    from the model profile, tokens are estimated from the answer text."""

    name = "mock"
    provider = "mock"

    def __init__(self, profile_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
                 error_plan: Optional[Dict[str, List[ProviderError]]] = None):
        self.profiles = dict(MOCK_PROFILES)
        if profile_overrides:
            self.profiles.update(profile_overrides)
        # error_plan: model -> list of errors raised on successive calls (for tests)
        self.error_plan = {k: list(v) for k, v in (error_plan or {}).items()}
        self.calls: List[ChatRequest] = []

    def complete(self, req: ChatRequest) -> ChatResult:
        self.calls.append(req)
        plan = self.error_plan.get(req.model)
        if plan:
            raise plan.pop(0)
        profile = self.profiles.get(req.model, DEFAULT_MOCK_PROFILE)
        prompt_tokens = estimate_tokens(messages_text(req.messages))
        answer = req.meta.get("mock_answer")
        if answer is None:
            answer = "MOCK_ANSWER"
        completion_tokens = estimate_tokens(answer)
        ttft_ms = profile["ttft_ms"] + prompt_tokens * 0.02
        latency_ms = ttft_ms + profile["base_ms"] * 0.1 + completion_tokens * profile["ms_per_token"]
        return ChatResult(
            text=answer, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            cached_tokens=int(req.meta.get("mock_cached_tokens", 0) or 0),
            ttft_ms=round(ttft_ms, 3), latency_ms=round(latency_ms, 3), finish_reason="stop",
            usage_estimated=False, model=req.model, provider="mock", request_id=f"mock-{len(self.calls)}",
        )


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------
def resolve_api_key(provider: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit is not None:
        return explicit or None
    for env in API_KEY_ENV.get(provider, ()):
        val = os.environ.get(env)
        if val:
            return val
    return None


def make_provider(provider: str, *, base_url: Optional[str] = None, api_key: Optional[str] = None,
                  transport: Optional[Any] = None, require_key: bool = True) -> Any:
    """Instantiate a provider adapter. Raises ConfigError for missing key/URL."""
    provider = provider.lower()
    if provider == "mock":
        return MockProvider()
    if provider not in PROVIDERS:
        raise ConfigError(f"Unknown provider {provider!r}. Known providers: {', '.join(PROVIDERS)}")
    key = resolve_api_key(provider, api_key)
    url = base_url or os.environ.get(BASE_URL_ENV.get(provider, ""), "") or DEFAULT_BASE_URLS.get(provider)
    if provider == "openai_compat":
        if not url:
            raise ConfigError(
                "openai_compat requires a base URL: pass --base-url http://localhost:11434/v1 "
                "or set OPENAI_COMPAT_BASE_URL")
        return OpenAICompatibleProvider("openai_compat", url, key, transport=transport)
    if require_key and not key:
        env = " / ".join(API_KEY_ENV.get(provider, ())) or "the API key env var"
        raise ConfigError(f"Missing API key for provider {provider!r}: set {env}")
    if provider == "anthropic":
        return AnthropicProvider(url or DEFAULT_BASE_URLS["anthropic"], key, transport=transport)
    return OpenAICompatibleProvider(provider, url or DEFAULT_BASE_URLS[provider], key, transport=transport)


def parse_model_spec(spec: str, default_provider: Optional[str] = None) -> Tuple[str, str]:
    """Parse ``provider:model`` (or a bare model name with default_provider /
    the mock provider). Returns (provider, model)."""
    spec = spec.strip()
    if not spec:
        raise ConfigError("empty model spec")
    if ":" in spec:
        prefix, rest = spec.split(":", 1)
        if prefix.lower() in PROVIDERS and rest.strip():
            return prefix.lower(), rest.strip()
    if default_provider:
        p = default_provider.lower()
        if p not in PROVIDERS:
            raise ConfigError(f"Unknown provider {default_provider!r}")
        return p, spec
    if spec.startswith("mock-"):
        return "mock", spec
    raise ConfigError(
        f"Cannot infer provider for model {spec!r}. Use 'provider:model' "
        f"(providers: {', '.join(PROVIDERS)}) or pass --provider.")
