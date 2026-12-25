from __future__ import annotations

import pytest

from conftest import FakeTransport, json_response, sse
from model_arena_cli.errors import ConfigError, ProviderError
from model_arena_cli.providers import (AnthropicProvider, ChatRequest, HttpResponse, MockProvider,
                                       OpenAICompatibleProvider, UrllibTransport, classify_http_error, estimate_tokens,
                                       make_provider, mock_tier, parse_model_spec, resolve_api_key)


def req(**kw):
    base = {"model": "test-model", "messages": [{"role": "system", "content": "Be brief."},
                                               {"role": "user", "content": "Hello?"}],
            "max_tokens": 64, "temperature": 0.2, "stream": False}
    base.update(kw)
    return ChatRequest(**base)


# ---------------------------------------------------------------------------
# OpenAI-compatible family
# ---------------------------------------------------------------------------
def test_openai_non_stream_parse_and_request_shape():
    t = FakeTransport(responses=[json_response({
        "id": "chatcmpl-1", "model": "gpt-6.1-terra",
        "choices": [{"message": {"content": "Hi there"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 4}},
    })])
    p = OpenAICompatibleProvider("openai", "https://api.openai.com/v1/", "sk-test", transport=t)
    res = p.complete(req(model="gpt-6.1-terra"))
    assert res.text == "Hi there" and res.prompt_tokens == 12 and res.completion_tokens == 5
    assert res.cached_tokens == 4 and res.finish_reason == "stop" and res.model == "gpt-6.1-terra"
    assert res.usage_estimated is False and res.ttft_ms == res.latency_ms
    r = t.post_requests[0]
    assert r["url"] == "https://api.openai.com/v1/chat/completions"
    assert r["headers"]["Authorization"] == "Bearer sk-test"
    assert r["body"]["model"] == "gpt-6.1-terra" and r["body"]["max_tokens"] == 64
    assert r["body"]["temperature"] == 0.2 and "stream" not in r["body"]
    assert r["timeout"] == 60.0


def test_grok_and_compat_endpoints_and_headers():
    t = FakeTransport(responses=[
        json_response({"choices": [{"message": {"content": "grok ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
        json_response({"choices": [{"message": {"content": "local ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
    ])
    grok = OpenAICompatibleProvider("grok", "https://api.x.ai/v1", "xai-key", transport=t)
    assert grok.complete(req(model="grok-4.7")).text == "grok ok"
    assert t.post_requests[0]["url"] == "https://api.x.ai/v1/chat/completions"
    assert t.post_requests[0]["headers"]["Authorization"] == "Bearer xai-key"
    compat = OpenAICompatibleProvider("openai_compat", "http://localhost:11434/v1", None, transport=t)
    assert compat.complete(req(model="llama3")).text == "local ok"
    assert t.post_requests[1]["url"] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in t.post_requests[1]["headers"]


def test_openai_content_parts_and_missing_usage_estimate():
    t = FakeTransport(responses=[json_response({
        "choices": [{"message": {"content": [{"type": "text", "text": "part1 "}, {"type": "text", "text": "part2"}]}}],
    })])
    p = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k", transport=t)
    res = p.complete(req(model="m"))
    assert res.text == "part1 part2"
    assert res.usage_estimated is True and res.prompt_tokens > 0 and res.completion_tokens > 0


def test_openai_stream_parses_deltas_usage_and_measures_ttft():
    chunks = sse([
        {"id": "c1", "model": "gpt-6.1-terra", "choices": [{"delta": {"role": "assistant"}}]},
        {"id": "c1", "choices": [{"delta": {"content": "Hel"}}]},
        {"id": "c1", "choices": [{"delta": {"content": "lo "}}]},
        ":\n",
        {"id": "c1", "choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}]},
        {"id": "c1", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3,
                                               "prompt_tokens_details": {"cached_tokens": 2}}},
        "data: [DONE]\n",
    ])
    t = FakeTransport(streams=[chunks], stream_delay_s=0.005)
    p = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k", transport=t)
    res = p.complete(req(stream=True))
    assert res.text == "Hello world"
    assert res.prompt_tokens == 10 and res.completion_tokens == 3 and res.cached_tokens == 2
    assert res.finish_reason == "stop" and res.usage_estimated is False
    assert 0 < res.ttft_ms < res.latency_ms
    body = t.stream_requests[0]["body"]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}


def test_openai_stream_without_usage_chunk_estimates_tokens():
    chunks = sse([{"choices": [{"delta": {"content": "abc"}}]}, "data: [DONE]\n"])
    t = FakeTransport(streams=[chunks])
    p = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k", transport=t)
    res = p.complete(req(stream=True))
    assert res.text == "abc" and res.usage_estimated is True and res.completion_tokens == estimate_tokens("abc")


def test_openai_stream_error_paths():
    # malformed SSE JSON chunk
    t = FakeTransport(streams=[["data: {not json\n", "data: [DONE]\n"]])
    p = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k", transport=t)
    with pytest.raises(ProviderError) as ei:
        p.complete(req(stream=True))
    assert ei.value.kind == "bad_response" and ei.value.retryable is True
    # error object inside stream
    t2 = FakeTransport(streams=[sse([{"error": {"message": "quota exceeded"}}])])
    with pytest.raises(ProviderError) as ei2:
        OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k", transport=t2).complete(req(stream=True))
    assert ei2.value.kind == "api_error" and ei2.value.retryable is False
    # empty stream
    t3 = FakeTransport(streams=[["data: [DONE]\n"]])
    with pytest.raises(ProviderError) as ei3:
        OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k", transport=t3).complete(req(stream=True))
    assert ei3.value.kind == "bad_response"


def test_openai_bad_responses():
    p_bad = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k",
                                     transport=FakeTransport(responses=[HttpResponse(200, {}, "{broken")]))
    with pytest.raises(ProviderError) as ei:
        p_bad.complete(req())
    assert ei.value.kind == "bad_response" and ei.value.retryable is True
    p_no_choices = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k",
                                            transport=FakeTransport(responses=[json_response({"choices": []})]))
    with pytest.raises(ProviderError) as ei2:
        p_no_choices.complete(req())
    assert ei2.value.kind == "bad_response"
    p_err = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k",
                                     transport=FakeTransport(responses=[json_response({"error": {"message": "bad key"}}, status=200)]))
    with pytest.raises(ProviderError) as ei3:
        p_err.complete(req())
    assert "bad key" in str(ei3.value) and ei3.value.retryable is False
    p_arr = OpenAICompatibleProvider("openai", "https://api.openai.com/v1", "k",
                                     transport=FakeTransport(responses=[json_response(["not", "an", "object"])]))
    with pytest.raises(ProviderError) as ei4:
        p_arr.complete(req())
    assert ei4.value.kind == "bad_response"


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------
def test_anthropic_non_stream_request_and_parse():
    t = FakeTransport(responses=[json_response({
        "id": "msg_1", "model": "claude-sonnet-5.6", "type": "message",
        "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "Claude"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 20, "output_tokens": 7, "cache_read_input_tokens": 5},
    })])
    p = AnthropicProvider("https://api.anthropic.com", "ak-test", transport=t)
    res = p.complete(req(model="claude-sonnet-5.6"))
    assert res.text == "Hello Claude" and res.prompt_tokens == 20 and res.completion_tokens == 7
    assert res.cached_tokens == 5 and res.finish_reason == "end_turn" and res.provider == "anthropic"
    r = t.post_requests[0]
    assert r["url"] == "https://api.anthropic.com/v1/messages"
    assert r["headers"]["x-api-key"] == "ak-test" and r["headers"]["anthropic-version"] == "2023-06-01"
    assert r["body"]["system"] == "Be brief."
    assert r["body"]["messages"] == [{"role": "user", "content": "Hello?"}]
    assert r["body"]["max_tokens"] == 64


def test_anthropic_merges_consecutive_roles_and_defaults_blank_user():
    p = AnthropicProvider("https://api.anthropic.com", "k")
    body = p.build_body(ChatRequest(model="m", messages=[{"role": "user", "content": "a"},
                                                         {"role": "user", "content": "b"},
                                                         {"role": "assistant", "content": "c"}],
                                    max_tokens=10), stream=True)
    assert body["messages"] == [{"role": "user", "content": "a\n\nb"}, {"role": "assistant", "content": "c"}]
    assert body["stream"] is True and "system" not in body
    body2 = p.build_body(ChatRequest(model="m", messages=[{"role": "system", "content": "s"}], max_tokens=5), False)
    assert body2["messages"] == [{"role": "user", "content": ""}] and body2["system"] == "s"


def test_anthropic_stream_events():
    lines = [
        "event: message_start\n",
        "data: " + __import__("json").dumps({"type": "message_start", "message": {
            "id": "msg_2", "model": "claude-haiku-5.5", "usage": {"input_tokens": 9, "cache_read_input_tokens": 1}}}) + "\n",
        "event: content_block_start\n", 'data: {"type":"content_block_start","index":0}\n',
        "event: ping\n", 'data: {"type":"ping"}\n',
        "event: content_block_delta\n", 'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi "}}\n',
        "event: content_block_delta\n", 'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"there"}}\n',
        "event: message_delta\n", 'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n',
        "event: message_stop\n", 'data: {"type":"message_stop"}\n',
    ]
    t = FakeTransport(streams=[lines], stream_delay_s=0.004)
    p = AnthropicProvider("https://api.anthropic.com", "k", transport=t)
    res = p.complete(req(model="claude-haiku-5.5", stream=True))
    assert res.text == "Hi there" and res.prompt_tokens == 9 and res.completion_tokens == 4
    assert res.cached_tokens == 1 and res.finish_reason == "end_turn" and res.model == "claude-haiku-5.5"
    assert 0 < res.ttft_ms < res.latency_ms
    assert t.stream_requests[0]["body"]["stream"] is True


def test_anthropic_stream_error_and_bad_chunks():
    lines = ['data: {"type":"message_start","message":{"usage":{"input_tokens":1}}}\n',
             'data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n']
    t = FakeTransport(streams=[lines])
    with pytest.raises(ProviderError) as ei:
        AnthropicProvider("https://api.anthropic.com", "k", transport=t).complete(req(stream=True))
    assert ei.value.retryable is True and ei.value.kind == "stream_error"
    t2 = FakeTransport(streams=[['data: {broken\n']])
    with pytest.raises(ProviderError) as ei2:
        AnthropicProvider("https://api.anthropic.com", "k", transport=t2).complete(req(stream=True))
    assert ei2.value.kind == "bad_response"
    t3 = FakeTransport(streams=[["event: ping\n"]])
    with pytest.raises(ProviderError) as ei3:
        AnthropicProvider("https://api.anthropic.com", "k", transport=t3).complete(req(stream=True))
    assert ei3.value.kind == "bad_response"


def test_anthropic_error_payload_and_bad_json():
    t = FakeTransport(responses=[json_response({"type": "error", "error": {"type": "invalid_request_error", "message": "nope"}}, status=200)])
    with pytest.raises(ProviderError) as ei:
        AnthropicProvider("https://api.anthropic.com", "k", transport=t).complete(req())
    assert ei.value.retryable is False and "nope" in str(ei.value)
    t2 = FakeTransport(responses=[HttpResponse(200, {}, "not-json")])
    with pytest.raises(ProviderError) as ei2:
        AnthropicProvider("https://api.anthropic.com", "k", transport=t2).complete(req())
    assert ei2.value.kind == "bad_response"


# ---------------------------------------------------------------------------
# HTTP error classification
# ---------------------------------------------------------------------------
def test_classify_http_errors():
    e429 = classify_http_error(429, "slow down", {"Retry-After": "3"})
    assert e429.retryable and e429.kind == "rate_limit" and getattr(e429, "retry_after") == 3.0
    e401 = classify_http_error(401, "unauthorized")
    assert not e401.retryable and e401.kind == "auth"
    e500 = classify_http_error(503, "overloaded")
    assert e500.retryable and e500.kind == "server_error"
    e400 = classify_http_error(400, "bad model")
    assert not e400.retryable and e400.kind == "bad_request"
    e404 = classify_http_error(404, "missing")
    assert not e404.retryable and e404.kind == "not_found"
    assert e429.status_code == 429


# ---------------------------------------------------------------------------
# mock provider
# ---------------------------------------------------------------------------
def test_mock_provider_deterministic_and_tiered():
    m = MockProvider()
    r1 = ChatRequest(model="mock-strong", messages=[{"role": "user", "content": "hello"}],
                     meta={"mock_answer": "42", "mock_cached_tokens": 5})
    a = m.complete(r1)
    b = m.complete(r1)
    assert a.text == "42" and a.completion_tokens == estimate_tokens("42") and a.prompt_tokens > 0
    assert a.latency_ms == b.latency_ms and a.ttft_ms == b.ttft_ms and a.cached_tokens == 5
    assert a.ttft_ms < a.latency_ms and "mock-strong" == a.model and a.provider == "mock"
    frontier = m.complete(ChatRequest(model="mock-frontier", messages=[{"role": "user", "content": "hello"}], meta={"mock_answer": "42"}))
    fast = m.complete(ChatRequest(model="mock-fast", messages=[{"role": "user", "content": "hello"}], meta={"mock_answer": "42"}))
    assert frontier.latency_ms > fast.latency_ms
    assert mock_tier("mock-frontier") == "perfect" and mock_tier("mock-fast") == "partial"
    assert mock_tier("unknown-model") == "good"
    assert m.calls and len(m.calls) == 4


def test_mock_provider_error_plan():
    plan = {"mock-strong": [ProviderError("429", 429, True, "rate_limit")]}
    m = MockProvider(error_plan=plan)
    with pytest.raises(ProviderError):
        m.complete(ChatRequest(model="mock-strong", messages=[]))
    ok = m.complete(ChatRequest(model="mock-strong", messages=[], meta={"mock_answer": "x"}))
    assert ok.text == "x"


# ---------------------------------------------------------------------------
# factory / spec parsing / env
# ---------------------------------------------------------------------------
def test_parse_model_spec():
    assert parse_model_spec("grok:grok-4.7") == ("grok", "grok-4.7")
    assert parse_model_spec("openai_compat:llama3:8b") == ("openai_compat", "llama3:8b")
    assert parse_model_spec("mock-strong") == ("mock", "mock-strong")
    assert parse_model_spec("claude-sonnet-5.6", "anthropic") == ("anthropic", "claude-sonnet-5.6")
    with pytest.raises(ConfigError):
        parse_model_spec("some-unknown-model")
    with pytest.raises(ConfigError):
        parse_model_spec("")
    with pytest.raises(ConfigError):
        parse_model_spec("bad:model", "nope")


def test_make_provider_key_and_url_resolution(monkeypatch):
    for env in ("XAI_API_KEY", "GROK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                "OPENAI_COMPAT_API_KEY", "OPENAI_COMPAT_BASE_URL"):
        monkeypatch.delenv(env, raising=False)
    with pytest.raises(ConfigError) as ei:
        make_provider("grok")
    assert "XAI_API_KEY" in str(ei.value)
    with pytest.raises(ConfigError) as ei2:
        make_provider("openai")
    assert "OPENAI_API_KEY" in str(ei2.value)
    with pytest.raises(ConfigError) as ei3:
        make_provider("openai_compat")
    assert "base URL" in str(ei3.value)
    monkeypatch.setenv("XAI_API_KEY", "env-xai")
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://localhost:9999/v1")
    g = make_provider("grok")
    assert g.provider == "grok" and g.api_key == "env-xai" and g.base_url == "https://api.x.ai/v1"
    c = make_provider("openai_compat")
    assert c.provider == "openai_compat" and c.api_key is None and c.base_url == "http://localhost:9999/v1"
    a = make_provider("anthropic", api_key="explicit")
    assert isinstance(a, AnthropicProvider) and a.api_key == "explicit"
    assert resolve_api_key("unknown") is None
    m = make_provider("mock")
    assert isinstance(m, MockProvider)
    with pytest.raises(ConfigError):
        make_provider("not-a-provider")
    o = make_provider("openai", base_url="http://mirror/v1", api_key="k")
    assert o.base_url == "http://mirror/v1"
