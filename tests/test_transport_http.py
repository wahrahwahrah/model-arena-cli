"""Real socket tests for UrllibTransport against a local HTTP server."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import pytest

from model_arena_cli.errors import ProviderError
from model_arena_cli.providers import AnthropicProvider, ChatRequest, OpenAICompatibleProvider, UrllibTransport


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # silence
        pass

    def _json(self, status: int, obj, headers=None):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            body = {}
        model = body.get("model", "")
        is_anthropic = self.path.endswith("/v1/messages")
        if model == "slow":
            time.sleep(1.2)
        if model == "429":
            return self._json(429, {"error": {"message": "rate limited"}}, {"Retry-After": "2"})
        if model == "500":
            return self._json(500, {"error": {"message": "boom"}})
        if model == "401":
            return self._json(401, {"error": {"message": "bad key"}})
        if model == "broken":
            payload = b"this is not json"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if is_anthropic:
                events = [
                    {"type": "message_start", "message": {"id": "m1", "model": model,
                                                          "usage": {"input_tokens": 11, "cache_read_input_tokens": 3}}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Stre"}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "amed"}},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
                    {"type": "message_stop"},
                ]
            else:
                events = [
                    {"id": "s1", "model": model, "choices": [{"delta": {"role": "assistant"}}]},
                    {"id": "s1", "choices": [{"delta": {"content": "Stre"}}]},
                    {"id": "s1", "choices": [{"delta": {"content": "amed"}}]},
                    {"id": "s1", "choices": [{"delta": {}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 12, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 1}}},
                ]
            for ev in events:
                self.wfile.write(("data: " + json.dumps(ev) + "\n").encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.03)
            if not is_anthropic:
                self.wfile.write(b"data: [DONE]\n")
                self.wfile.flush()
            return
        if is_anthropic:
            return self._json(200, {"id": "m2", "model": model, "type": "message",
                                    "content": [{"type": "text", "text": "anthropic ok"}],
                                    "stop_reason": "end_turn",
                                    "usage": {"input_tokens": 7, "output_tokens": 4}})
        return self._json(200, {"id": "c2", "model": model,
                                "choices": [{"message": {"content": "openai ok"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 8, "completion_tokens": 3}})


@pytest.fixture(scope="module")
def server_url():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()
    srv.server_close()


def test_real_http_non_stream(server_url):
    p = OpenAICompatibleProvider("openai_compat", server_url + "/v1", "k", transport=UrllibTransport())
    res = p.complete(ChatRequest(model="m1", messages=[{"role": "user", "content": "hi"}], stream=False, timeout_s=5))
    assert res.text == "openai ok" and res.prompt_tokens == 8 and res.completion_tokens == 3


def test_real_http_stream(server_url):
    p = OpenAICompatibleProvider("openai_compat", server_url + "/v1", "k")
    res = p.complete(ChatRequest(model="m1", messages=[{"role": "user", "content": "hi"}], stream=True, timeout_s=5))
    assert res.text == "Streamed" and res.prompt_tokens == 12 and res.completion_tokens == 2
    assert res.cached_tokens == 1 and res.finish_reason == "stop"
    assert 0 < res.ttft_ms < res.latency_ms
    assert res.latency_ms >= 90  # 4 chunks * 30ms


def test_real_http_anthropic_stream_and_non_stream(server_url):
    p = AnthropicProvider(server_url, "k")
    res = p.complete(ChatRequest(model="claude-x", messages=[{"role": "user", "content": "hi"}], stream=True, timeout_s=5))
    assert res.text == "Streamed" and res.prompt_tokens == 11 and res.completion_tokens == 2 and res.cached_tokens == 3
    res2 = p.complete(ChatRequest(model="claude-x", messages=[{"role": "user", "content": "hi"}], stream=False, timeout_s=5))
    assert res2.text == "anthropic ok" and res2.prompt_tokens == 7


def test_real_http_error_statuses(server_url):
    p = OpenAICompatibleProvider("openai_compat", server_url + "/v1", "k")
    with pytest.raises(ProviderError) as e429:
        p.complete(ChatRequest(model="429", messages=[], stream=False, timeout_s=5))
    assert e429.value.status_code == 429 and e429.value.retryable and e429.value.kind == "rate_limit"
    assert getattr(e429.value, "retry_after", None) == 2.0
    with pytest.raises(ProviderError) as e500:
        p.complete(ChatRequest(model="500", messages=[], stream=False, timeout_s=5))
    assert e500.value.retryable and e500.value.kind == "server_error"
    with pytest.raises(ProviderError) as e401:
        p.complete(ChatRequest(model="401", messages=[], stream=False, timeout_s=5))
    assert not e401.value.retryable and e401.value.kind == "auth"
    # streaming endpoint returning 429 also classifies correctly
    with pytest.raises(ProviderError) as e429s:
        p.complete(ChatRequest(model="429", messages=[], stream=True, timeout_s=5))
    assert e429s.value.kind == "rate_limit" and e429s.value.retryable


def test_real_http_timeout_and_broken_json(server_url):
    p = OpenAICompatibleProvider("openai_compat", server_url + "/v1", "k")
    with pytest.raises(ProviderError) as et:
        p.complete(ChatRequest(model="slow", messages=[], stream=False, timeout_s=0.25))
    assert et.value.kind == "timeout" and et.value.retryable
    with pytest.raises(ProviderError) as ets:
        p.complete(ChatRequest(model="slow", messages=[], stream=True, timeout_s=0.25))
    assert ets.value.kind == "timeout" and ets.value.retryable
    with pytest.raises(ProviderError) as eb:
        p.complete(ChatRequest(model="broken", messages=[], stream=False, timeout_s=5))
    assert eb.value.kind == "bad_response" and eb.value.retryable


def test_transport_connection_refused():
    p = OpenAICompatibleProvider("openai_compat", "http://127.0.0.1:9/v1", "k")
    with pytest.raises(ProviderError) as ec:
        p.complete(ChatRequest(model="m", messages=[], stream=False, timeout_s=2))
    assert ec.value.retryable and ec.value.kind == "connection"
    with pytest.raises(ProviderError) as ec2:
        p.complete(ChatRequest(model="m", messages=[], stream=True, timeout_s=2))
    assert ec2.value.retryable
