from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_arena_cli.providers import ChatResult, HttpResponse  # noqa: E402


class FakeTransport:
    """Scriptable HTTP transport for provider tests."""

    def __init__(self, responses: Optional[List[Any]] = None, streams: Optional[List[Any]] = None,
                 stream_delay_s: float = 0.0):
        self.responses = list(responses or [])
        self.streams = list(streams or [])
        self.post_requests: List[Dict[str, Any]] = []
        self.stream_requests: List[Dict[str, Any]] = []
        self.stream_delay_s = stream_delay_s

    def post(self, url, headers, json_body, timeout):
        self.post_requests.append({"url": url, "headers": dict(headers), "body": json.loads(json.dumps(json_body)),
                                   "timeout": timeout})
        if not self.responses:
            raise AssertionError("FakeTransport: no scripted response left")
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp

    def stream(self, url, headers, json_body, timeout):
        self.stream_requests.append({"url": url, "headers": dict(headers),
                                     "body": json.loads(json.dumps(json_body)), "timeout": timeout})
        if not self.streams:
            raise AssertionError("FakeTransport: no scripted stream left")
        stream = self.streams.pop(0)
        if isinstance(stream, Exception):
            raise stream
        for item in stream:
            if isinstance(item, Exception):
                raise item
            if self.stream_delay_s:
                time.sleep(self.stream_delay_s)
            yield time.perf_counter(), item


def json_response(obj: Any, status: int = 200, headers: Optional[Dict[str, str]] = None) -> HttpResponse:
    return HttpResponse(status=status, headers=headers or {"content-type": "application/json"},
                         body=json.dumps(obj))


def sse(lines: List[Any]) -> List[str]:
    """Build SSE lines: dicts become 'data: <json>\\n', strings are passed through."""
    out = []
    for item in lines:
        if isinstance(item, str):
            out.append(item)
        else:
            out.append("data: " + json.dumps(item) + "\n")
    return out


@pytest.fixture
def fake_transport():
    return FakeTransport


def make_attempt(model_id: str, task_id: str, passed: bool, score: float = 1.0, cost: float = 0.01,
                 latency: float = 100.0, ttft: float = 30.0, error: Optional[dict] = None,
                 category: str = "cat", repeat: int = 1, provider: str = "mock", model: str = "m",
                 prompt_tokens: int = 100, completion_tokens: int = 50) -> Dict[str, Any]:
    return {
        "model_id": model_id, "provider": provider, "model": model or model_id.split(":")[-1],
        "task_id": task_id, "category": category, "repeat": repeat, "attempt": 1,
        "passed": passed, "score": score, "detail": "", "text": "",
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cached_tokens": 0,
        "usage_estimated": False,
        "cost_usd": None if error else cost, "latency_ms": latency, "ttft_ms": ttft,
        "finish_reason": "stop", "request_id": None, "error": error, "timestamp": "2026-12-25T00:00:00Z",
    }


def make_run(model_outcomes: Dict[str, Dict[str, Any]], *, task_order: Optional[List[str]] = None,
             pricing: Optional[Dict[str, Dict[str, Any]]] = None, repeats: int = 1) -> Dict[str, Any]:
    """Build a synthetic run.

    ``model_outcomes``: model_id -> {task_id: {"passed": bool, "score": float, "cost": float, "latency": float,
    "error": bool, "prompt_tokens": int, "completion_tokens": int, "category": str}} (or a float pass rate 0..1)
    """
    task_ids: List[str] = list(task_order or [])
    for mid, per_task in model_outcomes.items():
        for tid in per_task:
            if tid not in task_ids:
                task_ids.append(tid)
    attempts: List[Dict[str, Any]] = []
    models: List[Dict[str, Any]] = []
    for mid, per_task in model_outcomes.items():
        provider, _, model = mid.partition(":")
        models.append({"id": mid, "provider": provider or "mock", "model": model or mid,
                       "priced": True, "pricing": (pricing or {}).get(mid)})
        for tid, spec in per_task.items():
            if isinstance(spec, (int, float)):
                n = repeats
                passed_n = int(round(float(spec) * n))
                for r in range(n):
                    attempts.append(make_attempt(mid, tid, passed=(r < passed_n), score=1.0 if r < passed_n else 0.0,
                                                 cost=0.01, category="cat"))
                continue
            spec = dict(spec)
            n = int(spec.get("repeats", repeats))
            rate = spec.get("pass_rate")
            for r in range(n):
                passed = spec.get("passed", True) if rate is None else (r < int(round(rate * n)))
                err = {"message": "boom", "kind": "timeout", "status_code": None, "retryable": True} if spec.get("error") else None
                attempts.append(make_attempt(
                    mid, tid, passed=bool(passed) if not err else False,
                    score=spec.get("score", 1.0 if passed else 0.0) if not err else 0.0,
                    cost=spec.get("cost", 0.01), latency=spec.get("latency", 100.0),
                    ttft=spec.get("ttft", 30.0), error=err, category=spec.get("category", "cat"),
                    repeat=r + 1, provider=provider or "mock", model=model or mid,
                    prompt_tokens=spec.get("prompt_tokens", 100),
                    completion_tokens=spec.get("completion_tokens", 50),
                ))
    return {
        "schema_version": "1.0", "run_id": "run-test", "created_at": "2026-12-25T00:00:00Z",
        "suite": {"name": "synthetic", "version": "0", "sha256": "x", "tasks": len(task_ids),
                  "task_order": task_ids, "task_categories": {t: "cat" for t in task_ids}},
        "config": {"repeats": repeats, "temperature": 0.0, "max_tokens": 100, "timeout_s": 10, "retries": 0,
                   "retry_backoff_s": 0, "stream": False, "concurrency": 1},
        "models": models, "attempts": attempts,
    }
