"""Adversarial cases: 429 / timeout / broken JSON / broken SSE retries,
concurrency isolation, truncation, unicode, stale summaries."""

from __future__ import annotations

import csv
import io
import json

import pytest

from conftest import FakeTransport, json_response, make_attempt, sse
from model_arena_cli.diff import diff_runs
from model_arena_cli.errors import ConfigError, ProviderError
from model_arena_cli.gate import evaluate_gate
from model_arena_cli.pricing import PricingRegistry
from model_arena_cli.providers import HttpResponse, OpenAICompatibleProvider
from model_arena_cli.report import render_html, render_table, to_csv
from model_arena_cli.routing import simulate_routes
from model_arena_cli.runner import RunConfig, Runner
from model_arena_cli.suite import load_suite


def tiny_suite(tmp_path, n=2):
    tasks = [{"id": f"t{i}", "category": "c", "prompt": f"question {i}",
              "grader": {"type": "exact", "expected": "FALSE"}} for i in range(n)]
    p = tmp_path / "tiny.suite.json"
    p.write_text(json.dumps({"name": "tiny", "version": "1", "tasks": tasks}), encoding="utf-8")
    return load_suite(str(p))


def stream_lines(content="FALSE", usage=True):
    items = [{"choices": [{"delta": {"content": content}}]}]
    if usage:
        items.append({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 1}})
    return sse(items + ["data: [DONE]\n"])


def test_runner_recovers_from_429_timeout_broken_json_and_broken_sse(tmp_path):
    t = FakeTransport(streams=[
        ProviderError("HTTP 429", 429, True, "rate_limit"),
        ProviderError("timed out", None, True, "timeout"),
        ["data: {broken json\n", "data: [DONE]\n"],  # malformed SSE chunk
        stream_lines("FALSE"),  # 4th attempt succeeds
    ])
    sleeps = []

    def factory(provider, **kw):
        return OpenAICompatibleProvider(provider, "http://x/v1", "k", transport=t)

    suite = tiny_suite(tmp_path, n=1)
    cfg = RunConfig(retries=3, retry_backoff_s=0.25, concurrency=1, stream=True)
    run = Runner(suite, [("openai_compat", "m1")], PricingRegistry.load(), cfg, provider_factory=factory,
                 sleep_fn=sleeps.append).run()
    attempts = run["attempts"]
    assert [a["attempt"] for a in attempts] == [1, 2, 3, 4]
    assert [a["error"]["kind"] if a["error"] else None for a in attempts] == ["rate_limit", "timeout", "bad_response", None]
    assert attempts[3]["passed"] is True and attempts[3]["prompt_tokens"] == 20
    assert sleeps == [0.25, 0.5, 1.0]  # exponential backoff
    assert run["summary"]["models"][0]["pass_rate"] == pytest.approx(0.25)
    assert run["summary"]["models"][0]["errors"] == 3
    assert len(t.stream_requests) == 4


def test_runner_non_stream_broken_json_retry_then_success(tmp_path):
    t = FakeTransport(responses=[HttpResponse(200, {}, "{not json"), json_response({
        "choices": [{"message": {"content": "FALSE"}}], "usage": {"prompt_tokens": 9, "completion_tokens": 1}})])
    suite = tiny_suite(tmp_path, n=1)
    sleeps = []
    run = Runner(suite, [("openai_compat", "m1")], PricingRegistry.load(),
                 RunConfig(retries=1, retry_backoff_s=0.1, concurrency=1, stream=False),
                 provider_factory=lambda p, **kw: OpenAICompatibleProvider(p, "http://x/v1", "k", transport=t),
                 sleep_fn=sleeps.append).run()
    assert len(run["attempts"]) == 2 and run["attempts"][0]["error"]["kind"] == "bad_response"
    assert run["attempts"][1]["passed"] is True and sleeps == [0.1]


def test_runner_401_is_not_retried(tmp_path):
    t = FakeTransport(streams=[ProviderError("HTTP 401", 401, False, "auth"), stream_lines()])
    suite = tiny_suite(tmp_path, n=1)
    run = Runner(suite, [("openai_compat", "m1")], PricingRegistry.load(), RunConfig(retries=3, concurrency=1),
                 provider_factory=lambda p, **kw: OpenAICompatibleProvider(p, "http://x/v1", "k", transport=t),
                 sleep_fn=lambda s: None).run()
    assert len(run["attempts"]) == 1 and run["attempts"][0]["error"]["kind"] == "auth"
    assert len(t.stream_requests) == 1  # second stream never consumed


def test_runner_concurrency_isolates_exceptions(tmp_path):
    class Flaky:
        def complete(self, req):
            if req.meta["task_id"] == "t1":
                raise RuntimeError("worker blew up")
            from model_arena_cli.providers import ChatResult
            return ChatResult(text="FALSE", prompt_tokens=5, completion_tokens=1, ttft_ms=1, latency_ms=2)

    suite = tiny_suite(tmp_path, n=4)
    run = Runner(suite, [("px", "m1")], PricingRegistry.load(), RunConfig(concurrency=4, retries=0),
                 provider_factory=lambda p, **kw: Flaky()).run()
    assert len(run["attempts"]) == 4
    by_task = {a["task_id"]: a for a in run["attempts"]}
    assert by_task["t1"]["error"]["kind"] == "exception" and by_task["t1"]["passed"] is False
    assert all(by_task[t]["passed"] for t in ("t0", "t2", "t3"))
    m = run["summary"]["models"][0]
    assert m["errors"] == 1 and m["passed"] == 3 and m["pass_rate"] == 0.75


def test_long_output_truncated_and_unicode_preserved(tmp_path):
    long_text = "가" * 10000 + "FALSE"

    class Long:
        def complete(self, req):
            from model_arena_cli.providers import ChatResult
            return ChatResult(text=long_text, prompt_tokens=1, completion_tokens=1, ttft_ms=1, latency_ms=1)

    suite = tiny_suite(tmp_path, n=1)
    suite.tasks[0].grader = {"type": "contains", "any": ["FALSE"]}  # graded on the FULL output, not the truncated copy
    run = Runner(suite, [("px", "모델-α")], PricingRegistry.load(), RunConfig(retries=0, concurrency=1),
                 provider_factory=lambda p, **kw: Long()).run()
    att = run["attempts"][0]
    assert len(att["text"]) == 4000 and att["passed"] is True
    html = render_html(run)
    assert "모델-α" in html and "가" not in html  # text is not echoed into the report
    csv_text = to_csv(run, rows="matrix")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows[0]["model"].endswith("모델-α")
    assert "모델-α" in render_table(run)


def test_stale_embedded_summary_is_ignored_everywhere(tmp_path):
    suite = tiny_suite(tmp_path, n=2)
    run = Runner(suite, [("mock", "mock-strong")], PricingRegistry.load(), RunConfig(concurrency=1),
                 provider_factory=lambda p, **kw: __import__("model_arena_cli.providers", fromlist=["MockProvider"]).MockProvider()).run()
    # corrupt the embedded summary to simulate a stale cache
    run["summary"]["models"][0]["pass_rate"] = 0.123
    run["pareto"] = {"frontier": [], "dominated": [], "unpriced": []}
    table = render_table(run)
    assert "0.0%" in table or "100.0%" in table or "50.0%" in table
    html = render_html(run)
    assert "12.3%" not in html
    g = evaluate_gate(run, min_pass_rate=0.0)
    assert g["checks"][0]["value"] == 0.0  # recomputed from attempts (MockProvider got no mock answers), not the stale 0.123
    d = diff_runs(run, run)
    assert d["summary"]["regressions"] == 0
    # routing requires priced+complete models; mock-strong has pricing in the registry
    res = simulate_routes(run)
    assert res["n_tasks"] == 2


def test_empty_and_degenerate_runs_do_not_crash(tmp_path):
    empty = {"run_id": "e", "created_at": "x", "suite": {}, "config": {}, "models": [], "attempts": []}
    assert "0 models" in render_table(empty)
    assert "Model Arena report" in render_html(empty)
    assert to_csv(empty, rows="matrix") .startswith("model,provider,task")
    d = diff_runs(empty, empty)
    assert d["summary"]["regressions"] == 0
    # single attempt with error only
    run = {"run_id": "x", "created_at": "x", "suite": {"task_order": ["t1"], "task_categories": {"t1": "c"}},
           "config": {}, "models": [{"id": "p:m", "provider": "p", "model": "m", "priced": False, "pricing": None}],
           "attempts": [make_attempt("p:m", "t1", False, error={"message": "boom", "kind": "timeout",
                                                                 "status_code": None, "retryable": True})]}
    assert "!1" in render_table(run)
    html = render_html(run)
    assert "no price" in html and "no priced models" in html.lower() or "No priced models" in html
    g = evaluate_gate(run, min_pass_rate=0.0)
    assert g["passed"] is True  # pass rate 0.0 >= 0.0
    with pytest.raises(ConfigError):
        simulate_routes(run)


def test_pricing_and_suite_hostile_inputs(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"entries": [{"provider": "x", "model": "y", "input_per_mtok": "abc",
                                            "output_per_mtok": 1, "verified": False}]}), encoding="utf-8")
    with pytest.raises(ConfigError):
        PricingRegistry.load([bad])
    bad.write_text(json.dumps({"entries": [{"provider": "x", "model": "y", "input_per_mtok": 1,
                                            "output_per_mtok": 1, "verified": False, "cached_input_per_mtok": "z"}]}), encoding="utf-8")
    with pytest.raises(ConfigError):
        PricingRegistry.load([bad])
    bad.write_text(json.dumps({"entries": "nope"}), encoding="utf-8")
    with pytest.raises(ConfigError):
        PricingRegistry.load([bad])
    # deeply nested grader config does not hang
    nested = {"type": "weighted_composite", "components": [{"weight": 1, "grader": {"type": "exact", "expected": "x"}}]}
    for _ in range(25):
        nested = {"type": "weighted_composite", "components": [{"weight": 1, "grader": nested}]}
    p = tmp_path / "deep.json"
    p.write_text(json.dumps({"tasks": [{"id": "t", "category": "c", "prompt": "p", "grader": nested}]}), encoding="utf-8")
    deep = load_suite(str(p))  # deep (but finite) nesting is allowed
    assert deep.tasks[0].id == "t"
    # a grader nested beyond the recursion guard is rejected cleanly
    too_deep = {"type": "exact", "expected": "x"}
    for _ in range(1200):
        too_deep = {"type": "weighted_composite", "components": [{"weight": 1, "grader": too_deep}]}
    with pytest.raises((ConfigError, RecursionError)):
        from model_arena_cli.graders import validate_grader
        validate_grader(too_deep)
