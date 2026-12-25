from __future__ import annotations

import json

import pytest

from conftest import FakeTransport, json_response, sse
from model_arena_cli.errors import ConfigError, ProviderError
from model_arena_cli.pricing import PricingRegistry
from model_arena_cli.providers import ChatResult, MockProvider, OpenAICompatibleProvider, make_provider
from model_arena_cli.runner import (RunConfig, Runner, build_model_entries, resolve_model_specs, run_arena)
from model_arena_cli.suite import load_suite


def attempt_keys(run):
    return sorted((a["model_id"], a["task_id"], a["repeat"], a["attempt"], a["passed"], round(a["score"], 4))
                  for a in run["attempts"])


def test_default_mock_run_end_to_end():
    cfg = RunConfig(repeats=2, concurrency=2)
    run = run_arena("default", models=["mock:mock-strong", "mock:mock-fast"], config=cfg)
    assert run["schema_version"] == "1.0" and run["run_id"].startswith("run-")
    assert run["suite"]["name"] == "default" and run["suite"]["tasks"] == 15
    assert len(run["suite"]["task_order"]) == 15
    assert len(run["attempts"]) == 2 * 15 * 2
    assert [m["id"] for m in run["models"]] == ["mock:mock-strong", "mock:mock-fast"]
    assert all(m["priced"] and m["pricing"]["synthetic"] for m in run["models"])
    s = run["summary"]
    by_id = {m["id"]: m for m in s["models"]}
    assert by_id["mock:mock-strong"]["pass_rate"] == pytest.approx(13 / 15, abs=1e-6)
    assert by_id["mock:mock-fast"]["pass_rate"] == pytest.approx(8 / 15, abs=1e-6)
    assert by_id["mock:mock-strong"]["errors"] == 0
    assert by_id["mock:mock-strong"]["total_cost_usd"] > by_id["mock:mock-fast"]["total_cost_usd"]
    assert by_id["mock:mock-strong"]["mean_ttft_ms"] < by_id["mock:mock-strong"]["mean_latency_ms"]
    assert len(s["tasks"]) == 15
    front = [p["id"] for p in run["pareto"]["frontier"]]
    assert "mock:mock-fast" in front and "mock:mock-strong" in front
    json.dumps(run)  # serialisable
    # determinism (ignoring timestamps/run_id)
    run2 = run_arena("default", models=["mock:mock-strong", "mock:mock-fast"], config=RunConfig(repeats=2, concurrency=1))
    assert attempt_keys(run) == attempt_keys(run2)
    assert [(m["id"], m["pass_rate"], m["total_cost_usd"]) for m in run["summary"]["models"]] == \
           [(m["id"], m["pass_rate"], m["total_cost_usd"]) for m in run2["summary"]["models"]]


def test_run_arena_default_models_are_mock():
    run = run_arena("default", models=None, config=RunConfig(repeats=1, concurrency=4))
    ids = [m["id"] for m in run["models"]]
    assert ids == ["mock:mock-strong", "mock:mock-mid", "mock:mock-fast", "mock:mock-cheap"]
    assert len(run["attempts"]) == 4 * 15


def test_resolve_specs_and_entries():
    specs = resolve_model_specs(["mock:mock-strong", "mock-strong", "mock:mock-strong", "openai:gpt-6.1-terra"], None)
    assert specs == [("mock", "mock-strong"), ("openai", "gpt-6.1-terra")]
    reg = PricingRegistry.load()
    entries = build_model_entries(specs + [("openai", "no-such-model")], reg)
    assert entries[0]["priced"] and entries[1]["pricing"]["verified"] is True
    assert entries[2]["priced"] is False and entries[2]["pricing"] is None
    with pytest.raises(ConfigError):
        resolve_model_specs([], None)


class ScriptedProvider:
    """Test provider that replays a per-model script of results/errors."""

    def __init__(self, scripts):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.requests = []

    def complete(self, req):
        self.requests.append(req)
        script = self.scripts.get(req.model)
        item = script.pop(0) if script else (req.meta.get("mock_answer") or "ok")
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ChatResult):
            return item
        return ChatResult(text=item, prompt_tokens=100, completion_tokens=20, ttft_ms=5.0, latency_ms=20.0,
                          model=req.model)


def test_retry_transient_then_success_with_backoff_and_retry_after():
    script = ScriptedProvider({"m1": [
        ProviderError("HTTP 429", 429, True, "rate_limit"),
        ProviderError("timed out", None, True, "timeout"),
        "FALSE",  # task exact_flag expects FALSE
    ]})
    sleeps = []
    suite = load_suite("default")
    # keep only the exact_flag task to make expectations simple
    suite.tasks = [t for t in suite.tasks if t.id == "exact_flag"]
    reg = PricingRegistry.load()
    cfg = RunConfig(repeats=1, retries=2, retry_backoff_s=0.1, concurrency=1, stream=False)
    runner = Runner(suite, [("providerX", "m1")], reg, cfg, provider_factory=lambda p, **kw: script,
                    sleep_fn=sleeps.append)
    # retry_after on the 429 error
    setattr(script.scripts["m1"][0], "retry_after", 0.7)
    run = runner.run()
    attempts = run["attempts"]
    assert [a["attempt"] for a in attempts] == [1, 2, 3]
    assert attempts[0]["error"]["kind"] == "rate_limit" and attempts[1]["error"]["kind"] == "timeout"
    assert attempts[2]["error"] is None and attempts[2]["passed"] is True and attempts[2]["score"] == 1.0
    assert sleeps == [0.7, 0.2]  # retry_after honoured, then exponential backoff 0.1 * 2^1
    m = run["summary"]["models"][0]
    assert m["pass_rate"] == pytest.approx(1 / 3)
    assert m["errors"] == 2 and m["avg_attempts"] == 3.0
    assert m["cost_per_task_usd"] is None or m["cost_per_task_usd"] >= 0  # failed attempts carry no cost
    # unpriced provider => costs None
    assert m["priced"] is False and m["total_cost_usd"] is None
    assert run["pareto"]["frontier"] == [] and len(run["pareto"]["unpriced"]) == 1


def test_retries_exhausted_and_non_retryable_stops_immediately():
    script = ScriptedProvider({"m1": [ProviderError("500", 500, True, "server_error"),
                                      ProviderError("500", 500, True, "server_error"),
                                      ProviderError("500", 500, True, "server_error")],
                               "m2": [ProviderError("401", 401, False, "auth")]})
    suite = load_suite("default")
    suite.tasks = [t for t in suite.tasks if t.id == "exact_flag"]
    cfg = RunConfig(retries=1, retry_backoff_s=0.0, concurrency=1)
    runner = Runner(suite, [("providerX", "m1"), ("providerX", "m2")], PricingRegistry.load(), cfg,
                    provider_factory=lambda p, **kw: script, sleep_fn=lambda s: None)
    run = runner.run()
    m1 = [a for a in run["attempts"] if a["model_id"] == "providerX:m1"]
    m2 = [a for a in run["attempts"] if a["model_id"] == "providerX:m2"]
    assert len(m1) == 2 and all(a["error"] for a in m1)  # 1 initial + 1 retry
    assert len(m2) == 1 and m2[0]["error"]["kind"] == "auth"  # non-retryable: no retry
    assert run["summary"]["models"][0]["pass_rate"] == 0.0
    assert run["summary"]["models"][0]["errors"] == 2


def test_unexpected_exception_is_recorded_not_raised():
    script = ScriptedProvider({"m1": [RuntimeError("kaboom"), "FALSE"]})
    suite = load_suite("default")
    suite.tasks = [t for t in suite.tasks if t.id == "exact_flag"]
    runner = Runner(suite, [("px", "m1")], PricingRegistry.load(), RunConfig(retries=3, concurrency=1),
                    provider_factory=lambda p, **kw: script, sleep_fn=lambda s: None)
    run = runner.run()
    assert len(run["attempts"]) == 1
    a = run["attempts"][0]
    assert a["error"]["kind"] == "exception" and "kaboom" in a["error"]["message"]
    assert a["passed"] is False


def test_provider_requests_respect_task_overrides_and_system_prompt(tmp_path):
    inst = ScriptedProvider({})
    suite_path = tmp_path / "s.json"
    suite_path.write_text(json.dumps({"name": "s", "defaults": {"max_tokens": 111, "temperature": 0.3}, "tasks": [
        {"id": "a", "category": "c", "prompt": "P1", "system": "SYS", "max_tokens": 222, "temperature": 0.9,
         "grader": {"type": "exact", "expected": "ok"}},
        {"id": "b", "category": "c", "prompt": "P2", "grader": {"type": "exact", "expected": "ok"}},
    ]}), encoding="utf-8")
    suite = load_suite(str(suite_path))
    cfg = RunConfig(max_tokens=999, repeats=1, concurrency=1)  # temperature None -> suite default 0.3
    runner = Runner(suite, [("px", "m1")], PricingRegistry.load(), cfg, provider_factory=lambda p, **kw: inst)
    run = runner.run()
    ra, rb = inst.requests
    assert ra.max_tokens == 222 and ra.temperature == 0.9 and ra.messages[0] == {"role": "system", "content": "SYS"}
    assert rb.max_tokens == 111 and rb.temperature == 0.3 and len(rb.messages) == 1
    assert ra.meta["task_id"] == "a" and rb.meta["task_id"] == "b"
    assert len(run["attempts"]) == 2
    # explicit CLI/config temperature overrides suite defaults but not task overrides
    inst2 = ScriptedProvider({})
    runner2 = Runner(suite, [("px", "m1")], PricingRegistry.load(), RunConfig(temperature=0.7, repeats=1, concurrency=1),
                     provider_factory=lambda p, **kw: inst2)
    runner2.run()
    assert inst2.requests[0].temperature == 0.9  # task wins
    assert inst2.requests[1].temperature == 0.7  # config wins over suite default


def test_real_openai_compat_provider_through_runner_with_fake_transport():
    chunks_ok = sse([{"choices": [{"delta": {"content": "FALSE"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 1}},
                     "data: [DONE]\n"])
    t = FakeTransport(streams=[chunks_ok])
    suite = load_suite("default")
    suite.tasks = [t_ for t_ in suite.tasks if t_.id == "exact_flag"]

    def factory(provider, **kw):
        return OpenAICompatibleProvider(provider, "http://example.invalid/v1", "k", transport=t)

    runner = Runner(suite, [("openai_compat", "local-model")], PricingRegistry.load(), RunConfig(stream=True),
                    provider_factory=factory)
    run = runner.run()
    a = run["attempts"][0]
    assert a["passed"] is True and a["cost_usd"] is None  # no pricing entry => unknown cost
    assert a["prompt_tokens"] == 50 and a["completion_tokens"] == 1
    assert run["models"][0]["priced"] is False
    assert t.stream_requests[0]["body"]["stream"] is True


def test_mock_provider_shared_instance_and_meta():
    mock = MockProvider()
    suite = load_suite("default")
    suite.tasks = [t for t in suite.tasks if t.id == "exact_flag"]
    runner = Runner(suite, [("mock", "mock-frontier")], PricingRegistry.load(), RunConfig(),
                    provider_factory=lambda p, **kw: mock)
    run = runner.run()
    assert run["attempts"][0]["passed"] is True
    assert mock.calls[0].meta["mock_answer"] == "FALSE"
    assert run["summary"]["models"][0]["verified_pricing"] is False
    assert run["summary"]["models"][0]["synthetic_pricing"] is True


def test_runner_config_validation():
    suite = load_suite("default")
    reg = PricingRegistry.load()
    for cfg in (RunConfig(repeats=0), RunConfig(retries=-1), RunConfig(concurrency=0)):
        with pytest.raises(ConfigError):
            Runner(suite, [("mock", "mock-strong")], reg, cfg)
    with pytest.raises(ConfigError):
        make_provider("grok", api_key=None) if not __import__("os").environ.get("XAI_API_KEY") else (_ for _ in ()).throw(ConfigError("x"))
