from __future__ import annotations

import json

import pytest

from model_arena_cli.errors import ConfigError, SuiteError
from model_arena_cli.pricing import PricingRegistry, Usage, estimate_cost
from model_arena_cli.suite import MOCK_TIERS, load_suite


# ---------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------
def test_builtin_registry_provenance_and_shape():
    reg = PricingRegistry.load()
    entries = reg.entries()
    assert len(entries) >= 15
    assert reg.updated_at == "2026-12-25"
    providers = {e.provider for e in entries}
    assert {"grok", "openai", "anthropic", "mock"} <= providers
    for e in entries:
        assert e.input_per_mtok >= 0 and e.output_per_mtok >= 0
        if e.provider != "mock":
            assert e.verified is True, e.key
            assert e.source_url and e.source_url.startswith("https://"), e.key
            assert e.source_note and e.fetched_at == "2026-12-25"
        else:
            assert e.verified is False and e.synthetic is True
            assert "SYNTHETIC" in e.source_note
    # spot check real vendor prices captured from the pricing pages on 2026-12-25
    assert reg.get("openai", "gpt-6.1-terra").input_per_mtok == 1.0
    assert reg.get("openai", "gpt-6.1-terra").output_per_mtok == 5.0
    assert reg.get("openai", "gpt-6.1-terra").cached_input_per_mtok == 0.05
    assert reg.get("anthropic", "CLAUDE-HAIKU-5.5").input_per_mtok == 0.1  # case-insensitive
    grok = reg.get("grok", "grok-4.7")
    assert grok.input_per_mtok == 2.0 and grok.output_per_mtok == 6.0 and grok.cached_input_per_mtok is None
    assert reg.get("openai", "does-not-exist") is None
    assert reg.get("GROK", "grok-4.7").provider == "grok"


def test_verified_only_filter():
    reg = PricingRegistry.load()
    only = reg.list(verified_only=True)
    assert only and all(e.verified for e in only)
    assert all(e.provider != "mock" for e in only)
    oai = reg.list(provider="openai")
    assert {e.model for e in oai} == {"gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"}


def test_override_file_replaces_and_extends(tmp_path):
    override = tmp_path / "pricing.local.json"
    override.write_text(json.dumps({"entries": [
        {"provider": "openai", "model": "gpt-6.1-terra", "input_per_mtok": 0.5, "output_per_mtok": 2.5,
         "cached_input_per_mtok": 0.02, "verified": False, "source_note": "negotiated enterprise rate"},
        {"provider": "openai_compat", "model": "llama3", "input_per_mtok": 0, "output_per_mtok": 0,
         "verified": True, "source_note": "local model, no API cost"},
    ]}), encoding="utf-8")
    reg = PricingRegistry.load([override])
    terra = reg.get("openai", "gpt-6.1-terra")
    assert terra.input_per_mtok == 0.5 and terra.verified is False
    assert terra.source_note == "negotiated enterprise rate"
    assert reg.get("openai_compat", "llama3").output_per_mtok == 0
    assert reg.get("openai", "gpt-6-luna") is not None  # builtin entries kept


def test_pricing_bad_files_raise(tmp_path):
    with pytest.raises(ConfigError):
        PricingRegistry.load([tmp_path / "missing.json"])
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        PricingRegistry.load([bad])
    bad.write_text(json.dumps({"entries": [{"provider": "x"}]}), encoding="utf-8")
    with pytest.raises(ConfigError) as ei:
        PricingRegistry.load([bad])
    assert "missing required field" in str(ei.value)
    bad.write_text(json.dumps({"entries": [{"provider": "x", "model": "y", "input_per_mtok": -1,
                                            "output_per_mtok": 1, "verified": False}]}), encoding="utf-8")
    with pytest.raises(ConfigError):
        PricingRegistry.load([bad])
    bad.write_text(json.dumps({"no_entries": True}), encoding="utf-8")
    with pytest.raises(ConfigError):
        PricingRegistry.load([bad])


def test_estimate_cost_formula():
    reg = PricingRegistry.load()
    terra = reg.get("openai", "gpt-6.1-terra")  # 1.0 / 5.0 / cached 0.05
    assert estimate_cost(Usage(1000, 500, 0), terra) == pytest.approx((1000 * 1.0 + 500 * 5.0) / 1e6)
    assert estimate_cost(Usage(1000, 500, 400), terra) == pytest.approx((600 * 1.0 + 400 * 0.05 + 500 * 5.0) / 1e6)
    # cached tokens above prompt size are clamped
    assert estimate_cost(Usage(100, 10, 999), terra) == pytest.approx((100 * 0.05 + 10 * 5.0) / 1e6)
    # no cached rate => input rate used for cached tokens
    grok = reg.get("grok", "grok-4.7")
    assert estimate_cost(Usage(1000, 100, 500), grok) == pytest.approx((1000 * 2.0 + 100 * 6.0) / 1e6)
    # zero price (local model) => 0.0 not None
    from model_arena_cli.pricing import PricingEntry
    free = PricingEntry("openai_compat", "local", 0.0, 0.0, verified=True)
    assert estimate_cost(Usage(10000, 10000), free) == 0.0
    # unknown model => None (never invent a price)
    assert estimate_cost(Usage(100, 100), None) is None


# ---------------------------------------------------------------------------
# suite loading / validation
# ---------------------------------------------------------------------------
def test_default_suite_loads_and_validates():
    s = load_suite("default")
    assert s.name == "default" and s.version == "1.0"
    assert len(s.tasks) == 15
    assert len({t.id for t in s.tasks}) == 15
    cats = s.categories()
    assert {"math", "extraction", "code", "instruction", "sql", "knowledge"} <= set(cats)
    grader_types = {t.grader["type"] for t in s.tasks}
    assert {"numeric_tolerance", "exact", "regex", "contains", "json_schema", "code_syntax",
            "weighted_composite"} <= grader_types
    assert len(s.sha256) == 64 and s.sha256 == load_suite("default").sha256
    for t in s.tasks:
        assert t.messages()[-1] == {"role": "user", "content": t.prompt}
        # every task has mock answers for all tiers
        for tier in MOCK_TIERS:
            assert t.mock_answer(tier)
        # correct answers pass the grader, wrong answers do not
        from model_arena_cli.graders import grade
        good = grade(t.grader, t.mock["answers"]["correct"])
        bad = grade(t.grader, t.mock["answers"]["wrong"])
        assert good.passed, (t.id, good.detail)
        assert not bad.passed, (t.id, bad.detail)


def test_mock_tier_pass_pattern():
    s = load_suite("default")
    counts = {tier: sum(1 for t in s.tasks if __import__("model_arena_cli.graders", fromlist=["grade"]).grade(t.grader, t.mock_answer(tier)).passed)
              for tier in MOCK_TIERS}
    assert counts["perfect"] == 15
    assert counts["accurate"] == 13
    assert counts["good"] == 11
    assert counts["partial"] == 8
    assert counts["basic"] == 6
    assert counts["weak"] == 3


def write_suite(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


GOOD_TASK = {"id": "t1", "category": "x", "prompt": "p", "grader": {"type": "exact", "expected": "a"},
             "mock": {"answers": {"correct": "a", "wrong": "b"},
                      "tiers": {t: ("correct" if t == "perfect" else "wrong") for t in MOCK_TIERS}}}


def test_custom_suite_and_validation_errors(tmp_path):
    ok = write_suite(tmp_path / "ok.json", {"name": "c", "version": "1", "tasks": [GOOD_TASK]})
    s = load_suite(ok)
    assert s.tasks[0].id == "t1" and s.tasks[0].mock_answer("perfect") == "a" and s.tasks[0].mock_answer("weak") == "b"
    assert s.tasks[0].mock_answer("unknown-tier") == "b"  # unknown tier downgrades to weakest
    for bad_data, needle in [
        ({"tasks": []}, "no tasks"),
        ({"tasks": "x"}, "no tasks"),
        ({"name": "x"}, "no tasks"),
    ]:
        p = write_suite(tmp_path / "bad.json", bad_data)
        with pytest.raises(SuiteError) as ei:
            load_suite(p)
        assert needle in str(ei.value)
    # duplicate ids
    p = write_suite(tmp_path / "dup.json", {"tasks": [GOOD_TASK, GOOD_TASK]})
    with pytest.raises(SuiteError) as ei:
        load_suite(p)
    assert "duplicate" in str(ei.value)
    # missing prompt / grader
    with pytest.raises(SuiteError):
        load_suite(write_suite(tmp_path / "np.json", {"tasks": [dict(GOOD_TASK, prompt="")]}))
    with pytest.raises(SuiteError):
        load_suite(write_suite(tmp_path / "ng.json", {"tasks": [dict(GOOD_TASK, grader={"type": "regex", "pattern": "("})]}))
    # bad mock tier
    with pytest.raises(SuiteError) as ei:
        load_suite(write_suite(tmp_path / "tier.json", {"tasks": [dict(GOOD_TASK, mock={"tiers": {"god": "x"}})]}))
    assert "unknown mock tier" in str(ei.value)
    # not json / missing
    (tmp_path / "broken.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(SuiteError):
        load_suite(str(tmp_path / "broken.json"))
    with pytest.raises(SuiteError):
        load_suite(str(tmp_path / "nope.json"))
    with pytest.raises(SuiteError):
        load_suite("no-such-suite")


def test_mock_answer_tier_fallback_order():
    from model_arena_cli.suite import Task
    t = Task(id="t", category="c", prompt="p", grader={"type": "exact", "expected": "a"},
             mock={"answers": {"good_ans": "G"}, "tiers": {"partial": "good_ans", "weak": "W"}})
    assert t.mock_answer("perfect") == "G"   # falls forward to next available tier
    assert t.mock_answer("good") == "G"
    assert t.mock_answer("partial") == "G"
    assert t.mock_answer("basic") == "W"  # 'basic' is weaker than 'partial' -> falls to 'weak' 
    assert t.mock_answer("weak") == "W"
    t2 = Task(id="t2", category="c", prompt="p", grader={"type": "exact", "expected": "a"}, mock={})
    assert t2.mock_answer("perfect") == "MOCK_ANSWER"
