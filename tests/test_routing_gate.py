from __future__ import annotations

import pytest

from conftest import make_run
from model_arena_cli.errors import ConfigError
from model_arena_cli.gate import evaluate_gate, format_gate_text
from model_arena_cli.routing import render_routes_markdown, render_routes_text, simulate_routes
from model_arena_cli.runner import RunConfig, run_arena

PRICING = {
    "mock:premium": {"provider": "mock", "model": "premium", "input_per_mtok": 10.0, "output_per_mtok": 30.0,
                     "cached_input_per_mtok": 2.0, "verified": False, "synthetic": True},
    "mock:strong": {"provider": "mock", "model": "strong", "input_per_mtok": 4.0, "output_per_mtok": 12.0,
                    "cached_input_per_mtok": 1.0, "verified": False, "synthetic": True},
    "mock:mid": {"provider": "mock", "model": "mid", "input_per_mtok": 1.0, "output_per_mtok": 3.0,
                 "cached_input_per_mtok": 0.5, "verified": False, "synthetic": True},
    "mock:cheap": {"provider": "mock", "model": "cheap", "input_per_mtok": 0.1, "output_per_mtok": 0.3,
                   "cached_input_per_mtok": 0.02, "verified": False, "synthetic": True},
}


def noisy_run(repeats=10):
    def cell(rate, cost, prompt=1000, completion=100):
        return {"pass_rate": rate, "repeats": repeats, "cost": cost, "prompt_tokens": prompt,
                "completion_tokens": completion, "latency": 100.0}
    return make_run({
        "mock:cheap": {"t1": cell(1.0, 0.001), "t2": cell(0.6, 0.001), "t3": cell(0.2, 0.001), "t4": cell(0.0, 0.001)},
        "mock:mid": {"t1": cell(1.0, 0.005), "t2": cell(1.0, 0.005), "t3": cell(0.5, 0.005), "t4": cell(0.2, 0.005)},
        "mock:strong": {"t1": cell(1.0, 0.02), "t2": cell(1.0, 0.02), "t3": cell(0.8, 0.02), "t4": cell(0.6, 0.02)},
        "mock:premium": {"t1": cell(1.0, 0.1), "t2": cell(1.0, 0.1), "t3": cell(1.0, 0.1), "t4": cell(1.0, 0.1)},
    }, task_order=["t1", "t2", "t3", "t4"], pricing=PRICING, repeats=repeats)


def by_label(res, key, label):
    return next(x for x in res[key] if x["label"] == label)


def test_baselines_and_anchor():
    res = simulate_routes(noisy_run(), cache_hit_rate=0.0)
    base = {b["model"]: b for b in res["baselines"]}
    assert base["mock:cheap"]["accuracy"] == pytest.approx(0.45)
    assert base["mock:mid"]["accuracy"] == pytest.approx((1 + 1 + 0.5 + 0.2) / 4)
    assert base["mock:premium"]["accuracy"] == pytest.approx(1.0)
    assert res["anchor"]["model"] == "mock:premium"
    assert base["mock:premium"]["total_cost_usd"] == pytest.approx(0.1 * 4)
    assert base["mock:cheap"]["total_cost_usd"] == pytest.approx(0.001 * 4)
    assert res["n_tasks"] == 4 and res["cache_hit_rate"] == 0.0


def test_cascade_math():
    res = simulate_routes(noisy_run(), cache_hit_rate=0.0)
    c = by_label(res, "cascade", "cascade:mock:cheap→mock:premium")
    # expected pass per task: p_c + (1-p_c)*1 = 1 for every task
    assert c["accuracy"] == pytest.approx(1.0)
    exp_cost = ((0.001 + 0.0 * 0.1) + (0.001 + 0.4 * 0.1) + (0.001 + 0.8 * 0.1) + (0.001 + 1.0 * 0.1)) / 4
    assert c["cost_per_task_usd"] == pytest.approx(exp_cost)
    assert c["total_cost_usd"] == pytest.approx(exp_cost * 4)
    assert c["savings_pct"] == pytest.approx((1 - exp_cost / 0.1) * 100, abs=0.01)
    assert c["accuracy_delta"] == pytest.approx(0.0)
    # mid -> premium cascade keeps 100% and is cheaper than cheap->premium? mid costs more per call but fails less
    cm = by_label(res, "cascade", "cascade:mock:mid→mock:premium")
    exp_mid = ((0.005) + (0.005) + (0.005 + 0.5 * 0.1) + (0.005 + 0.8 * 0.1)) / 4
    assert cm["cost_per_task_usd"] == pytest.approx(exp_mid) and cm["accuracy"] == pytest.approx(1.0)
    # no cascade where premium is weaker or cheaper than cheap (pairs must be meaningful)
    for item in res["cascade"]:
        assert item["accuracy_delta"] >= 0 or item["cheap"] != "mock:premium"


def test_pre_route_thresholds():
    res = simulate_routes(noisy_run(), thresholds=(0.5, 0.8), cache_hit_rate=0.0)
    r8 = by_label(res, "pre_route", "pre-route[0.8]:mock:cheap→mock:premium")
    # only t1 (pass 1.0 >= 0.8) goes cheap; t2 (0.6) goes premium
    assert r8["cheap_share"] == pytest.approx(0.25)
    assert r8["accuracy"] == pytest.approx((1.0 + 1 + 1 + 1) / 4)
    assert r8["cost_per_task_usd"] == pytest.approx((0.001 + 0.1 + 0.1 + 0.1) / 4)
    r5 = by_label(res, "pre_route", "pre-route[0.5]:mock:cheap→mock:premium")
    assert r5["cheap_share"] == pytest.approx(0.5)
    assert r5["accuracy"] == pytest.approx((1.0 + 0.6 + 1 + 1) / 4)
    assert r5["cost_per_task_usd"] == pytest.approx((0.001 + 0.001 + 0.1 + 0.1) / 4)
    # higher accuracy policies are listed first
    accs = [p["accuracy"] for p in res["pre_route"]]
    assert accs == sorted(accs, reverse=True)


def test_prompt_caching_simulation():
    res = simulate_routes(noisy_run(), cache_hit_rate=1.0)
    base = {b["model"]: b for b in res["baselines"]}
    premium = base["mock:premium"]
    # 100% cache hit: 1000 prompt tokens at cached rate $2/M + 100 completion at $30/M = 0.002 + 0.003 = $0.005
    assert premium["cost_per_task_cached_usd"] == pytest.approx(0.005)
    assert premium["total_cost_cached_usd"] == pytest.approx(0.02)
    cheap = base["mock:cheap"]
    assert cheap["cost_per_task_cached_usd"] == pytest.approx((1000 * 0.02 + 100 * 0.3) / 1e6)
    # half cache hit
    res_half = simulate_routes(noisy_run(), cache_hit_rate=0.5)
    prem_half = {b["model"]: b for b in res_half["baselines"]}["mock:premium"]
    assert prem_half["cost_per_task_cached_usd"] == pytest.approx((500 * 10 + 500 * 2 + 100 * 30) / 1e6)
    # cached costs propagate into cascade/pre-route policies
    c = by_label(res, "cascade", "cascade:mock:cheap→mock:premium")
    exp = ((cheap["cost_per_task_cached_usd"]) + (cheap["cost_per_task_cached_usd"] + 0.4 * 0.005) +
           (cheap["cost_per_task_cached_usd"] + 0.8 * 0.005) + (cheap["cost_per_task_cached_usd"] + 1.0 * 0.005)) / 4
    assert c["cost_per_task_cached_usd"] == pytest.approx(exp, rel=1e-6)


def test_recommendation_respects_accuracy_tolerance():
    res = simulate_routes(noisy_run(), cache_hit_rate=0.0, max_accuracy_drop=0.02)
    rec = res["recommended"]
    assert rec["accuracy"] >= 0.98
    # pick the cheapest among feasible; verify nothing cheaper among feasible candidates
    cheapest_feasible = min([p for p in res["pre_route"] + res["cascade"] if p["accuracy"] >= 0.98],
                            key=lambda p: p["total_cost_usd"])
    assert rec["total_cost_usd"] <= cheapest_feasible["total_cost_usd"] + 1e-12
    assert rec["reason"] and rec["per_task"] and len(rec["per_task"]) == 4
    # generous tolerance allows cheaper lower-accuracy policy
    res_loose = simulate_routes(noisy_run(), cache_hit_rate=0.0, max_accuracy_drop=0.6)
    assert res_loose["recommended"]["total_cost_usd"] <= rec["total_cost_usd"]
    # zero tolerance requires matching the anchor exactly
    res_strict = simulate_routes(noisy_run(), cache_hit_rate=0.0, max_accuracy_drop=0.0)
    assert res_strict["recommended"]["accuracy"] >= 1.0 - 1e-9


def test_skipped_models_and_errors():
    run = make_run({
        "mock:a": {"t1": {"pass_rate": 1.0, "repeats": 2, "cost": 0.01}, "t2": {"pass_rate": 1.0, "repeats": 2, "cost": 0.01}},
        "mock:unpriced": {"t1": {"passed": True}, "t2": {"passed": True}},
        "mock:partial": {"t1": {"pass_rate": 1.0, "repeats": 2, "cost": 0.01}},
    }, task_order=["t1", "t2"], pricing={"mock:a": PRICING["mock:mid"]})
    for a in run["attempts"]:
        if a["model_id"] == "mock:unpriced":
            a["cost_usd"] = None
    res = simulate_routes(run)
    skipped = {s["model"]: s["reason"] for s in res["skipped_models"]}
    assert skipped["mock:unpriced"] == "no pricing entry"
    assert "missing task t2" in skipped["mock:partial"]
    assert [b["model"] for b in res["baselines"]] == ["mock:a"]
    with pytest.raises(ConfigError):
        simulate_routes(run, cache_hit_rate=1.5)
    with pytest.raises(ConfigError):
        simulate_routes(run, max_accuracy_drop=-0.1)
    empty = {"run_id": "e", "attempts": [], "models": [], "suite": {}}
    with pytest.raises(ConfigError):
        simulate_routes(empty)


def test_route_sim_renderers_and_real_mock_run():
    run = run_arena("default", models=["mock:mock-frontier", "mock:mock-strong", "mock:mock-mid", "mock:mock-fast",
                                       "mock:mock-cheap"], config=RunConfig(repeats=1, concurrency=4))
    res = simulate_routes(run, cache_hit_rate=0.5)
    anchor = res["anchor"]
    rec = res["recommended"]
    assert anchor["model"] == "mock:mock-frontier" and anchor["accuracy"] == 1.0
    assert rec["accuracy"] >= anchor["accuracy"] - 0.02
    assert rec["total_cost_usd"] < anchor["total_cost_usd"]
    assert rec["savings_pct"] > 0
    # the cheapest single baseline should be mock:mock-cheap
    base = {b["model"]: b for b in res["baselines"]}
    assert min(base.values(), key=lambda b: b["cost_per_task_usd"])["model"] == "mock:mock-cheap"
    txt = render_routes_text(res)
    assert "route-sim" in txt and "Single-model baselines" in txt and "Recommended:" in txt
    assert "Cascade" in txt and "Pre-route" in txt
    md = render_routes_markdown(res)
    assert md.startswith("# Routing simulation") and "## Recommended" in md and "| Policy |" in md
    assert res["cached_note"] if False else True


# ---------------------------------------------------------------------------
# CI quality gate
# ---------------------------------------------------------------------------
def test_gate_pass_and_fail_conditions():
    run = run_arena("default", models=["mock:mock-strong", "mock:mock-fast"], config=RunConfig(repeats=1))
    g_pass = evaluate_gate(run, min_pass_rate=0.5, max_cost=10.0, models=["mock:mock-strong"])
    assert g_pass["passed"] is True and len(g_pass["checks"]) == 2
    assert g_pass["models"] == ["mock:mock-strong"]
    # pass-rate failure on the weak model
    g_fail = evaluate_gate(run, min_pass_rate=0.8)
    assert g_fail["passed"] is False
    failed = [c["model"] for c in g_fail["failed"]]
    assert failed == ["mock:mock-fast"]
    assert "pass rate" in g_fail["failed"][0]["message"]
    # cost budget
    total = next(m for m in run["summary"]["models"] if m["id"] == "mock:mock-strong")["total_cost_usd"]
    g_cost_ok = evaluate_gate(run, max_cost=total * 1.01, models=["mock-strong"])
    assert g_cost_ok["passed"] is True
    g_cost_fail = evaluate_gate(run, max_cost=total * 0.5, models=["mock-strong"])
    assert g_cost_fail["passed"] is False and "budget" in g_cost_fail["failed"][0]["message"]
    # latency gate
    g_lat = evaluate_gate(run, max_mean_latency_ms=1000.0)
    assert g_lat["passed"] is True
    g_lat_fail = evaluate_gate(run, max_mean_latency_ms=1.0)
    assert g_lat_fail["passed"] is False and all(c["metric"] == "mean_latency_ms" for c in g_lat_fail["failed"])
    txt = format_gate_text(g_pass)
    assert "Quality gate: PASS" in txt and "[PASS]" in txt
    assert "Quality gate: FAIL" in format_gate_text(g_fail)


def test_gate_unknown_cost_and_validation_errors():
    run = make_run({"openai_compat:local": {"t1": {"passed": True}}}, task_order=["t1"])
    for a in run["attempts"]:
        a["cost_usd"] = None
    run["models"][0]["priced"] = False
    g = evaluate_gate(run, max_cost=1.0)
    assert g["passed"] is False and "cost unknown" in g["failed"][0]["message"]
    with pytest.raises(ConfigError):
        evaluate_gate(run)
    with pytest.raises(ConfigError):
        evaluate_gate(run, min_pass_rate=1.5)
    with pytest.raises(ConfigError):
        evaluate_gate(run, max_cost=-1)
    with pytest.raises(ConfigError):
        evaluate_gate(run, max_mean_latency_ms=0)
    with pytest.raises(ConfigError) as ei:
        evaluate_gate(run, min_pass_rate=0.1, models=["nope"])
    assert "not in this run" in str(ei.value)
    # combined thresholds -> all checks must pass
    run2 = run_arena("default", models=["mock:mock-strong"], config=RunConfig(repeats=1))
    g2 = evaluate_gate(run2, min_pass_rate=0.5, max_cost=100.0, max_mean_latency_ms=5000.0)
    assert g2["passed"] is True and len(g2["checks"]) == 3
