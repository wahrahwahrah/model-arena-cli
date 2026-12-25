from __future__ import annotations

from conftest import make_attempt, make_run
from model_arena_cli.diff import diff_runs, render_diff_markdown, render_diff_text
from model_arena_cli.pareto import pareto_from_summary, pareto_frontier
from model_arena_cli.stats import percentile, summarize_run


def test_percentile_interpolation():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4
    assert percentile([10, 20, 30], 95) == 29.0
    assert percentile([1, None, 3], 50) == 2.0


def test_summarize_run_metrics():
    run = make_run({
        "mock:strong": {
            "t1": {"passed": True, "cost": 0.002, "latency": 100.0, "ttft": 20.0},
            "t2": {"passed": True, "cost": 0.004, "latency": 300.0, "ttft": 40.0},
            "t3": {"passed": False, "score": 0.25, "cost": 0.003, "latency": 200.0, "ttft": 30.0},
        },
        "mock:broken": {
            "t1": {"passed": False, "error": True, "latency": 0.0, "ttft": 0.0},
            "t2": {"passed": False, "error": True},
            "t3": {"passed": False, "error": True},
        },
    }, task_order=["t1", "t2", "t3"])
    s = summarize_run(run)
    strong = s["models"][0]
    assert strong["id"] == "mock:strong"
    assert strong["passed"] == 2 and strong["pass_rate"] == round(2 / 3, 6)
    assert strong["mean_score"] == round((1 + 1 + 0.25) / 3, 4)
    assert strong["total_cost_usd"] == 0.009
    assert strong["cost_per_task_usd"] == 0.003
    assert strong["cost_per_pass_usd"] == 0.0045
    assert strong["p50_latency_ms"] == 200.0 and strong["p95_latency_ms"] == 290.0
    assert strong["mean_ttft_ms"] == 30.0
    assert strong["total_tokens"] == 3 * 150
    broken = s["models"][1]
    assert broken["errors"] == 3 and broken["error_rate"] == 1.0 and broken["pass_rate"] == 0.0
    assert broken["cost_per_pass_usd"] is None
    assert broken["mean_latency_ms"] is None and broken["p95_latency_ms"] is None
    assert s["n_tasks"] == 3 and s["n_attempts"] == 6
    # task matrix
    assert [t["id"] for t in s["tasks"]] == ["t1", "t2", "t3"]
    cell = s["tasks"][1]["models"]["mock:strong"]
    assert cell["passed"] == 1 and cell["attempts"] == 1 and cell["mean_cost_usd"] == 0.004
    assert s["tasks"][0]["models"]["mock:broken"]["errors"] == 1


def test_summarize_repeats_partial_pass_rate_and_unpriced():
    run = make_run({"mock:mid": {"t1": {"pass_rate": 0.5, "repeats": 4, "cost": 0.01},
                                 "t2": {"pass_rate": 1.0, "repeats": 4, "cost": 0.01}}},
                   task_order=["t1", "t2"], repeats=4)
    s = summarize_run(run)
    m = s["models"][0]
    assert m["pass_rate"] == 0.75 and m["passed"] == 6
    assert m["cost_per_task_usd"] == round(0.08 / 2, 10)
    assert s["tasks"][0]["models"]["mock:mid"]["pass_rate"] == 0.5
    # unpriced model: costs None
    run2 = make_run({"openai_compat:local": {"t1": {"passed": True}}}, task_order=["t1"])
    for att in run2["attempts"]:
        att["cost_usd"] = None
    run2["models"][0]["priced"] = False
    m2 = summarize_run(run2)["models"][0]
    assert m2["total_cost_usd"] is None and m2["cost_per_task_usd"] is None and m2["cost_per_pass_usd"] is None
    assert m2["priced"] is False


def test_pareto_frontier_and_ties():
    points = [
        {"id": "A", "accuracy": 0.9, "cost": 0.01},
        {"id": "B", "accuracy": 0.8, "cost": 0.02},
        {"id": "C", "accuracy": 0.8, "cost": 0.005},
        {"id": "D", "accuracy": 0.95, "cost": 0.05},
        {"id": "E", "accuracy": 0.9, "cost": 0.01},  # exact tie with A -> dominated by id order
        {"id": "F", "accuracy": 0.5, "cost": None},  # unpriced
    ]
    res = pareto_frontier(points)
    assert [p["id"] for p in res["frontier"]] == ["C", "A", "D"]
    dom = {d["id"]: d["dominated_by"] for d in res["dominated"]}
    assert dom["B"] == ["A", "C", "E"]  # D is more accurate but also pricier
    assert "E" in dom and "A" in dom["E"]
    assert [u["id"] for u in res["unpriced"]] == ["F"]
    assert res["frontier"][0]["on_frontier"] is True
    # single point, zero cost
    one = pareto_frontier([{"id": "X", "accuracy": 1.0, "cost": 0.0}])
    assert [p["id"] for p in one["frontier"]] == ["X"]
    # nothing priced
    empty = pareto_frontier([{"id": "X", "accuracy": 1.0, "cost": None}])
    assert empty["frontier"] == [] and len(empty["unpriced"]) == 1


def test_pareto_from_summary_uses_cost_per_task():
    run = make_run({
        "mock:a": {"t1": {"passed": True, "cost": 0.001}},
        "mock:b": {"t1": {"passed": False, "cost": 0.0001}},
        "mock:c": {"t1": {"passed": True, "cost": 0.001}},
    }, task_order=["t1"])
    s = summarize_run(run)
    p = pareto_from_summary(s)
    ids = [x["id"] for x in p["frontier"]]
    assert ids == ["mock:b", "mock:a"]  # mock:c has same accuracy & cost as a, dominated by tie-break
    assert p["dominated"][0]["id"] == "mock:c"


def test_diff_detects_regressions_improvements_and_model_changes():
    a = make_run({
        "mock:strong": {"t1": {"passed": True, "cost": 0.01, "latency": 100}, "t2": {"passed": True, "cost": 0.01, "latency": 100},
                        "t3": {"passed": False, "cost": 0.01, "latency": 100}},
        "mock:old": {"t1": {"passed": True, "cost": 0.002, "latency": 50}},
    }, task_order=["t1", "t2", "t3"])
    b = make_run({
        "mock:strong": {"t1": {"passed": False, "cost": 0.015, "latency": 140}, "t2": {"passed": True, "cost": 0.01, "latency": 100},
                        "t3": {"passed": True, "cost": 0.01, "latency": 100}},
        "mock:new": {"t1": {"passed": True, "cost": 0.001, "latency": 30}},
    }, task_order=["t1", "t2", "t3"])
    d = diff_runs(a, b)
    assert d["models_added"] == ["mock:new"] and d["models_removed"] == ["mock:old"]
    assert d["summary"]["regressions"] == 1 and d["summary"]["improvements"] == 1 and d["summary"]["unchanged"] == 1
    reg = d["regressions"][0]
    assert reg["model"] == "mock:strong" and reg["task"] == "t1" and reg["pass_rate_delta"] == -1.0
    imp = d["improvements"][0]
    assert imp["task"] == "t3" and imp["pass_rate_delta"] == 1.0
    md = {m["model"]: m for m in d["model_deltas"]}
    assert md["mock:strong"]["status"] == "regressed"
    assert md["mock:strong"]["pass_rate_delta"] == 0.0  # model-level pass rate unchanged (1 of 3 each)
    assert md["mock:strong"]["cost_per_task_delta_usd"] == round(0.005 / 3, 10)
    assert md["mock:strong"]["p95_latency_delta_ms"] == 36.0
    assert md["mock:new"]["status"] == "added" and md["mock:old"]["status"] == "removed"
    txt = render_diff_text(d)
    assert "regressions: 1" in txt and "mock:strong" in txt and "t1" in txt
    md_txt = render_diff_markdown(d)
    assert md_txt.startswith("# Arena diff") and "| Model | Status |" in md_txt and "## Regressions (1)" in md_txt
    # threshold suppresses small deltas
    d2 = diff_runs(a, b, threshold=1.1)
    assert d2["summary"]["regressions"] == 0 and d2["summary"]["improvements"] == 0


def test_diff_flags_suite_change_error_spike_and_threshold():
    a = make_run({"mock:m": {"t1": {"pass_rate": 1.0, "repeats": 4, "cost": 0.01},
                             "t2": {"pass_rate": 1.0, "repeats": 4, "cost": 0.01}}}, task_order=["t1", "t2"])
    b = make_run({"mock:m": {"t1": {"pass_rate": 0.75, "repeats": 4, "cost": 0.01},
                             "t2": {"pass_rate": 1.0, "repeats": 4, "cost": 0.01}}}, task_order=["t1", "t2"])
    d = diff_runs(a, b, threshold=0.3)
    assert d["summary"]["regressions"] == 0  # 0.25 drop below threshold 0.3
    assert d["model_deltas"][0]["status"] == "unchanged"
    d0 = diff_runs(a, b)
    assert d0["summary"]["regressions"] == 1 and d0["regressions"][0]["pass_rate_delta"] == -0.25
    # error spike -> model regressed even when pass rate is similar
    c = make_run({"mock:m": {
        "t1": {"passed": True, "cost": 0.01}, "t2": {"passed": True, "cost": 0.01},
        "t3": {"passed": True, "cost": 0.01}, "t4": {"passed": True, "cost": 0.01}}}, task_order=["t1", "t2", "t3", "t4"])
    e = make_run({"mock:m": {
        "t1": {"passed": True, "cost": 0.01}, "t2": {"error": True}, "t3": {"error": True},
        "t4": {"passed": True, "cost": 0.01}}}, task_order=["t1", "t2", "t3", "t4"])
    de = diff_runs(c, e)
    md = de["model_deltas"][0]
    assert md["status"] == "regressed" and md["error_rate_delta"] == 0.5
    # different suite sha -> suite_changed
    b["suite"]["sha256"] = "different"
    assert diff_runs(a, b)["suite_changed"] is True
    # fewer models / tasks
    f = make_run({"mock:m": {"t1": {"passed": True}, "t2": {"passed": True}, "t3": {"passed": True}}},
                 task_order=["t1", "t2", "t3"])
    dt = diff_runs(a, f)
    assert dt["tasks_added"] == ["t3"]
