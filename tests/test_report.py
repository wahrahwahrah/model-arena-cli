from __future__ import annotations

import copy
import csv
import io
import json
import re

import pytest

from conftest import make_run
from model_arena_cli.report import (_fmt_tick, _nice_ticks, render_html, render_markdown, render_table,
                                   to_csv, write_report)
from model_arena_cli.runner import RunConfig, run_arena


@pytest.fixture(scope="module")
def demo_run():
    return run_arena("default", models=["mock:mock-frontier", "mock:mock-strong", "mock:mock-mid", "mock:mock-mid-plus",
                                        "mock:mock-fast", "mock:mock-cheap", "mock:mock-weak"],
                     config=RunConfig(repeats=1, concurrency=4))


def test_render_table_contents(demo_run):
    text = render_table(demo_run)
    assert "Arena results" in text and "suite default v1.0 (15 tasks)" in text
    assert "mock:mock-frontier" in text and "100.0%" in text
    assert "Pareto frontier" in text and "dominated: mock:mock-mid-plus" in text
    assert "Task matrix" in text and "✓" in text and "✗" in text
    assert "synthetic" in text
    assert "mock-mid-plus" in text
    # no matrix option
    short = render_table(demo_run, show_matrix=False)
    assert "Task matrix" not in short


def test_render_markdown_contents(demo_run):
    md = render_markdown(demo_run)
    assert md.startswith("# Model Arena report")
    assert "## Summary" in md and "## Pareto frontier" in md and "## Task matrix" in md
    assert "| `mock:mock-frontier` | 100.0% |" in md
    assert "Dominated: `mock:mock-mid-plus`" in md
    assert "| `code_syntax_class` | code |" in md


def test_csv_matrix_and_summary(demo_run):
    text = to_csv(demo_run, rows="matrix")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 7 * 15
    assert set(rows[0].keys()) == {"model", "provider", "task", "category", "attempts", "passed", "pass_rate",
                                   "mean_score", "mean_latency_ms", "mean_cost_usd", "errors"}
    frontier_row = next(r for r in rows if r["model"] == "mock:mock-frontier" and r["task"] == "code_syntax_class")
    assert frontier_row["passed"] == "1" and frontier_row["pass_rate"] == "1.0"
    summary = list(csv.DictReader(io.StringIO(to_csv(demo_run, rows="summary"))))
    assert len(summary) == 7
    assert "cost_per_pass_usd" in summary[0] and "on_pareto_frontier" in summary[0]
    front = [r["model"] for r in summary if r["on_pareto_frontier"] == "True"]
    assert "mock:mock-frontier" in front and "mock:mock-mid-plus" not in front


def test_html_report_self_contained_and_complete(demo_run):
    html = render_html(demo_run)
    assert html.startswith("<!DOCTYPE html>")
    assert re.search(r'(?:src|href)="https?://', html) is None
    assert "@import" not in html and re.search(r"<link[\s>]", html) is None
    assert html.count("<svg") == 1 and "</svg>" in html
    assert "<path d=" in html  # Pareto staircase
    assert html.count('class="matrix-cell') == 7 * 15
    assert html.count('class="fcard"') == 6  # frontier size
    assert "Accuracy vs cost" in html and "Task pass matrix" in html and "Pareto frontier" in html
    assert "synthetic mock pricing" in html  # provenance note for mock models
    # embedded data is valid JSON and matches summary
    m = re.search(r'<script id="run-data" type="application/json">(.*?)</script>', html, re.S)
    data = json.loads(m.group(1).replace("<\\/", "</"))
    assert data["run_id"] == demo_run["run_id"]
    assert len(data["summary"]["models"]) == 7 and len(data["pareto"]["frontier"]) == 6
    # every model gets a colour-coded dot in the matrix header
    for mid in [m_["id"] for m_ in demo_run["summary"]["models"]]:
        assert mid.split(":", 1)[1] in html


def test_html_escapes_model_names_and_suite_metadata():
    run = make_run({"evil:</script><script>alert(1)</script>": {"t1": {"passed": True, "cost": 0.01}}},
                   task_order=["t1"])
    run["suite"]["name"] = "<b>suite</b>"
    html = render_html(run)
    payload = re.search(r'<script id="run-data" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert "</script>" not in payload
    assert "<script>alert(1)</script>" not in html
    assert "&lt;b&gt;suite&lt;/b&gt;" in html
    json.loads(payload.replace("<\\/", "</"))  # still valid JSON


def test_html_unpriced_and_empty_edge_cases():
    run = make_run({"openai_compat:local": {"t1": {"passed": True}}}, task_order=["t1"])
    for a in run["attempts"]:
        a["cost_usd"] = None
    run["models"][0]["priced"] = False
    html = render_html(run)
    assert "No priced models" in html or "no price" in html
    assert html.count('class="matrix-cell') == 1
    run0 = {"run_id": "empty", "created_at": "x", "suite": {"name": "s", "version": "0"}, "config": {},
            "models": [], "attempts": []}
    html0 = render_html(run0)
    assert "Model Arena report" in html0
    assert "No priced models" in html0
    table0 = render_table(run0)
    assert "0 models" in table0


def test_reports_recompute_missing_summary(demo_run):
    run = copy.deepcopy(demo_run)
    run.pop("summary")
    run.pop("pareto")
    html = render_html(run)
    assert "mock:mock-frontier" in html
    assert "Task matrix" in render_table(run)


def test_html_with_gate_section():
    run = make_run({"mock:a": {"t1": {"passed": True, "cost": 0.01}}}, task_order=["t1"])
    run["gate"] = {"passed": False, "checks": [
        {"model": "mock:a", "metric": "pass_rate", "op": ">=", "value": 1.0, "threshold": 1.1, "passed": False,
         "message": "mock:a: pass rate 100.0% < required 110.0%"}]}
    html = render_html(run)
    assert "CI quality gate" in html and "gate-fail" in html and "[FAIL]" not in html and "mock:a: pass rate" in html


def test_write_report_formats(tmp_path, demo_run):
    for name, needle in [("r.html", "<!DOCTYPE html>"), ("r.md", "# Model Arena report"),
                         ("r.csv", "model,provider,task"), ("r.json", '"run_id"'), ("r.txt", "Arena results")]:
        p = tmp_path / name
        text = write_report(demo_run, str(p))
        assert p.exists() and angle_in(text, needle)
    p = tmp_path / "forced.csv"
    write_report(demo_run, str(p), fmt="csv")
    assert p.read_text(encoding="utf-8").startswith("model,provider,task")
    p2 = tmp_path / "nested" / "deep" / "out.html"
    write_report(demo_run, str(p2))
    assert p2.exists()


def angle_in(text, needle):
    return needle in text


def test_tick_helpers():
    assert _fmt_tick(0) == "$0"
    assert _fmt_tick(2) == "$2"
    assert _fmt_tick(0.0001) == "$0.0001"
    ticks = _nice_ticks(0.000001, 0.01)
    assert ticks == sorted(ticks) and all(1e-6 <= t <= 0.01 for t in ticks)
    assert len(ticks) <= 6
