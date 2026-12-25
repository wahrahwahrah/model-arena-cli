from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli(*args, cwd=None, env_extra=None, timeout=180):
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    for k in ("XAI_API_KEY", "GROK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
              "OPENAI_COMPAT_API_KEY", "OPENAI_COMPAT_BASE_URL", "ARENA_PRICING"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, "-m", "model_arena_cli", *args], capture_output=True, text=True,
                          cwd=cwd or ROOT, env=env, timeout=timeout)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    d = tmp_path_factory.mktemp("arena_cli")
    r = run_cli("run", "--models", "mock:mock-frontier,mock:mock-strong,mock:mock-mid,mock:mock-fast,mock:mock-cheap",
                "--repeats", "1", "--out", "run.json", "--report", "report.html", "--quiet", "--format", "json",
                cwd=str(d))
    assert r.returncode == 0, r.stderr
    return d, json.loads(r.stdout)


def test_version_and_help():
    r = run_cli("--version")
    assert r.returncode == 0 and "model-arena-cli 0.1.0" in r.stdout
    r = run_cli("--help")
    for cmd in ("run", "report", "diff", "models", "gate", "route-sim", "init"):
        assert cmd in r.stdout


def test_run_json_output_and_artifacts(workspace):
    d, run = workspace
    assert run["suite"]["name"] == "default" and len(run["attempts"]) == 5 * 15
    assert [m["id"] for m in run["models"]][0] == "mock:mock-frontier"
    assert (d / "run.json").exists() and (d / "report.html").exists()
    saved = json.loads((d / "run.json").read_text(encoding="utf-8"))
    assert saved["run_id"] == run["run_id"]
    assert run["summary"]["models"][0]["pass_rate"] == 1.0
    assert "mock:mock-mid-plus" not in [m["id"] for m in run["models"]]


def test_run_table_csv_md_html_formats(workspace, tmp_path):
    d, _ = workspace
    r = run_cli("run", "--models", "mock:mock-strong,mock:mock-fast", "--out", str(tmp_path / "r1.json"),
                "--quiet", "--format", "table", cwd=str(tmp_path))
    assert r.returncode == 0 and "Arena results" in r.stdout and "Pareto frontier" in r.stdout
    r = run_cli("run", "--models", "mock:mock-strong", "--out", str(tmp_path / "r2.json"), "--quiet",
                "--format", "csv", cwd=str(tmp_path))
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    assert len(rows) == 15
    r = run_cli("run", "--models", "mock:mock-fast", "--out", str(tmp_path / "r3.json"), "--quiet",
                "--format", "md", cwd=str(tmp_path))
    assert r.stdout.startswith("# Model Arena report")
    r = run_cli("run", "--models", "mock:mock-fast", "--out", str(tmp_path / "r4.json"), "--quiet",
                "--format", "html", cwd=str(tmp_path))
    assert r.stdout.startswith("<!DOCTYPE html>") and "Task pass matrix" in r.stdout
    # report from saved run
    r = run_cli("report", str(tmp_path / "r1.json"))
    assert r.returncode == 0 and "Arena results" in r.stdout
    r = run_cli("report", str(tmp_path / "r1.json"), "--format", "csv", "--csv-rows", "summary")
    srows = list(csv.DictReader(io.StringIO(r.stdout)))
    assert len(srows) == 2 and "on_pareto_frontier" in srows[0]
    out = tmp_path / "from_report.md"
    r = run_cli("report", str(tmp_path / "r1.json"), "--out", str(out))
    assert r.returncode == 0 and "Wrote MD report" in r.stdout
    assert out.read_text(encoding="utf-8").startswith("# Model Arena report")
    r = run_cli("report", str(tmp_path / "r1.json"), "--out", str(tmp_path / "x.html"), "--format", "html")
    assert r.returncode == 0 and "<svg" in (tmp_path / "x.html").read_text(encoding="utf-8")


def test_progress_is_written_to_stderr_not_stdout(tmp_path):
    r = run_cli("run", "--models", "mock:mock-strong", "--out", str(tmp_path / "p.json"), "--format", "json")
    assert r.returncode == 0
    json.loads(r.stdout)  # stdout stays valid JSON
    assert "[  1/15]" in r.stderr or "[ 15/15]" in r.stderr


def test_run_gate_pass_and_fail_exit_codes(tmp_path):
    out = tmp_path / "g.json"
    r = run_cli("run", "--models", "mock:mock-strong,mock:mock-fast", "--out", str(out), "--quiet",
                "--min-pass-rate", "0.8", "--format", "json")
    assert r.returncode == 3
    run = json.loads(r.stdout)
    assert run["gate"]["passed"] is False and run["gate"]["failed"][0]["model"] == "mock:mock-fast"
    r2 = run_cli("gate", str(out), "--min-pass-rate", "0.5")
    assert r2.returncode == 0 and "Quality gate: PASS" in r2.stdout
    r3 = run_cli("gate", str(out), "--max-cost", "0.0000001", "--models", "mock-strong")
    assert r3.returncode == 3 and "FAIL" in r3.stdout
    r4 = run_cli("gate", str(out), "--min-pass-rate", "0.9", "--json")
    assert r4.returncode == 3 and json.loads(r4.stdout)["passed"] is False
    # recorded thresholds are reused when no flags are given
    r5 = run_cli("gate", str(out))
    assert r5.returncode == 3


def test_diff_command_and_fail_on_regression(workspace, tmp_path):
    d, run = workspace
    run_b = json.loads(json.dumps(run))
    run_b["run_id"] = "run-b"
    # flip one passing attempt of mock-frontier on math_chain to failing -> regression
    changed = False
    for a in run_b["attempts"]:
        if a["model_id"] == "mock:mock-frontier" and a["task_id"] == "math_chain" and a["passed"]:
            a["passed"] = False
            a["score"] = 0.0
            changed = True
    # and one failing attempt of mock-fast on code_syntax_dedupe to passing -> improvement
    for a in run_b["attempts"]:
        if a["model_id"] == "mock:mock-fast" and a["task_id"] == "code_syntax_dedupe" and not a["passed"]:
            a["passed"] = True
            a["score"] = 1.0
    assert changed
    b_path = tmp_path / "run_b.json"
    b_path.write_text(json.dumps(run_b), encoding="utf-8")
    r = run_cli("diff", str(d / "run.json"), str(b_path))
    assert r.returncode == 0 and "regressions: 1" in r.stdout and "improvements: 1" in r.stdout
    r_json = run_cli("diff", str(d / "run.json"), str(b_path), "--format", "json")
    diff = json.loads(r_json.stdout)
    assert diff["regressions"][0]["task"] == "math_chain"
    r_md = run_cli("diff", str(d / "run.json"), str(b_path), "--format", "md", "--out", str(tmp_path / "diff.md"))
    assert r_md.returncode == 0 and (tmp_path / "diff.md").read_text(encoding="utf-8").startswith("# Arena diff")
    r_fail = run_cli("diff", str(d / "run.json"), str(b_path), "--fail-on-regression", "--format", "json")
    assert r_fail.returncode == 3
    r_same = run_cli("diff", str(d / "run.json"), str(d / "run.json"), "--fail-on-regression")
    assert r_same.returncode == 0


def test_models_command():
    r = run_cli("models")
    assert r.returncode == 0
    assert "grok-4.7" in r.stdout and "claude-haiku-5.5" in r.stdout and "gpt-6.1-terra" in r.stdout
    assert "verified=NO" in r.stdout and "Sources:" in r.stdout
    r_json = run_cli("models", "--json", "--provider", "openai")
    data = json.loads(r_json.stdout)
    assert {m["model"] for m in data["models"]} == {"gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra", "gpt-6-luna"}
    r_v = run_cli("models", "--verified-only", "--json")
    models = json.loads(r_v.stdout)["models"]
    assert models and all(m["verified"] for m in models) and all(m["provider"] != "mock" for m in models)


def test_route_sim_command(workspace, tmp_path):
    d, _ = workspace
    r = run_cli("route-sim", str(d / "run.json"))
    assert r.returncode == 0
    assert "route-sim" in r.stdout and "Recommended:" in r.stdout and "Cascade" in r.stdout and "Pre-route" in r.stdout
    r_json = run_cli("route-sim", str(d / "run.json"), "--format", "json", "--cache-hit-rate", "0.3")
    res = json.loads(r_json.stdout)
    assert res["cache_hit_rate"] == 0.3 and res["recommended"]["accuracy"] >= 0.98
    assert res["anchor"]["model"] == "mock:mock-frontier"
    r_md = run_cli("route-sim", str(d / "run.json"), "--format", "md")
    assert r_md.returncode == 0 and r_md.stdout.startswith("# Routing simulation")
    out = tmp_path / "routes.md"
    r_out = run_cli("route-sim", str(d / "run.json"), "--format", "md", "--out", str(out))
    assert r_out.returncode == 0 and out.exists()
    r_bad = run_cli("route-sim", str(d / "run.json"), "--cache-hit-rate", "2")
    assert r_bad.returncode == 2 and "cache-hit-rate" in r_bad.stderr
    # unpriced run -> clean error (exit 2), not a traceback
    unpriced = run_cli("run", "--models", "mock:no-such-mock-model", "--out", str(tmp_path / "unpriced.json"),
                       "--quiet", "--format", "json", cwd=str(tmp_path))
    assert unpriced.returncode == 0
    assert json.loads(unpriced.stdout)["pareto"]["unpriced"][0]["id"] == "mock:no-such-mock-model"
    r_unp = run_cli("route-sim", str(tmp_path / "unpriced.json"))
    assert r_unp.returncode == 2 and "error: No model" in r_unp.stderr and "Traceback" not in r_unp.stderr
    r_unp_json = run_cli("route-sim", str(tmp_path / "unpriced.json"), "--format", "json")
    assert r_unp_json.returncode == 2 and "Traceback" not in r_unp_json.stderr
    # bad gate threshold on run
    r_gate_bad = run_cli("run", "--models", "mock:mock-strong", "--out", str(tmp_path / "gb.json"), "--quiet",
                         "--min-pass-rate", "2.0", cwd=str(tmp_path))
    assert r_gate_bad.returncode == 2 and "min-pass-rate" in r_gate_bad.stderr


def test_init_command_creates_valid_workspace(tmp_path):
    target = tmp_path / "ws"
    r = run_cli("init", str(target))
    assert r.returncode == 0 and "Initialized arena workspace" in r.stdout
    for rel in ("arena.config.json", "pricing.local.json", "suites/custom.suite.json", "README.md"):
        assert (target / rel).exists(), rel
    cfg = json.loads((target / "arena.config.json").read_text(encoding="utf-8"))
    assert cfg["suite"] == "default" and "gate" in cfg
    pricing = json.loads((target / "pricing.local.json").read_text(encoding="utf-8"))
    assert pricing["entries"][0]["provider"] == "openai_compat" and pricing["entries"][0]["verified"] is False
    # the generated custom suite is runnable
    r2 = run_cli("run", "--suite", str(target / "suites/custom.suite.json"), "--models", "mock:mock-strong",
                 "--out", str(target / "custom-run.json"), "--quiet", cwd=str(target))
    assert r2.returncode == 0 and "2 tasks" in r2.stdout
    # pricing override template applies ($0 pricing for the example model)
    r3 = run_cli("run", "--suite", str(target / "suites/custom.suite.json"),
                 "--models", "openai_compat:my-local-model", "--pricing", str(target / "pricing.local.json"),
                 "--base-url", "http://127.0.0.1:9/v1", "--retries", "0", "--timeout", "1",
                 "--out", str(target / "local.json"), "--quiet", cwd=str(target))
    assert r3.returncode in (0, 2)
    # second init skips existing files unless --force
    r4 = run_cli("init", str(target))
    assert r4.returncode == 0 and "skipped" in r4.stdout
    r5 = run_cli("init", str(target), "--force")
    assert r5.returncode == 0 and "created" in r5.stdout


def test_cli_error_cases(tmp_path):
    r = run_cli("run", "--models", "grok:grok-4.7", "--out", str(tmp_path / "x.json"), cwd=str(tmp_path))
    assert r.returncode == 2 and "Missing API key" in r.stderr and "XAI_API_KEY" in r.stderr
    r = run_cli("run", "--models", "mystery-model-xyz", "--out", str(tmp_path / "x.json"), cwd=str(tmp_path))
    assert r.returncode == 2 and "provider:model" in r.stderr
    r = run_cli("run", "--suite", "no-such-suite", "--models", "mock:mock-strong", cwd=str(tmp_path))
    assert r.returncode == 2 and "Suite not found" in r.stderr
    r = run_cli("run", "--models", "openai_compat:llama3", "--out", str(tmp_path / "x.json"), cwd=str(tmp_path))
    assert r.returncode == 2 and "base URL" in r.stderr
    r = run_cli("report", str(tmp_path / "missing.json"))
    assert r.returncode == 2 and "not found" in r.stderr
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    r = run_cli("report", str(bad))
    assert r.returncode == 2 and "Invalid JSON" in r.stderr
    bad.write_text(json.dumps({"hello": 1}), encoding="utf-8")
    r = run_cli("report", str(bad))
    assert r.returncode == 2 and "not an arena run" in r.stderr
    r = run_cli("diff", str(tmp_path / "missing.json"), str(tmp_path / "missing2.json"))
    assert r.returncode == 2
    r = run_cli("run", "--provider", "mock", "--models", "mock-strong,mock-fast", "--out", str(tmp_path / "p.json"),
                "--quiet", "--format", "json", cwd=str(tmp_path))
    assert r.returncode == 0 and len(json.loads(r.stdout)["models"]) == 2


def test_pricing_override_changes_cost(tmp_path):
    run_a = run_cli("run", "--models", "mock:mock-strong", "--out", str(tmp_path / "a.json"), "--quiet",
                    "--format", "json", cwd=str(tmp_path))
    base_cost = json.loads(run_a.stdout)["summary"]["models"][0]["total_cost_usd"]
    override = tmp_path / "override.json"
    override.write_text(json.dumps({"entries": [
        {"provider": "mock", "model": "mock-strong", "input_per_mtok": 8.0, "output_per_mtok": 32.0,
         "cached_input_per_mtok": 1.0, "verified": False, "source_note": "test override"}]}), encoding="utf-8")
    run_b = run_cli("run", "--models", "mock:mock-strong", "--out", str(tmp_path / "b.json"), "--quiet",
                    "--pricing", str(override), "--format", "json", cwd=str(tmp_path))
    data = json.loads(run_b.stdout)
    assert data["summary"]["models"][0]["total_cost_usd"] == pytest.approx(base_cost * 2)
    assert data["models"][0]["pricing"]["source_note"] == "test override"
