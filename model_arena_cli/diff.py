"""Regression diff between two arena runs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .stats import summarize_run


def _task_matrix(summary: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in summary.get("tasks", []):
        for mid, cell in (t.get("models") or {}).items():
            if cell is None:
                continue
            out.setdefault(mid, {})[t["id"]] = cell
    return out


def diff_runs(a: Dict[str, Any], b: Dict[str, Any], threshold: float = 0.0) -> Dict[str, Any]:
    """Compare run ``a`` (baseline) with run ``b`` (candidate).

    A *regression* is a model x task pass-rate drop or a model-level pass-rate
    drop larger than ``threshold``; improvements are the mirror image. Models
    or tasks present in only one run are reported separately.
    """
    sa = summarize_run(a)
    sb = summarize_run(b)
    ma = {m["id"]: m for m in sa["models"]}
    mb = {m["id"]: m for m in sb["models"]}
    common = [mid for mid in mb if mid in ma]
    added_models = [mid for mid in mb if mid not in ma]
    removed_models = [mid for mid in ma if mid not in mb]

    ta = _task_matrix(sa)
    tb = _task_matrix(sb)
    common_tasks = [t["id"] for t in sb["tasks"] if t["id"] in {x["id"] for x in sa["tasks"]}]
    added_tasks = [t["id"] for t in sb["tasks"] if t["id"] not in {x["id"] for x in sa["tasks"]}]
    removed_tasks = [t["id"] for t in sa["tasks"] if t["id"] not in {x["id"] for x in sb["tasks"]}]

    eps = max(0.0, float(threshold)) + 1e-9
    regressions: List[Dict[str, Any]] = []
    improvements: List[Dict[str, Any]] = []
    unchanged = 0
    for mid in common:
        for tid in common_tasks:
            ca = ta.get(mid, {}).get(tid)
            cb = tb.get(mid, {}).get(tid)
            if ca is None or cb is None:
                continue
            delta = round(cb["pass_rate"] - ca["pass_rate"], 6)
            item = {
                "model": mid, "task": tid, "category": next((t["category"] for t in sb["tasks"] if t["id"] == tid), ""),
                "a_pass_rate": ca["pass_rate"], "b_pass_rate": cb["pass_rate"], "pass_rate_delta": delta,
                "a_score": ca["mean_score"], "b_score": cb["mean_score"],
                "score_delta": round(cb["mean_score"] - ca["mean_score"], 4),
                "a_errors": ca.get("errors", 0), "b_errors": cb.get("errors", 0),
            }
            if delta < -eps:
                regressions.append(item)
            elif delta > eps:
                improvements.append(item)
            else:
                unchanged += 1

    model_deltas: List[Dict[str, Any]] = []
    reg_by_model: Dict[str, int] = {}
    imp_by_model: Dict[str, int] = {}
    for r in regressions:
        reg_by_model[r["model"]] = reg_by_model.get(r["model"], 0) + 1
    for r in improvements:
        imp_by_model[r["model"]] = imp_by_model.get(r["model"], 0) + 1
    for mid in common:
        x, y = ma[mid], mb[mid]
        pr_delta = round(y["pass_rate"] - x["pass_rate"], 6)
        cost_delta = (round(y["cost_per_task_usd"] - x["cost_per_task_usd"], 10)
                      if x.get("cost_per_task_usd") is not None and y.get("cost_per_task_usd") is not None else None)
        lat_delta = (round(y["p95_latency_ms"] - x["p95_latency_ms"], 2)
                     if x.get("p95_latency_ms") is not None and y.get("p95_latency_ms") is not None else None)
        err_delta = round(y["error_rate"] - x["error_rate"], 6)
        n_reg = reg_by_model.get(mid, 0)
        n_imp = imp_by_model.get(mid, 0)
        if pr_delta < -eps or err_delta > max(eps, 0.05) or n_reg > 0:
            status = "regressed"
        elif pr_delta > eps or n_imp > 0:
            status = "improved"
        else:
            status = "unchanged"
        model_deltas.append({
            "model": mid, "status": status,
            "a_pass_rate": x["pass_rate"], "b_pass_rate": y["pass_rate"], "pass_rate_delta": pr_delta,
            "a_mean_score": x["mean_score"], "b_mean_score": y["mean_score"],
            "a_error_rate": x["error_rate"], "b_error_rate": y["error_rate"], "error_rate_delta": err_delta,
            "task_regressions": n_reg, "task_improvements": n_imp,
            "a_cost_per_task_usd": x.get("cost_per_task_usd"), "b_cost_per_task_usd": y.get("cost_per_task_usd"),
            "cost_per_task_delta_usd": cost_delta,
            "a_p95_latency_ms": x.get("p95_latency_ms"), "b_p95_latency_ms": y.get("p95_latency_ms"),
            "p95_latency_delta_ms": lat_delta,
        })
    for mid in added_models:
        model_deltas.append({"model": mid, "status": "added", "b_pass_rate": mb[mid]["pass_rate"],
                             "b_cost_per_task_usd": mb[mid].get("cost_per_task_usd")})
    for mid in removed_models:
        model_deltas.append({"model": mid, "status": "removed", "a_pass_rate": ma[mid]["pass_rate"]})

    regressions.sort(key=lambda r: (r["pass_rate_delta"], r["model"], r["task"]))
    improvements.sort(key=lambda r: (-r["pass_rate_delta"], r["model"], r["task"]))
    return {
        "a": {"run_id": a.get("run_id"), "created_at": a.get("created_at"),
              "suite": (a.get("suite") or {}).get("sha256")},
        "b": {"run_id": b.get("run_id"), "created_at": b.get("created_at"),
              "suite": (b.get("suite") or {}).get("sha256")},
        "threshold": float(threshold),
        "models_added": added_models,
        "models_removed": removed_models,
        "tasks_added": added_tasks,
        "tasks_removed": removed_tasks,
        "suite_changed": (a.get("suite") or {}).get("sha256") != (b.get("suite") or {}).get("sha256"),
        "summary": {
            "regressions": len(regressions),
            "improvements": len(improvements),
            "unchanged": unchanged,
            "models_regressed": [m["model"] for m in model_deltas if m["status"] == "regressed"],
            "models_improved": [m["model"] for m in model_deltas if m["status"] == "improved"],
        },
        "regressions": regressions,
        "improvements": improvements,
        "model_deltas": model_deltas,
    }


def _fmt_delta(x: Optional[float], digits: int = 4, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    v = x * 100 if pct else x
    return f"{v:+.{digits}f}"


def render_diff_text(diff: Dict[str, Any]) -> str:
    lines: List[str] = []
    s = diff["summary"]
    lines.append(f"arena diff: {diff['a'].get('run_id')} → {diff['b'].get('run_id')}")
    if diff.get("suite_changed"):
        lines.append("  NOTE: suite changed between runs (task set or prompts differ) — task deltas may not be comparable")
    lines.append(f"  regressions: {s['regressions']} · improvements: {s['improvements']} · unchanged cells: {s['unchanged']}")
    if diff["models_added"]:
        lines.append("  models added: " + ", ".join(diff["models_added"]))
    if diff["models_removed"]:
        lines.append("  models removed: " + ", ".join(diff["models_removed"]))
    lines.append("")
    lines.append("Model deltas")
    lines.append(f"  {'model':<28} {'status':<10} {'pass%':>15} {'Δscore':>8} {'Δcost/task':>12} {'Δp95 ms':>10} {'Δerr':>8}")
    for m in diff["model_deltas"]:
        if m["status"] in ("added", "removed"):
            if m["status"] == "added":
                lines.append(f"  {m['model']:<28} {'added':<10} {'':>15} {'':>8} {'':>12} {'':>10} {'':>8}")
            else:
                lines.append(f"  {m['model']:<28} {'removed':<10} {'':>15} {'':>8} {'':>12} {'':>10} {'':>8}")
            continue
        pr = f"{m['a_pass_rate']*100:.1f}→{m['b_pass_rate']*100:.1f}"
        lines.append(f"  {m['model']:<28} {m['status']:<10} {pr:>15} {_fmt_delta(m['b_mean_score']-m['a_mean_score']):>8} "
                     f"{_fmt_delta(m['cost_per_task_delta_usd'], 6):>12} {_fmt_delta(m['p95_latency_delta_ms'], 1):>10} "
                     f"{_fmt_delta(m['error_rate_delta'], 3):>8}")
    lines.append("")
    lines.append(f"Regressions ({len(diff['regressions'])})")
    for r in diff["regressions"][:50]:
        lines.append(f"  - [{r['model']}] {r['task']} ({r['category']}): pass {r['a_pass_rate']*100:.0f}% → "
                     f"{r['b_pass_rate']*100:.0f}% ({_fmt_delta(r['pass_rate_delta'], 2, pct=True)} pts)")
    if not diff["regressions"]:
        lines.append("  (none)")
    lines.append("")
    lines.append(f"Improvements ({len(diff['improvements'])})")
    for r in diff["improvements"][:50]:
        lines.append(f"  - [{r['model']}] {r['task']} ({r['category']}): pass {r['a_pass_rate']*100:.0f}% → "
                     f"{r['b_pass_rate']*100:.0f}% ({_fmt_delta(r['pass_rate_delta'], 2, pct=True)} pts)")
    if not diff["improvements"]:
        lines.append("  (none)")
    return "\n".join(lines) + "\n"


def render_diff_markdown(diff: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# Arena diff — `{diff['a'].get('run_id')}` → `{diff['b'].get('run_id')}`")
    lines.append("")
    s = diff["summary"]
    lines.append(f"- Regressions: **{s['regressions']}** · Improvements: **{s['improvements']}** · "
                 f"Unchanged model×task cells: {s['unchanged']}")
    if diff.get("suite_changed"):
        lines.append("- ⚠ Suite changed between runs — deltas may not be directly comparable.")
    if diff["models_added"]:
        lines.append("- Models added: " + ", ".join(f"`{m}`" for m in diff["models_added"]))
    if diff["models_removed"]:
        lines.append("- Models removed: " + ", ".join(f"`{m}`" for m in diff["models_removed"]))
    lines.append("")
    lines.append("## Model deltas")
    lines.append("")
    lines.append("| Model | Status | Pass rate | Δ score | Δ cost / task | Δ P95 latency | Δ error rate |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for m in diff["model_deltas"]:
        if m["status"] in ("added", "removed"):
            lines.append(f"| `{m['model']}` | {m['status']} | — | — | — | — | — |")
        else:
            lines.append(f"| `{m['model']}` | {m['status']} | {m['a_pass_rate']*100:.1f}% → {m['b_pass_rate']*100:.1f}% | "
                         f"{_fmt_delta(m['b_mean_score']-m['a_mean_score'])} | "
                         f"{_fmt_delta(m['cost_per_task_delta_usd'], 6)} | "
                         f"{_fmt_delta(m['p95_latency_delta_ms'], 1)} | {_fmt_delta(m['error_rate_delta'], 3)} |")
    lines.append("")
    lines.append(f"## Regressions ({len(diff['regressions'])})")
    lines.append("")
    for r in diff["regressions"][:80]:
        lines.append(f"- `{r['model']}` · `{r['task']}` ({r['category']}): {r['a_pass_rate']*100:.0f}% → "
                     f"{r['b_pass_rate']*100:.0f}%")
    if not diff["regressions"]:
        lines.append("_None._")
    lines.append("")
    lines.append(f"## Improvements ({len(diff['improvements'])})")
    lines.append("")
    for r in diff["improvements"][:80]:
        lines.append(f"- `{r['model']}` · `{r['task']}` ({r['category']}): {r['a_pass_rate']*100:.0f}% → "
                     f"{r['b_pass_rate']*100:.0f}%")
    if not diff["improvements"]:
        lines.append("_None._")
    return "\n".join(lines).rstrip() + "\n"
