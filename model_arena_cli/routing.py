"""Routing simulator (``arena route-sim``).

Replays a finished arena run and answers: "if we sent each task to the cheapest
model that handles it and escalated the risky ones to a strong model, what
accuracy and cost would we get?"

Policies evaluated:
  * single model baselines (all tasks to one model)
  * **pre-route** (cheap -> premium): a task is routed to the cheap model when
    its measured per-task pass rate >= threshold, otherwise to the premium model.
  * **cascade** (cheap first, escalate on failure): expected pass rate
    ``p_c + (1 - p_c) * p_p`` and expected cost ``c_c + (1 - p_c) * c_p``
    (assumes an independent retry and perfect failure detection, e.g. a grader
    or a retry-on-error loop).
  * **prompt caching simulation**: costs are also recomputed assuming a
    fraction ``cache_hit_rate`` of prompt tokens is served from the provider's
    cached-input price (when the pricing entry has one; otherwise input price).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .errors import ConfigError
from .stats import summarize_run


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _r(x: Optional[float], n: int = 8) -> Optional[float]:
    return None if x is None else round(x, n)


def _prompt_cost(pricing: Dict[str, Any], prompt_tokens: float, completion_tokens: float, hit_rate: float) -> float:
    inp = float(pricing.get("input_per_mtok") or 0.0)
    out = float(pricing.get("output_per_mtok") or 0.0)
    cached = pricing.get("cached_input_per_mtok")
    cached_rate = float(cached) if cached is not None else inp
    uncached = prompt_tokens * (1.0 - hit_rate)
    cached_part = prompt_tokens * hit_rate
    return (uncached * inp + cached_part * cached_rate + completion_tokens * out) / 1_000_000.0


def _policy_base(kind: str, accuracy: float, cost_per_task: float, cost_per_task_cached: float,
                 n_tasks: int) -> Dict[str, Any]:
    total = cost_per_task * n_tasks
    total_cached = cost_per_task_cached * n_tasks
    return {
        "kind": kind, "accuracy": round(accuracy, 6),
        "cost_per_task_usd": round(cost_per_task, 10), "total_cost_usd": round(total, 10),
        "cost_per_task_cached_usd": round(cost_per_task_cached, 10), "total_cost_cached_usd": round(total_cached, 10),
    }


def simulate_routes(run: Dict[str, Any], thresholds: Tuple[float, ...] = (0.5, 0.75, 0.9, 1.0),
                    cache_hit_rate: float = 0.5, max_accuracy_drop: float = 0.02) -> Dict[str, Any]:
    if not (0.0 <= cache_hit_rate <= 1.0):
        raise ConfigError("--cache-hit-rate must be within [0, 1]")
    if max_accuracy_drop < 0:
        raise ConfigError("--max-accuracy-drop must be >= 0")
    thresholds = tuple(sorted({round(min(1.0, max(0.0, float(t))), 4) for t in thresholds}))
    summary = summarize_run(run)
    tasks = summary.get("tasks") or []
    model_meta = {m["id"]: m for m in (run.get("models") or [])}
    if not tasks:
        raise ConfigError("Run has no task data to simulate routing on")

    # ---- per model x task table (attempt-averaged) -----------------------
    profile: Dict[str, Dict[str, Any]] = {}
    skipped: List[Dict[str, str]] = []
    for m in summary.get("models", []):
        mid = m["id"]
        pricing = (model_meta.get(mid) or {}).get("pricing")
        cells: Dict[str, Dict[str, Any]] = {}
        ok = True
        reason = ""
        for t in tasks:
            c = (t.get("models") or {}).get(mid)
            if c is None or c.get("attempts", 0) == 0:
                ok = False
                reason = f"missing task {t['id']}"
                break
            cost = c.get("mean_cost_usd")
            if cost is None:
                ok = False
                reason = "no pricing entry"
                break
            att = max(1, c["attempts"])
            prompt = c.get("prompt_tokens", 0) / att
            completion = c.get("completion_tokens", 0) / att
            cost_cached = _prompt_cost(pricing, prompt, completion, cache_hit_rate) if pricing else cost
            cells[t["id"]] = {
                "pass_rate": float(c["pass_rate"]),
                "cost": float(cost),
                "cost_cached": float(cost_cached),
                "latency": c.get("mean_latency_ms") or 0.0,
                "tokens": prompt + completion,
            }
        if not ok:
            skipped.append({"model": mid, "reason": reason})
            continue
        accuracy = _mean([cells[t["id"]]["pass_rate"] for t in tasks])
        cpt = _mean([cells[t["id"]]["cost"] for t in tasks])
        cpt_cached = _mean([cells[t["id"]]["cost_cached"] for t in tasks])
        base = _policy_base("single", accuracy, cpt, cpt_cached, len(tasks))
        profile[mid] = {"model": mid, "provider": m.get("provider", ""), "cells": cells,
                        "base": dict(base, model=mid), "accuracy": accuracy, "cost_per_task": cpt,
                        "cost_per_task_cached": cpt_cached}
    if not profile:
        raise ConfigError("No model in this run has complete, priced results — cannot simulate routing "
                          f"({'; '.join(s['model'] + ': ' + s['reason'] for s in skipped) or 'no models'})")

    mids = list(profile.keys())
    # anchor: highest accuracy, cheapest among ties
    anchor_id = sorted(mids, key=lambda x: (-round(profile[x]["accuracy"], 12), profile[x]["cost_per_task"], x))[0]
    anchor = profile[anchor_id]
    anchor_policy = dict(anchor["base"], label=f"single:{anchor_id}", models=[anchor_id])

    def total_cost_of(p: Dict[str, Any]) -> float:
        return p["total_cost_cached_usd"] if cache_hit_rate > 0 else p["total_cost_usd"]

    # ---- cascade & pre-route over ordered pairs -------------------------
    cascades: List[Dict[str, Any]] = []
    pre_routes: List[Dict[str, Any]] = []
    pairs: List[Tuple[str, str]] = []
    for cheap in mids:
        for premium in mids:
            if cheap == premium:
                continue
            c, p = profile[cheap], profile[premium]
            if p["accuracy"] < c["accuracy"] - 1e-12:
                continue  # premium must not be worse in accuracy
            if p["cost_per_task"] < c["cost_per_task"] - 1e-15:
                continue  # premium must not be cheaper
            if abs(p["accuracy"] - c["accuracy"]) <= 1e-12 and abs(p["cost_per_task"] - c["cost_per_task"]) <= 1e-15:
                continue  # identical: nothing to gain
            pairs.append((cheap, premium))

    for cheap, premium in pairs:
        c, p = profile[cheap], profile[premium]
        acc_c = _mean([c["cells"][t["id"]]["pass_rate"] + (1 - c["cells"][t["id"]]["pass_rate"]) *
                       p["cells"][t["id"]]["pass_rate"] for t in tasks])
        cost_c = _mean([c["cells"][t["id"]]["cost"] + (1 - c["cells"][t["id"]]["pass_rate"]) *
                        p["cells"][t["id"]]["cost"] for t in tasks])
        cost_c_cached = _mean([c["cells"][t["id"]]["cost_cached"] + (1 - c["cells"][t["id"]]["pass_rate"]) *
                               p["cells"][t["id"]]["cost_cached"] for t in tasks])
        poly = _policy_base("cascade", acc_c, cost_c, cost_c_cached, len(tasks))
        poly.update({"models": [cheap, premium], "cheap": cheap, "premium": premium,
                     "label": f"cascade:{cheap}→{premium}",
                     "savings_pct": round((1 - poly["total_cost_usd"] / anchor_policy["total_cost_usd"]) * 100, 2)
                     if anchor_policy["total_cost_usd"] > 0 else None,
                     "savings_cached_pct": round((1 - poly["total_cost_cached_usd"] / anchor_policy["total_cost_cached_usd"]) * 100, 2)
                     if anchor_policy["total_cost_cached_usd"] > 0 else None,
                     "accuracy_delta": round(acc_c - anchor["accuracy"], 6)})
        cascades.append(poly)

        for th in thresholds:
            decisions = []
            for t in tasks:
                tid = t["id"]
                use_cheap = c["cells"][tid]["pass_rate"] + 1e-12 >= th
                chosen = c["cells"][tid] if use_cheap else p["cells"][tid]
                decisions.append((tid, cheap if use_cheap else premium, chosen["pass_rate"], chosen["cost"],
                                  chosen["cost_cached"]))
            acc_r = _mean([d[2] for d in decisions])
            cost_r = _mean([d[3] for d in decisions])
            cost_r_cached = _mean([d[4] for d in decisions])
            poly = _policy_base("pre_route", acc_r, cost_r, cost_r_cached, len(tasks))
            cheaper_share = sum(1 for d in decisions if d[1] == cheap) / len(decisions)
            poly.update({"models": [cheap, premium], "cheap": cheap, "premium": premium, "threshold": th,
                         "cheap_share": round(cheaper_share, 4),
                         "label": f"pre-route[{th:g}]:{cheap}→{premium}",
                         "savings_pct": round((1 - poly["total_cost_usd"] / anchor_policy["total_cost_usd"]) * 100, 2)
                         if anchor_policy["total_cost_usd"] > 0 else None,
                         "savings_cached_pct": round((1 - poly["total_cost_cached_usd"] / anchor_policy["total_cost_cached_usd"]) * 100, 2)
                         if anchor_policy["total_cost_cached_usd"] > 0 else None,
                         "accuracy_delta": round(acc_r - anchor["accuracy"], 6)})
            poly["_decisions"] = decisions
            pre_routes.append(poly)

    cascades.sort(key=lambda x: (-x["accuracy"], total_cost_of(x), x["label"]))
    pre_routes.sort(key=lambda x: (-x["accuracy"], total_cost_of(x), x["label"]))

    # ---- recommendation -------------------------------------------------
    alt_max_drop = max_accuracy_drop + 1e-12
    candidates: List[Dict[str, Any]] = []
    for m in mids:
        p = dict(profile[m]["base"], label=f"single:{m}", models=[m])
        p["savings_pct"] = round((1 - p["total_cost_usd"] / anchor_policy["total_cost_usd"]) * 100, 2) \
            if anchor_policy["total_cost_usd"] > 0 else None
        p["savings_cached_pct"] = round((1 - p["total_cost_cached_usd"] / anchor_policy["total_cost_cached_usd"]) * 100, 2) \
            if anchor_policy["total_cost_cached_usd"] > 0 else None
        p["accuracy_delta"] = round(p["accuracy"] - anchor["accuracy"], 6)
        candidates.append(p)
    candidates.extend({k: v for k, v in c.items() if k != "_decisions"} for c in cascades)
    candidates.extend({k: v for k, v in c.items() if k != "_decisions"} for c in pre_routes)
    feasible = [c for c in candidates if c["accuracy"] + 1e-12 >= anchor["accuracy"] - alt_max_drop]
    pool = feasible or candidates
    best = sorted(pool, key=lambda c: (total_cost_of(c), -c["accuracy"], c["label"]))[0]
    reason = (
        f"lowest total cost (${best['total_cost_cached_usd'] if cache_hit_rate > 0 else best['total_cost_usd']:.6g}"
        f"{' with caching' if cache_hit_rate > 0 else ''}) among {len(feasible)} policies within "
        f"{max_accuracy_drop * 100:g} pts of the best accuracy ({anchor['accuracy'] * 100:.1f}%)"
        if feasible else
        "no policy met the accuracy tolerance; highest accuracy policy selected"
    )
    recommended = dict(best)
    recommended["reason"] = reason
    # per-task explanation for the recommended policy
    per_task: List[Dict[str, Any]] = []
    if best["kind"] == "single":
        m = best["models"][0]
        for t in tasks:
            cell = profile[m]["cells"][t["id"]]
            per_task.append({"task": t["id"], "category": t.get("category", ""), "routed_to": m,
                             "pass_rate": round(cell["pass_rate"], 4), "cost_usd": _r(cell["cost_cached"] if cache_hit_rate > 0 else cell["cost"], 10)})
    elif best["kind"] == "pre_route":
        src = next(p for p in pre_routes if p["label"] == best["label"])
        for tid, chosen, pr, cost, cost_c in src["_decisions"]:
            per_task.append({"task": tid, "category": next((t.get("category", "") for t in tasks if t["id"] == tid), ""),
                             "routed_to": chosen, "pass_rate": round(pr, 4),
                             "cost_usd": _r(cost_c if cache_hit_rate > 0 else cost, 10)})
    else:  # cascade
        cheap, premium = best["cheap"], best["premium"]
        c, p = profile[cheap], profile[premium]
        for t in tasks:
            cid, pid = c["cells"][t["id"]], p["cells"][t["id"]]
            exp_pass = cid["pass_rate"] + (1 - cid["pass_rate"]) * pid["pass_rate"]
            exp_cost = cid["cost_cached"] + (1 - cid["pass_rate"]) * pid["cost_cached"] if cache_hit_rate > 0 \
                else cid["cost"] + (1 - cid["pass_rate"]) * pid["cost"]
            per_task.append({"task": t["id"], "category": t.get("category", ""), "routed_to": f"{cheap}→{premium}",
                             "cheap_pass_rate": round(cid["pass_rate"], 4), "premium_pass_rate": round(pid["pass_rate"], 4),
                             "expected_pass_rate": round(exp_pass, 4), "expected_cost_usd": _r(exp_cost, 10)})
    recommended["per_task"] = per_task
    for p in pre_routes:
        p.pop("_decisions", None)

    return {
        "run_id": run.get("run_id"),
        "n_tasks": len(tasks),
        "thresholds": list(thresholds),
        "cache_hit_rate": cache_hit_rate,
        "cache_note": "cached-input rate applies to cache_hit_rate x prompt tokens per call; when the pricing entry "
                      "has no cached_input_per_mtok the input rate is used (no saving).",
        "anchor": {"model": anchor_id, "accuracy": round(anchor["accuracy"], 6),
                   "cost_per_task_usd": round(anchor["cost_per_task"], 10),
                   "total_cost_usd": round(anchor["cost_per_task"] * len(tasks), 10),
                   "total_cost_cached_usd": round(anchor["cost_per_task_cached"] * len(tasks), 10)},
        "baselines": [profile[m]["base"] | {"model": m, "is_anchor": m == anchor_id} for m in mids],
        "cascade": cascades,
        "pre_route": pre_routes,
        "skipped_models": skipped,
        "recommended": recommended,
    }


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _money(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    if x == 0:
        return "$0"
    return f"${x:.6f}" if x < 0.01 else f"${x:.4f}"


def render_routes_text(res: Dict[str, Any], top: int = 8) -> str:
    lines: List[str] = []
    n = res["n_tasks"]
    anchor = res["anchor"]
    lines.append(f"route-sim  run {res.get('run_id')}  ({n} tasks · 1 call/task · cache hit rate {res['cache_hit_rate']*100:g}%)")
    lines.append("costs are per single call for each of the tasks (repeats averaged), not the full multi-repeat run cost")
    lines.append(f"accuracy anchor: {anchor['model']}  accuracy {_pct(anchor['accuracy'])}  "
                 f"cost/task {_money(anchor['cost_per_task_usd'])}  total {_money(anchor['total_cost_usd'])} "
                 f"(cached {_money(anchor['total_cost_cached_usd'])})")
    lines.append("")
    lines.append("Single-model baselines")
    lines.append(f"  {'model':<26} {'accuracy':>9} {'cost/task':>12} {'total':>12} {'cached total':>13}")
    for b in sorted(res["baselines"], key=lambda x: (x["cost_per_task_usd"], -x["accuracy"])):
        mark = " *anchor" if b["is_anchor"] else ""
        lines.append(f"  {b['model']:<26} {_pct(b['accuracy']):>9} {_money(b['cost_per_task_usd']):>12} "
                     f"{_money(b['total_cost_usd']):>12} {_money(b['total_cost_cached_usd']):>13}{mark}")
    lines.append("")
    lines.append("Cascade (cheap first → escalate to premium on failure) — highest accuracy first")
    lines.append(f"  {'policy':<46} {'acc':>6} {'Δacc':>7} {'cost/task':>10} {'total':>10} {'saving':>7} {'cached':>10} {'saving*':>7}")
    for c in res["cascade"][:top]:
        lines.append(f"  {c['label']:<46} {_pct(c['accuracy']):>6} {c['accuracy_delta']*100:>+6.1f}% "
                     f"{_money(c['cost_per_task_usd']):>10} {_money(c['total_cost_usd']):>10} "
                     f"{(str(c['savings_pct']) + '%') if c['savings_pct'] is not None else 'n/a':>7} "
                     f"{_money(c['total_cost_cached_usd']):>10} "
                     f"{(str(c['savings_cached_pct']) + '%') if c['savings_cached_pct'] is not None else 'n/a':>7}")
    if not res["cascade"]:
        lines.append("  (no meaningful cheap→premium pairs)")
    lines.append("")
    lines.append("Pre-route (cheap when per-task pass rate ≥ threshold, else premium) — highest accuracy first")
    lines.append(f"  {'policy':<46} {'cheap%':>6} {'acc':>6} {'Δacc':>7} {'total':>10} {'saving':>7} {'cached':>10} {'saving*':>7}")
    for c in res["pre_route"][:top]:
        lines.append(f"  {c['label']:<46} {c['cheap_share']*100:>5.0f}% {_pct(c['accuracy']):>6} "
                     f"{c['accuracy_delta']*100:>+6.1f}% {_money(c['total_cost_usd']):>10} "
                     f"{(str(c['savings_pct']) + '%') if c['savings_pct'] is not None else 'n/a':>7} "
                     f"{_money(c['total_cost_cached_usd']):>10} "
                     f"{(str(c['savings_cached_pct']) + '%') if c['savings_cached_pct'] is not None else 'n/a':>7}")
    if not res["pre_route"]:
        lines.append("  (no meaningful cheap→premium pairs)")
    lines.append("  saving vs anchor without caching; saving* with caching at the stated hit rate")
    lines.append("")
    rec = res["recommended"]
    lines.append(f"Recommended: {rec['label']}  accuracy {_pct(rec['accuracy'])} ({rec['accuracy_delta']*100:+.1f} pts)  "
                 f"total {_money(rec['total_cost_usd'])}  cached total {_money(rec['total_cost_cached_usd'])}")
    lines.append(f"  reason: {rec['reason']}")
    if res.get("skipped_models"):
        lines.append("  skipped models: " + "; ".join(f"{s['model']} ({s['reason']})" for s in res["skipped_models"]))
    return "\n".join(lines) + "\n"


def render_routes_markdown(res: Dict[str, Any], top: int = 12) -> str:
    n = res["n_tasks"]
    a = res["anchor"]
    lines = ["# Routing simulation", "",
             f"- Run: `{res.get('run_id')}` · {n} tasks · cache hit rate {res['cache_hit_rate']*100:g}%",
             f"- Accuracy anchor: `{a['model']}` — {_pct(a['accuracy'])} accuracy, "
             f"{_money(a['cost_per_task_usd'])}/task, total {_money(a['total_cost_usd'])} "
             f"(with caching {_money(a['total_cost_cached_usd'])})", "",
             "## Single-model baselines", "",
             "_Costs are per single call for each task (repeats averaged), not the multi-repeat run total._", "",
             "| Model | Accuracy | Cost/task | Total | Total (cached) |", "| --- | ---: | ---: | ---: | ---: |"]
    for b in sorted(res["baselines"], key=lambda x: (x["cost_per_task_usd"], -x["accuracy"])):
        lines.append(f"| `{b['model']}` | {_pct(b['accuracy'])} | {_money(b['cost_per_task_usd'])} | "
                     f"{_money(b['total_cost_usd'])} | {_money(b['total_cost_cached_usd'])} |")
    lines += ["", "## Cascade (cheap → premium on failure)", "",
              "| Policy | Accuracy | Δ accuracy | Cost/task | Total | Saving | Total (cached) | Saving (cached) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c in res["cascade"][:top]:
        lines.append(f"| `{c['label']}` | {_pct(c['accuracy'])} | {c['accuracy_delta']*100:+.1f} pts | "
                     f"{_money(c['cost_per_task_usd'])} | {_money(c['total_cost_usd'])} | "
                     f"{c['savings_pct'] if c['savings_pct'] is not None else 'n/a'}% | "
                     f"{_money(c['total_cost_cached_usd'])} | {c['savings_cached_pct'] if c['savings_cached_pct'] is not None else 'n/a'}% |")
    if not res["cascade"]:
        lines.append("| _none_ | | | | | | | |")
    lines += ["", "## Pre-route (cheap when per-task pass rate ≥ threshold)", "",
              "| Policy | Cheap share | Accuracy | Δ accuracy | Total | Saving | Total (cached) | Saving (cached) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c in res["pre_route"][:top]:
        lines.append(f"| `{c['label']}` | {c['cheap_share']*100:.0f}% | {_pct(c['accuracy'])} | "
                     f"{c['accuracy_delta']*100:+.1f} pts | {_money(c['total_cost_usd'])} | "
                     f"{c['savings_pct'] if c['savings_pct'] is not None else 'n/a'}% | "
                     f"{_money(c['total_cost_cached_usd'])} | {c['savings_cached_pct'] if c['savings_cached_pct'] is not None else 'n/a'}% |")
    if not res["pre_route"]:
        lines.append("| _none_ | | | | | | | |")
    rec = res["recommended"]
    lines += ["", "## Recommended", "",
              f"**`{rec['label']}`** — accuracy {_pct(rec['accuracy'])} ({rec['accuracy_delta']*100:+.1f} pts vs anchor), "
              f"total {_money(rec['total_cost_usd'])}, with caching {_money(rec['total_cost_cached_usd'])}.",
              "", f"_{rec['reason']}_", ""]
    return "\n".join(lines)
