"""Run statistics: pass rate, score, latency percentiles (P50/P95), TTFT,
tokens, cost, cost per pass and a per-task matrix."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional


def percentile(values: List[float], p: float) -> Optional[float]:
    """Linear-interpolation percentile (p in 0..100). None for empty input."""
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return round(vals[0], 3)
    p = max(0.0, min(100.0, float(p)))
    k = (len(vals) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return round(vals[lo], 3)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 3)


def _mean(values: List[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _r(x: Optional[float], n: int = 6) -> Optional[float]:
    return None if x is None else round(x, n)


def summarize_run(run: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the model summary + per-task matrix from ``run['attempts']``."""
    attempts: List[Dict[str, Any]] = run.get("attempts") or []
    models_meta = run.get("models") or []
    suite_info = run.get("suite") or {}

    # task order: suite order when recorded, then any extra task ids from attempts
    task_order: List[str] = list(suite_info.get("task_order") or [])
    task_categories: Dict[str, str] = dict(suite_info.get("task_categories") or {})
    for a in attempts:
        tid = a.get("task_id")
        if tid and tid not in task_order:
            task_order.append(tid)
        if tid and a.get("category") and tid not in task_categories:
            task_categories[tid] = a["category"]

    model_ids: List[str] = [m["id"] for m in models_meta]
    for a in attempts:
        if a.get("model_id") not in model_ids:
            model_ids.append(a["model_id"])

    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for a in attempts:
        by_model[a["model_id"]].append(a)

    models: List[Dict[str, Any]] = []
    for mid in model_ids:
        rows = by_model.get(mid, [])
        meta = next((m for m in models_meta if m["id"] == mid), {})
        n_attempts = len(rows)
        n_passed = sum(1 for r in rows if r.get("passed"))
        errors = [r for r in rows if r.get("error")]
        graded = [r for r in rows if not r.get("error")]
        scores = [float(r.get("score") or 0.0) for r in rows]
        latencies = [float(r["latency_ms"]) for r in graded if r.get("latency_ms") is not None]
        ttfts = [float(r["ttft_ms"]) for r in graded if r.get("ttft_ms") is not None]
        costs = [r.get("cost_usd") for r in rows]
        priced = [c for c in costs if c is not None]
        cost_known = n_attempts > 0 and len(priced) == sum(1 for r in rows if not r.get("error")) and len(priced) > 0
        total_cost = round(sum(priced), 10) if priced else None
        n_tasks = len({r.get("task_id") for r in rows})
        cost_per_task = round(total_cost / n_tasks, 10) if (cost_known and total_cost is not None and n_tasks) else None
        cost_per_pass = round(total_cost / n_passed, 10) if (cost_known and total_cost is not None and n_passed) else None
        prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        completion_tokens = sum(int(r.get("completion_tokens") or 0) for r in rows if not r.get("error"))
        cached_tokens = sum(int(r.get("cached_tokens") or 0) for r in rows)
        models.append({
            "id": mid, "provider": meta.get("provider", rows[0].get("provider") if rows else ""),
            "model": meta.get("model", rows[0].get("model") if rows else ""),
            "priced": meta.get("priced", cost_known),
            "verified_pricing": (meta.get("pricing") or {}).get("verified", False),
            "synthetic_pricing": (meta.get("pricing") or {}).get("synthetic", False),
            "attempts": n_attempts,
            "tasks": n_tasks,
            "passed": n_passed,
            "pass_rate": round(n_passed / n_attempts, 6) if n_attempts else 0.0,
            "mean_score": _mean(scores) or 0.0,
            "errors": len(errors),
            "error_rate": round(len(errors) / n_attempts, 6) if n_attempts else 0.0,
            "avg_attempts": round(n_attempts / n_tasks, 3) if n_tasks else 0.0,
            "mean_latency_ms": _mean(latencies),
            "p50_latency_ms": percentile(latencies, 50),
            "p95_latency_ms": percentile(latencies, 95),
            "mean_ttft_ms": _mean(ttfts),
            "p50_ttft_ms": percentile(ttfts, 50),
            "p95_ttft_ms": percentile(ttfts, 95),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "total_cost_usd": total_cost,
            "mean_cost_usd": _r(total_cost / n_attempts, 10) if (total_cost is not None and n_attempts) else None,
            "cost_per_task_usd": cost_per_task,
            "cost_per_pass_usd": cost_per_pass,
        })

    # task matrix (model x task)
    cell: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for a in attempts:
        cell[a["model_id"]][a.get("task_id")].append(a)
    tasks: List[Dict[str, Any]] = []
    for tid in task_order:
        row: Dict[str, Any] = {"id": tid, "category": task_categories.get(tid, "general"), "models": {}}
        any_hit = False
        for mid in model_ids:
            rows = cell.get(mid, {}).get(tid) or []
            if not rows:
                row["models"][mid] = None
                continue
            any_hit = True
            n = len(rows)
            passed = sum(1 for r in rows if r.get("passed"))
            lat = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None and not r.get("error")]
            costs = [r.get("cost_usd") for r in rows if r.get("cost_usd") is not None]
            errors = sum(1 for r in rows if r.get("error"))
            row["models"][mid] = {
                "attempts": n, "passed": passed, "pass_rate": round(passed / n, 4),
                "mean_score": _mean([float(r.get("score") or 0.0) for r in rows]) or 0.0,
                "mean_latency_ms": _mean(lat),
                "mean_cost_usd": _r(sum(costs) / len(costs), 10) if costs else None,
                "errors": errors,
                "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in rows),
                "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in rows if not r.get("error")),
                "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in rows),
            }
        if any_hit or not model_ids:
            tasks.append(row)

    return {
        "n_tasks": len(tasks) or len(task_order),
        "n_attempts": len(attempts),
        "models": models,
        "tasks": tasks,
        "task_order": task_order,
    }
