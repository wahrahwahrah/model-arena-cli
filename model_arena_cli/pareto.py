"""Pareto frontier: maximise accuracy (pass rate) while minimising cost."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

DEFAULT_ACC = "pass_rate"
DEFAULT_COST = "cost_per_task_usd"


def pareto_frontier(points: List[Dict[str, Any]], accuracy_key: str = DEFAULT_ACC,
                    cost_key: str = DEFAULT_COST) -> Dict[str, Any]:
    """Compute the non-dominated set.

    ``points``: dicts with at least ``id`` (or ``model``), ``accuracy``, ``cost``
    (``None`` cost => unpriced, excluded from dominance). A dominates B when
    A.accuracy >= B.accuracy and A.cost <= B.cost and at least one is strict
    (exact ties are broken by id so duplicates are not both kept).
    """
    priced: List[Dict[str, Any]] = []
    unpriced: List[Dict[str, Any]] = []
    for p in points:
        acc = p.get(accuracy_key, p.get("accuracy"))
        cost = p.get(cost_key, p.get("cost"))
        if acc is None or cost is None:
            unpriced.append(dict(p, reason="missing accuracy or cost"))
            continue
        priced.append(dict(p, _acc=float(acc), _cost=float(cost), _key=str(p.get("id", p.get("model", "")))))
    frontier: List[Dict[str, Any]] = []
    dominated: List[Dict[str, Any]] = []
    for p in priced:
        dominators = []
        for q in priced:
            if q is p:
                continue
            ge = q["_acc"] >= p["_acc"] - 1e-12 and q["_cost"] <= p["_cost"] + 1e-15
            strict = q["_acc"] > p["_acc"] + 1e-12 or q["_cost"] < p["_cost"] - 1e-15
            tie_break = (abs(q["_acc"] - p["_acc"]) <= 1e-12 and abs(q["_cost"] - p["_cost"]) <= 1e-15
                         and q["_key"] < p["_key"])
            if ge and (strict or tie_break):
                dominators.append(q["_key"])
        out = {k: v for k, v in p.items() if not k.startswith("_")}
        out["on_frontier"] = not dominators
        if dominators:
            out["dominated_by"] = sorted(dominators)
            dominated.append(out)
        else:
            frontier.append(out)
    frontier.sort(key=lambda x: (x.get(cost_key, x.get("cost")), -x.get(accuracy_key, x.get("accuracy")),
                                 str(x.get("id", x.get("model", "")))))
    dominated.sort(key=lambda x: (x.get(cost_key, x.get("cost")), str(x.get("id", x.get("model", "")))))
    return {
        "frontier": frontier,
        "dominated": dominated,
        "unpriced": [{k: v for k, v in p.items() if not k.startswith("_")} for p in unpriced],
        "objective": {"maximize": accuracy_key, "minimize": cost_key},
    }


def pareto_from_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    points = []
    for m in summary.get("models", []):
        points.append({
            "id": m["id"], "provider": m.get("provider", ""), "model": m.get("model", ""),
            "pass_rate": m["pass_rate"], "mean_score": m["mean_score"],
            "cost_per_task_usd": m.get("cost_per_task_usd"), "cost_per_pass_usd": m.get("cost_per_pass_usd"),
            "total_cost_usd": m.get("total_cost_usd"),
            "p95_latency_ms": m.get("p95_latency_ms"), "mean_ttft_ms": m.get("mean_ttft_ms"),
        })
    return pareto_frontier(points)
