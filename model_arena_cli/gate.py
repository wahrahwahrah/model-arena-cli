"""CI quality gates: fail the build when pass rate drops or cost exceeds a budget."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .errors import ConfigError
from .stats import summarize_run


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def evaluate_gate(run: Dict[str, Any], *, min_pass_rate: Optional[float] = None,
                  max_cost: Optional[float] = None, max_mean_latency_ms: Optional[float] = None,
                  models: Optional[List[str]] = None) -> Dict[str, Any]:
    if min_pass_rate is None and max_cost is None and max_mean_latency_ms is None:
        raise ConfigError("gate needs at least one threshold (--min-pass-rate, --max-cost, --max-mean-latency-ms)")
    if min_pass_rate is not None and not (0.0 <= min_pass_rate <= 1.0):
        raise ConfigError("--min-pass-rate must be within [0, 1]")
    if max_cost is not None and max_cost < 0:
        raise ConfigError("--max-cost must be >= 0")
    if max_mean_latency_ms is not None and max_mean_latency_ms <= 0:
        raise ConfigError("--max-mean-latency-ms must be > 0")
    summary = summarize_run(run)
    all_models = summary.get("models") or []
    selected = all_models
    if models:
        wanted = [m.strip() for m in models if m.strip()]
        selected = [m for m in all_models if m["id"] in wanted or m["model"] in wanted]
        unknown = [w for w in wanted if not any(m["id"] == w or m["model"] == w for m in all_models)]
        if unknown:
            raise ConfigError(f"gate --models: not in this run: {', '.join(unknown)} (available: "
                              f"{', '.join(m['id'] for m in all_models)})")
        if not selected:
            raise ConfigError("gate --models selected no models in this run")
    checks: List[Dict[str, Any]] = []
    for m in selected:
        if min_pass_rate is not None:
            ok = m["pass_rate"] + 1e-12 >= min_pass_rate
            checks.append({
                "model": m["id"], "metric": "pass_rate", "op": ">=", "value": m["pass_rate"],
                "threshold": min_pass_rate, "passed": ok,
                "message": f"{m['id']}: pass rate {_pct(m['pass_rate'])} "
                           f"{'≥' if ok else '<'} required {_pct(min_pass_rate)}",
            })
        if max_cost is not None:
            val = m.get("total_cost_usd")
            if val is None:
                ok = False
                msg = f"{m['id']}: cost unknown (no pricing entry) ≤ budget ${max_cost:g}?"
            else:
                ok = val <= max_cost + 1e-12
                msg = f"{m['id']}: total cost ${val:.6g} {'≤' if ok else '>'} budget ${max_cost:g}"
            checks.append({"model": m["id"], "metric": "total_cost_usd", "op": "<=", "value": val,
                           "threshold": max_cost, "passed": ok, "message": msg})
        if max_mean_latency_ms is not None:
            val = m.get("mean_latency_ms")
            ok = val is not None and val <= max_mean_latency_ms
            checks.append({
                "model": m["id"], "metric": "mean_latency_ms", "op": "<=", "value": val,
                "threshold": max_mean_latency_ms, "passed": ok,
                "message": f"{m['id']}: mean latency " + ("n/a" if val is None else f"{val:.1f} ms")
                           + f" {'≤' if ok else '>'} limit {max_mean_latency_ms:g} ms",
            })
    passed = bool(checks) and all(c["passed"] for c in checks)
    return {
        "passed": passed,
        "checks": checks,
        "failed": [c for c in checks if not c["passed"]],
        "models": [m["id"] for m in selected],
        "thresholds": {"min_pass_rate": min_pass_rate, "max_cost": max_cost,
                       "max_mean_latency_ms": max_mean_latency_ms},
    }


def format_gate_text(gate: Dict[str, Any]) -> str:
    lines = [f"Quality gate: {'PASS ✓' if gate['passed'] else 'FAIL ✗'}"]
    for c in gate["checks"]:
        lines.append(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['message']}")
    if not gate["checks"]:
        lines.append("  (no checks evaluated)")
    return "\n".join(lines) + "\n"
