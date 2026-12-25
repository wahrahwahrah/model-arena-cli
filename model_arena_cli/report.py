"""Reports: terminal tables, Markdown, CSV and a self-contained HTML report
(inline SVG Pareto scatter + task pass/fail matrix, no external assets)."""

from __future__ import annotations

import csv
import html as html_mod
import io
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from .pareto import pareto_from_summary
from .stats import summarize_run

PALETTE = ["#6366f1", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#a855f7",
           "#ec4899", "#14b8a6", "#84cc16", "#f97316"]


def _ensure(run: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``run`` with summary/pareto recomputed from attempts
    (embedded summaries can be stale if attempts were edited or the run was
    produced by an older tool version)."""
    run = dict(run)
    run["summary"] = summarize_run(run)
    run["pareto"] = pareto_from_summary(run["summary"])
    return run


def _money(x: Optional[float], digits: int = 6) -> str:
    if x is None:
        return "n/a"
    if x == 0:
        return "$0"
    if x >= 1:
        return f"${x:,.4f}"
    return f"${x:.{digits}f}".rstrip("0").rstrip(".") if False else (f"${x:.{digits}f}")


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _ms(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.1f}"


# ---------------------------------------------------------------------------
# terminal / markdown
# ---------------------------------------------------------------------------
def _model_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    return sorted(summary["models"], key=lambda m: (-m["pass_rate"], m.get("cost_per_task_usd") or 0, m["id"]))


def render_table(run: Dict[str, Any], show_matrix: bool = True) -> str:
    run = _ensure(run)
    summary = run["summary"]
    lines: List[str] = []
    suite = run.get("suite") or {}
    lines.append(f"Arena results — {run.get('run_id')} · suite {suite.get('name')} v{suite.get('version')} "
                 f"({summary['n_tasks']} tasks) · {len(summary['models'])} models · "
                 f"repeats {run.get('config', {}).get('repeats', 1)}")
    lines.append("")
    header = f"{'model':<26} {'pass%':>7} {'score':>6} {'P50ms':>8} {'P95ms':>8} {'TTFTms':>8} " \
             f"{'cost/task':>12} {'total$':>11} {'$/pass':>12} {'err':>4}  pricing"
    lines.append(header)
    lines.append("-" * len(header))
    for m in _model_rows(summary):
        pricing_tag = "verified" if m.get("verified_pricing") else ("synthetic" if m.get("synthetic_pricing") else
                                                                   ("unverified" if m.get("priced") else "NO PRICE"))
        lines.append(f"{m['id']:<26} {_pct(m['pass_rate']):>7} {m['mean_score']:>6.3f} "
                     f"{_ms(m['p50_latency_ms']):>8} {_ms(m['p95_latency_ms']):>8} {_ms(m['mean_ttft_ms']):>8} "
                     f"{_money(m['cost_per_task_usd']):>12} {_money(m['total_cost_usd'], 4):>11} "
                     f"{_money(m['cost_per_pass_usd']):>12} {m['errors']:>4}  {pricing_tag}")
    frontier = run["pareto"]["frontier"]
    lines.append("")
    lines.append("Pareto frontier (accuracy ↑ · cost/task ↓): " +
                 (" → ".join(f"{p['id']} ({_pct(p['pass_rate'])}, {_money(p['cost_per_task_usd'])})" for p in frontier)
                  if frontier else "(none priced)"))
    for d in run["pareto"].get("dominated", []):
        lines.append(f"  dominated: {d['id']} ({_pct(d['pass_rate'])}, {_money(d['cost_per_task_usd'])}) "
                     f"by {', '.join(d.get('dominated_by', []))}")
    for u in run["pareto"].get("unpriced", []):
        lines.append(f"  unpriced: {u.get('id')} (no pricing entry — cost unknown)")
    if show_matrix:
        lines.append("")
        lines.append("Task matrix (✓ all passed, ◐ partial, ✗ failed, ! error)")
        mids = [m["id"] for m in _model_rows(summary)]
        short = [_short_id(mid) for mid in mids]
        col_w = max([len(s) for s in short] + [9])
        label_w = max([len(f"{t['id']} ({t['category']})") for t in summary["tasks"]] + [12])
        lines.append(f"{'task':<{label_w}}  " + "  ".join(f"{s:>{col_w}}" for s in short))
        for t in summary["tasks"]:
            label = f"{t['id']} ({t['category']})"
            cells = []
            for mid in mids:
                c = (t.get("models") or {}).get(mid)
                if c is None:
                    cells.append(f"{'·':>{col_w}}")
                elif c.get("errors") and c["passed"] == 0 and c["pass_rate"] == 0:
                    cells.append(f"{'!'+str(c['errors']):>{col_w}}")
                elif c["pass_rate"] >= 0.999:
                    cells.append(f"{'✓':>{col_w}}")
                elif c["pass_rate"] <= 0.001:
                    cells.append(f"{'✗':>{col_w}}")
                else:
                    cells.append(f"{'◐'+str(round(c['pass_rate']*100))+'%':>{col_w}}")
            lines.append(f"{label:<{label_w}}  " + "  ".join(cells))
    return "\n".join(lines) + "\n"


def _short_id(mid: str) -> str:
    return mid.split(":", 1)[1] if ":" in mid else mid


def render_markdown(run: Dict[str, Any]) -> str:
    run = _ensure(run)
    s = run["summary"]
    suite = run.get("suite") or {}
    lines: List[str] = []
    lines.append(f"# Model Arena report — `{run.get('run_id')}`")
    lines.append("")
    lines.append(f"- Suite: **{suite.get('name')}** v{suite.get('version')} · {s['n_tasks']} tasks · "
                 f"repeats {run.get('config', {}).get('repeats', 1)} · created {run.get('created_at')}")
    lines.append(f"- Models: {', '.join('`' + m['id'] + '`' for m in s['models'])}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Model | Pass rate | Score | P50 ms | P95 ms | TTFT ms | Cost/task | Total cost | $/pass | Errors | Pricing |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for m in _model_rows(s):
        pricing_tag = "verified" if m.get("verified_pricing") else ("synthetic" if m.get("synthetic_pricing") else
                                                                   ("unverified" if m.get("priced") else "no price"))
        lines.append(f"| `{m['id']}` | {_pct(m['pass_rate'])} | {m['mean_score']:.3f} | {_ms(m['p50_latency_ms'])} | "
                     f"{_ms(m['p95_latency_ms'])} | {_ms(m['mean_ttft_ms'])} | {_money(m['cost_per_task_usd'])} | "
                     f"{_money(m['total_cost_usd'], 4)} | {_money(m['cost_per_pass_usd'])} | {m['errors']} | {pricing_tag} |")
    lines.append("")
    lines.append("## Pareto frontier (accuracy ↑ vs cost/task ↓)")
    lines.append("")
    lines.append("| # | Model | Pass rate | Cost/task | $/pass | P95 ms |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: |")
    for i, p in enumerate(run["pareto"]["frontier"], 1):
        lines.append(f"| {i} | `{p['id']}` | {_pct(p['pass_rate'])} | {_money(p['cost_per_task_usd'])} | "
                     f"{_money(p.get('cost_per_pass_usd'))} | {_ms(p.get('p95_latency_ms'))} |")
    if not run["pareto"]["frontier"]:
        lines.append("| — | _no priced models_ | | | | |")
    if run["pareto"].get("dominated"):
        lines.append("")
        lines.append("Dominated: " + ", ".join(f"`{d['id']}` (by {', '.join(d['dominated_by'])})"
                                                 for d in run["pareto"]["dominated"]))
    lines.append("")
    lines.append("## Task matrix")
    lines.append("")
    mids = [m["id"] for m in _model_rows(s)]
    lines.append("| Task | Category | " + " | ".join(f"`{_short_id(m)}`" for m in mids) + " |")
    lines.append("| --- | --- | " + " | ".join("---:" for _ in mids) + " |")
    for t in s["tasks"]:
        cells = []
        for mid in mids:
            c = (t.get("models") or {}).get(mid)
            if c is None:
                cells.append("·")
            elif c.get("errors") and c["passed"] == 0:
                cells.append(f"! ({c['errors']})")
            else:
                cells.append("✓" if c["pass_rate"] >= 0.999 else ("✗" if c["pass_rate"] <= 0.001 else f"◐ {c['pass_rate']*100:.0f}%"))
        lines.append(f"| `{t['id']}` | {t['category']} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def to_csv(run: Dict[str, Any], rows: str = "matrix") -> str:
    run = _ensure(run)
    s = run["summary"]
    buf = io.StringIO()
    if rows == "summary":
        fields = ["model", "provider", "pass_rate", "mean_score", "p50_latency_ms", "p95_latency_ms", "mean_ttft_ms",
                  "attempts", "passed", "errors", "prompt_tokens", "completion_tokens", "total_cost_usd",
                  "cost_per_task_usd", "cost_per_pass_usd", "priced", "verified_pricing", "on_pareto_frontier"]
        w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        front = {p["id"] for p in run["pareto"]["frontier"]}
        for m in s["models"]:
            row = {k: m.get(k) for k in fields}
            row["model"] = m["id"]
            row["on_pareto_frontier"] = m["id"] in front
            w.writerow(row)
        return buf.getvalue()
    fields = ["model", "provider", "task", "category", "attempts", "passed", "pass_rate", "mean_score",
              "mean_latency_ms", "mean_cost_usd", "errors"]
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    meta = {m["id"]: m for m in s["models"]}
    for m in s["models"]:
        mid = m["id"]
        for t in s["tasks"]:
            c = (t.get("models") or {}).get(mid)
            if c is None:
                continue
            w.writerow({"model": mid, "provider": meta[mid].get("provider", ""), "task": t["id"],
                        "category": t["category"], **c})
    return buf.getvalue()


# ---------------------------------------------------------------------------
# HTML report (self-contained)
# ---------------------------------------------------------------------------
def _esc(x: Any) -> str:
    return html_mod.escape(str(x), quote=True)


def _nice_ticks(lo: float, hi: float, count: int = 5) -> List[float]:
    if hi <= lo:
        return [lo]
    ticks = []
    e = math.floor(math.log10(lo)) - 1
    while e <= math.ceil(math.log10(hi)) + 1:
        for m in (1, 2, 5):
            v = m * (10 ** e)
            if lo <= v <= hi:
                ticks.append(v)
        e += 1
    if len(ticks) > count + 1:
        step = math.ceil(len(ticks) / count)
        ticks = ticks[::step]
    return sorted(ticks)


def _fmt_tick(v: float) -> str:
    if v == 0:
        return "$0"
    if v >= 1:
        return f"${v:g}"
    s = f"{v:.8f}".rstrip("0").rstrip(".")
    return "$" + s


def _pareto_svg(summary: Dict[str, Any], pareto: Dict[str, Any], colors: Dict[str, str]) -> str:
    W, H = 900, 430
    L, R, T, B = 68, 150, 34, 56
    pw, ph = W - L - R, H - T - B
    points = []
    for m in summary["models"]:
        cost = m.get("cost_per_task_usd")
        if cost is None:
            continue
        points.append({"id": m["id"], "acc": m["pass_rate"], "cost": max(float(cost), 1e-9),
                       "lat": m.get("p95_latency_ms"), "cost_pass": m.get("cost_per_pass_usd")})
    if not points:
        return ('<svg viewBox="0 0 900 120" class="chart" role="img" aria-label="No priced models">'
                '<text x="450" y="64" text-anchor="middle" class="empty-note">No priced models to plot</text></svg>')
    xs = [math.log10(p["cost"]) for p in points]
    xmin, xmax = min(xs), max(xs)
    if xmax - xmin < 0.5:
        c = (xmin + xmax) / 2
        xmin, xmax = c - 0.5, c + 0.5
    pad = (xmax - xmin) * 0.08
    xmin, xmax = xmin - pad, xmax + pad
    accs = [p["acc"] for p in points]
    ymin = max(0.0, math.floor((min(accs) - 0.05) * 10) / 10)
    ymax = min(1.05, math.ceil((max(accs) + 0.05) * 10) / 10 if max(accs) < 1 else 1.04)
    if ymax <= ymin:
        ymax = ymin + 0.1

    def X(c: float) -> float:
        return L + (math.log10(max(c, 1e-9)) - xmin) / (xmax - xmin) * pw

    def Y(a: float) -> float:
        return T + ph - (a - ymin) / (ymax - ymin) * ph

    out: List[str] = []
    out.append(f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Accuracy versus cost per task">')
    out.append(f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" rx="6" fill="#fbfcfe" stroke="#e2e8f0"/>')
    # horizontal grid + y ticks
    n_yt = 5
    for i in range(n_yt + 1):
        v = ymin + (ymax - ymin) * i / n_yt
        y = Y(v)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" stroke="#eef2f7" stroke-width="1"/>')
        out.append(f'<text x="{L-8}" y="{y+4:.1f}" text-anchor="end" class="tick">{v*100:.0f}%</text>')
    # x ticks (log)
    for v in _nice_ticks(10 ** xmin, 10 ** xmax):
        x = X(v)
        out.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T+ph}" stroke="#eef2f7" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{T+ph+18}" text-anchor="middle" class="tick">{_fmt_tick(v)}</text>')
    out.append(f'<text x="{L + pw/2:.1f}" y="{H-10}" text-anchor="middle" class="axis-label">Cost per task (USD, log scale)</text>')
    out.append(f'<text x="16" y="{T + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 16 {T+ph/2:.1f})" class="axis-label">Accuracy (pass rate)</text>')
    # frontier staircase
    fr = [p for p in points if p["id"] in {f["id"] for f in pareto["frontier"]}]
    fr.sort(key=lambda p: p["cost"])
    if len(fr) >= 1:
        d = [f"M {L} {Y(fr[0]['acc']):.1f}"]
        prev_y = Y(fr[0]["acc"])
        for i, p in enumerate(fr):
            x, y = X(p["cost"]), Y(p["acc"])
            if i == 0:
                d.append(f"L {x:.1f} {y:.1f}")
            else:
                d.append(f"L {x:.1f} {prev_y:.1f}")
                d.append(f"L {x:.1f} {y:.1f}")
            prev_y = y
        d.append(f"L {L+pw} {prev_y:.1f}")
        out.append(f'<path d="{" ".join(d)}" fill="none" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5 4"/>')
    front_ids = {f["id"] for f in pareto["frontier"]}
    # points (non-frontier first so frontier draws on top)
    for p in sorted(points, key=lambda q: (q["id"] in front_ids, q["acc"])):
        x, y = X(p["cost"]), Y(p["acc"])
        on = p["id"] in front_ids
        r = 9 if on else 6.5
        col = colors.get(p["id"], "#64748b")
        tip = f"{p['id']} · pass {p['acc']*100:.1f}% · ${p['cost']:.6f}/task · $/pass {_fmt_tick(p['cost_pass']) if p['cost_pass'] is not None else 'n/a'}"
        out.append(f'<g><title>{_esc(tip)}</title>')
        if on:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r+5}" fill="{col}" opacity="0.14"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
        out.append('</g>')
        out.append(f'<text x="{x+13:.1f}" y="{y-9:.1f}" class="point-label">{_esc(_short_id(p["id"]))}</text>')
    # legend on the right
    lx = L + pw + 18
    out.append(f'<text x="{lx}" y="{T+12}" class="legend-title">Models</text>')
    for i, m in enumerate(_model_rows(summary)):
        y = T + 30 + i * 20
        col = colors.get(m["id"], "#64748b")
        out.append(f'<circle cx="{lx+5}" cy="{y-4}" r="5" fill="{col}"/>')
        out.append(f'<text x="{lx+16}" y="{y}" class="legend-item">{_esc(_short_id(m["id"]))}</text>')
        if m["id"] in front_ids:
            out.append(f'<text x="{W-10}" y="{y}" text-anchor="end" class="legend-frontier">frontier</text>')
    out.append(f'<text x="{lx}" y="{T+30+len(summary["models"])*20+8}" class="legend-note">dashed line = Pareto frontier</text>')
    out.append("</svg>")
    return "".join(out)


def render_html(run: Dict[str, Any]) -> str:
    run = _ensure(run)
    s = run["summary"]
    pareto = run["pareto"]
    suite = run.get("suite") or {}
    mids = [m["id"] for m in s["models"]]
    colors = {mid: PALETTE[i % len(PALETTE)] for i, mid in enumerate(mids)}
    front_ids = [f["id"] for f in pareto["frontier"]]
    frontier_set = set(front_ids)
    meta = {m["id"]: m for m in s["models"]}

    # KPI cards
    best = max(s["models"], key=lambda m: (m["pass_rate"], -(m.get("cost_per_task_usd") or 0)), default=None)
    priced = [m for m in s["models"] if m.get("cost_per_task_usd") is not None]
    cheapest = min(priced, key=lambda m: m["cost_per_task_usd"], default=None)
    fastest = min([m for m in s["models"] if m.get("p50_latency_ms") is not None],
                  key=lambda m: m["p50_latency_ms"], default=None)
    cards = []
    if best:
        cards.append(("Best accuracy", _short_id(best["id"]), f"{_pct(best['pass_rate'])} pass · score {best['mean_score']:.3f}"))
    if cheapest:
        cards.append(("Cheapest per task", _short_id(cheapest["id"]), f"{_money(cheapest['cost_per_task_usd'])} / task"))
    if fastest:
        cards.append(("Fastest P50", _short_id(fastest["id"]), f"{_ms(fastest['p50_latency_ms'])} ms · TTFT {_ms(fastest['mean_ttft_ms'])} ms"))
    cards.append(("Pareto frontier", f"{len(front_ids)} / {len(mids)}", "non-dominated models (accuracy ↑ · cost ↓)"))
    cards_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{_esc(a)}</div><div class="kpi-value">{_esc(b)}</div>'
        f'<div class="kpi-sub">{_esc(c)}</div></div>' for a, b, c in cards)

    # summary table
    rows_html = []
    for m in _model_rows(s):
        pricing_tag = ("verified" if m.get("verified_pricing") else
                       "synthetic" if m.get("synthetic_pricing") else
                       "unverified" if m.get("priced") else "no price")
        on = m["id"] in frontier_set
        rows_html.append(
            "<tr>" + f'<td class="model-cell"><span class="dot" style="background:{colors[m["id"]]}"></span>'
                     f'<span class="mono">{_esc(m["id"])}</span>{"<span class=\"badge\">frontier</span>" if on else ""}</td>'
            + f'<td class="num"><strong>{_pct(m["pass_rate"])}</strong></td>'
            + f'<td class="num">{m["mean_score"]:.3f}</td>'
            + f'<td class="num">{_ms(m["p50_latency_ms"])}</td><td class="num">{_ms(m["p95_latency_ms"])}</td>'
            + f'<td class="num">{_ms(m["mean_ttft_ms"])}</td>'
            + f'<td class="num">{_money(m["cost_per_task_usd"])}</td><td class="num">{_money(m["total_cost_usd"], 4)}</td>'
            + f'<td class="num">{_money(m["cost_per_pass_usd"])}</td>'
            + f'<td class="num">{m["errors"]}</td><td><span class="tag tag-{pricing_tag.replace(" ", "-")}">{_esc(pricing_tag)}</span></td>'
            + "</tr>")

    # task matrix
    def cell_bg(rate: float) -> str:
        if rate >= 0.999:
            return "#dcfce7"
        if rate <= 0.001:
            return "#fee2e2"
        # interpolate amber
        return "#fef3c7"

    matrix_rows = []
    last_cat = None
    for t in s["tasks"]:
        if t["category"] != last_cat:
            matrix_rows.append(f'<tr class="cat-row"><td colspan="{len(mids)+1}">{_esc(t["category"])}</td></tr>')
            last_cat = t["category"]
        cells = []
        for mid in mids:
            c = (t.get("models") or {}).get(mid)
            if c is None:
                cells.append('<td class="matrix-cell na">·</td>')
                continue
            rate = c["pass_rate"]
            if c.get("errors") and c["passed"] == 0:
                mark = "!"
            elif rate >= 0.999:
                mark = "✓"
            elif rate <= 0.001:
                mark = "✗"
            else:
                mark = f"{rate*100:.0f}%"
            tip = (f"{t['id']} × {mid}\npass {c['passed']}/{c['attempts']} ({rate*100:.0f}%) · score {c['mean_score']:.3f}"
                   f" · {_ms(c.get('mean_latency_ms'))} ms · {_money(c.get('mean_cost_usd'))}")
            cells.append(f'<td class="matrix-cell" style="background:{cell_bg(rate)}" title="{_esc(tip)}">{mark}</td>')
        matrix_rows.append(f'<tr><td class="task-cell"><span class="mono">{_esc(t["id"])}</span></td>{"".join(cells)}</tr>')
    matrix_head = "".join(
        f'<th class="rot"><span><span class="dot" style="background:{colors[mid]}"></span>{_esc(_short_id(mid))}</span></th>'
        for mid in mids)

    # frontier cards
    fcards = []
    for i, p in enumerate(pareto["frontier"]):
        m = meta.get(p["id"], {})
        savings = ""
        if i > 0 and pareto["frontier"][0].get("cost_per_task_usd"):
            cheaper_than_top = (1 - p["cost_per_task_usd"] / pareto["frontier"][-1]["cost_per_task_usd"]) * 100
            savings = f" · {cheaper_than_top:.0f}% cheaper than the top-accuracy frontier model"
        fcards.append(
            f'<div class="fcard" style="border-top-color:{colors.get(p["id"], "#64748b")}">'
            f'<div class="fcard-rank">#{i+1}</div>'
            f'<div class="fcard-model mono">{_esc(p["id"])}</div>'
            f'<div class="fcard-row"><span>{_pct(p["pass_rate"])}</span> pass rate</div>'
            f'<div class="fcard-row"><span>{_money(p["cost_per_task_usd"])}</span> / task</div>'
            f'<div class="fcard-row"><span>{_money(p.get("cost_per_pass_usd"))}</span> / pass</div>'
            f'<div class="fcard-note">{_esc(savings.lstrip(" ·"))}</div></div>')

    # pricing provenance notes
    notes = []
    for m in s["models"]:
        if m.get("synthetic_pricing"):
            notes.append(f"{m['id']}: synthetic mock pricing (not a real product)")
        elif not m.get("priced"):
            notes.append(f"{m['id']}: no pricing entry — cost unknown, excluded from Pareto analysis")
        elif not m.get("verified_pricing"):
            notes.append(f"{m['id']}: unverified pricing — confirm with the vendor before relying on costs")
    gate_html = ""
    if run.get("gate"):
        g = run["gate"]
        cls = "gate-pass" if g.get("passed") else "gate-fail"
        checks = "".join(f'<li class="{"ok" if c["passed"] else "bad"}">{_esc(c["message"])}</li>' for c in g.get("checks", []))
        gate_html = f'<section class="card"><h2>CI quality gate — <span class="{cls}">{"PASS" if g.get("passed") else "FAIL"}</span></h2><ul class="gate-list">{checks}</ul></section>'

    data_json = json.dumps({"run_id": run.get("run_id"), "summary": s, "pareto": pareto}, ensure_ascii=False,
                           separators=(",", ":")).replace("</", "<\\/")
    title = f"Model Arena — {run.get('run_id')}"
    svg = _pareto_svg(s, pareto, colors)
    notes_html = ("<ul class='notes'>" + "".join(f"<li>{_esc(n)}</li>" for n in notes) + "</ul>") if notes else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
:root{{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--bg:#f6f8fb;--card:#ffffff;--accent:#4f46e5;}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}}
.wrap{{max-width:1120px;margin:0 auto;padding:28px 24px 56px}}
header.hero{{background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 55%,#312e81 100%);color:#fff;border-radius:18px;padding:28px 30px 26px;margin-bottom:22px}}
header.hero h1{{margin:0 0 6px;font-size:26px;font-weight:700;letter-spacing:-.02em}}
header.hero .sub{{color:#c7d2fe;font-size:13.5px}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}}
.chip{{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.16);border-radius:999px;padding:4px 12px;font-size:12px;color:#e0e7ff}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-bottom:22px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}}
.kpi-label{{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:600}}
.kpi-value{{font-size:22px;font-weight:700;margin:4px 0 2px;letter-spacing:-.01em;word-break:break-word}}
.kpi-sub{{font-size:12px;color:var(--muted)}}
section.card{{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px 24px;margin-bottom:22px}}
section.card h2{{margin:0 0 4px;font-size:17px;font-weight:650;letter-spacing:-.01em}}
section.card .hint{{color:var(--muted);font-size:12.5px;margin-bottom:14px}}
.chart{{width:100%;height:auto;display:block}}
.chart .tick{{font-size:11px;fill:#64748b;font-variant-numeric:tabular-nums}}
.chart .axis-label{{font-size:12px;fill:#475569;font-weight:600}}
.chart .point-label{{font-size:11px;fill:#334155;font-weight:600}}
.chart .legend-title{{font-size:11px;fill:#64748b;font-weight:700;letter-spacing:.06em;text-transform:uppercase}}
.chart .legend-item{{font-size:11px;fill:#334155}}
.chart .legend-frontier{{font-size:9.5px;fill:#6366f1;font-weight:700}}
.chart .legend-note{{font-size:10px;fill:#94a3b8}}
.chart .empty-note{{font-size:14px;fill:#94a3b8}}
table{{width:100%;border-collapse:separate;border-spacing:0;font-size:13px}}
thead th{{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:650;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}}
td{{padding:8px 10px;border-bottom:1px solid #f1f5f9;vertical-align:middle}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.mono{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;vertical-align:middle}}
.badge{{display:inline-block;margin-left:8px;font-size:10px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;background:#eef2ff;color:#4338ca;border-radius:999px;padding:1px 8px}}
.tag{{font-size:11px;border-radius:6px;padding:1px 7px;font-weight:600}}
.tag-verified{{background:#dcfce7;color:#166534}} .tag-synthetic{{background:#f1f5f9;color:#475569}}
.tag-unverified{{background:#fef3c7;color:#92400e}} .tag-no-price{{background:#fee2e2;color:#991b1b}}
.matrix-wrap{{overflow-x:auto}}
table.matrix{{min-width:560px}}
table.matrix th.rot{{height:70px;text-align:left;vertical-align:bottom;padding-bottom:8px;border-bottom:1px solid var(--line)}}
table.matrix th.rot span{{display:inline-block;white-space:nowrap;font-size:11px;text-transform:none;letter-spacing:0;color:#334155}}
table.matrix td.matrix-cell{{text-align:center;font-weight:700;font-size:12px;border:1px solid #ffffff;border-radius:0;min-width:62px;padding:7px 6px}}
table.matrix td.matrix-cell.na{{background:#f8fafc;color:#cbd5e1}}
table.matrix td.task-cell{{white-space:nowrap;padding-right:14px}}
table.matrix tr.cat-row td{{background:#f8fafc;color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.08em;font-weight:700;padding:6px 10px}}
.fcards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.fcard{{border:1px solid var(--line);border-top:3px solid #6366f1;border-radius:12px;padding:14px 16px;background:#fcfdff}}
.fcard-rank{{font-size:11px;font-weight:700;color:var(--muted);letter-spacing:.06em}}
.fcard-model{{font-weight:700;margin:2px 0 8px;word-break:break-word}}
.fcard-row{{font-size:12.5px;color:var(--muted)}} .fcard-row span{{color:var(--ink);font-weight:650}}
.fcard-note{{font-size:11px;color:var(--muted);margin-top:6px;min-height:16px}}
.notes{{margin:8px 0 0;padding-left:18px;color:#92400e;font-size:12.5px}}
.gate-list{{list-style:none;padding:0;margin:10px 0 0}} .gate-list li{{padding:4px 0;font-size:13px}}
.gate-list li.ok::before{{content:"✓ ";color:#16a34a;font-weight:700}} .gate-list li.bad::before{{content:"✗ ";color:#dc2626;font-weight:700}}
.gate-pass{{color:#16a34a}} .gate-fail{{color:#dc2626}}
footer{{color:var(--muted);font-size:12px;text-align:center;margin-top:8px}}
@media print{{body{{background:#fff}} section.card,.kpi{{break-inside:avoid}}}}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>Model Arena report</h1>
    <div class="sub">{_esc(run.get('run_id'))} · generated from a model-arena-cli benchmark run</div>
    <div class="chips">
      <span class="chip">suite {_esc(suite.get('name'))} v{_esc(suite.get('version'))}</span>
      <span class="chip">{s['n_tasks']} tasks</span>
      <span class="chip">{len(s['models'])} models</span>
      <span class="chip">repeats {_esc(run.get('config', {}).get('repeats', 1))}</span>
      <span class="chip">temp {_esc(run.get('config', {}).get('temperature') if run.get('config', {}).get('temperature') is not None else 'suite default')}</span>
      <span class="chip">{_esc(run.get('created_at', ''))}</span>
    </div>
  </header>
  <div class="kpis">{cards_html}</div>
  {gate_html}
  <section class="card">
    <h2>Accuracy vs cost</h2>
    <div class="hint">Each circle is a model (hover for details). The dashed staircase is the Pareto frontier: no other model is both at least as accurate and no more expensive.</div>
    {svg}
  </section>
  <section class="card">
    <h2>Pareto frontier</h2>
    <div class="hint">Non-dominated models, cheapest first.</div>
    <div class="fcards">{''.join(fcards) or '<div class="hint">No priced models.</div>'}</div>
  </section>
  <section class="card">
    <h2>Model summary</h2>
    <div class="hint">Latency in milliseconds. Cost is USD at the pricing registry rates.</div>
    <div style="overflow-x:auto">
    <table>
      <thead><tr><th>Model</th><th class="num">Pass rate</th><th class="num">Score</th><th class="num">P50</th><th class="num">P95</th>
      <th class="num">TTFT</th><th class="num">Cost / task</th><th class="num">Total cost</th><th class="num">$/pass</th>
      <th class="num">Errors</th><th>Pricing</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    </div>
    {notes_html}
  </section>
  <section class="card">
    <h2>Task pass matrix</h2>
    <div class="hint">Rows are tasks grouped by category, columns are models. ✓ all passed · ✗ failed · % partial (with repeats) · ! error.</div>
    <div class="matrix-wrap">
    <table class="matrix">
      <thead><tr><th>Task</th>{matrix_head}</tr></thead>
      <tbody>{''.join(matrix_rows)}</tbody>
    </table>
    </div>
  </section>
  <footer>model-arena-cli · self-contained report (no external assets) · <span class="mono">{_esc(run.get('run_id'))}</span></footer>
</div>
<script id="run-data" type="application/json">{data_json}</script>
</body>
</html>
"""


def write_report(run: Dict[str, Any], path: str, fmt: Optional[str] = None) -> str:
    """Write a report inferred from the file extension unless ``fmt`` is given."""
    import os
    ext = os.path.splitext(path)[1].lower()
    fmt = (fmt or {".html": "html", ".htm": "html", ".md": "md", ".csv": "csv", ".json": "json",
                   ".txt": "table"}.get(ext, "table")).lower()
    if fmt == "html":
        text = render_html(run)
    elif fmt == "md":
        text = render_markdown(run)
    elif fmt == "csv":
        text = to_csv(run, rows="matrix")
    elif fmt == "json":
        text = json.dumps(run, ensure_ascii=False, indent=2) + "\n"
    else:
        text = render_table(run)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text
