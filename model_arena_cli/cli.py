"""Command line interface: ``arena <command>``.

    arena run --models mock:mock-strong,mock:mock-fast --repeats 3 --report report.html
    arena report run.json --format html --out report.html
    arena diff run_a.json run_b.json
    arena models [--provider openai]
    arena gate run.json --min-pass-rate 0.8 --max-cost 0.01
    arena route-sim run.json --cache-hit-rate 0.5
    arena init ./arena-demo
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .diff import diff_runs, render_diff_markdown, render_diff_text
from .errors import ArenaError, ConfigError
from .gate import evaluate_gate, format_gate_text
from .pricing import PricingRegistry
from .providers import PROVIDERS, mock_model_names
from .report import render_html, render_markdown, render_table, to_csv, write_report
from .routing import render_routes_markdown, render_routes_text, simulate_routes
from .runner import RunConfig, run_arena
from .stats import summarize_run

DEFAULT_MOCK_MODELS = ["mock:mock-strong", "mock:mock-mid", "mock:mock-fast", "mock:mock-cheap"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _load_run(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise ConfigError(f"Run file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            run = json.load(fh)
    except ValueError as exc:
        raise ConfigError(f"Invalid JSON in run file {path}: {exc}")
    if not isinstance(run, dict) or not isinstance(run.get("attempts"), list):
        raise ConfigError(f"{path} is not an arena run file (missing 'attempts' list)")
    return run


def _save_json(obj: Any, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _pricing_paths(args) -> List[str]:
    paths: List[str] = []
    env = os.environ.get("ARENA_PRICING")
    if env:
        paths.extend(p for p in env.split(os.pathsep) if p)
    for p in getattr(args, "pricing", None) or []:
        paths.append(p)
    return paths


def _comma_list(s: Optional[str]) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _progress_printer(quiet: bool):
    def cb(done: int, total: int, attempt: Dict[str, Any]) -> None:
        if quiet:
            return
        mark = "✓" if attempt.get("passed") else ("!" if attempt.get("error") else "✗")
        err = attempt.get("error")
        suffix = f"  ({err['kind']})" if err else f"  score {attempt.get('score', 0):.2f}  {attempt.get('latency_ms', 0):.0f} ms"
        sys.stderr.write(f"[{done:>3}/{total}] {attempt.get('model_id')} · {attempt.get('task_id')} {mark}{suffix}\n")
        sys.stderr.flush()
    return cb


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_run(args) -> int:
    models = _comma_list(args.models)
    if not models and args.provider == "mock":
        models = DEFAULT_MOCK_MODELS
    config = RunConfig(repeats=args.repeats, temperature=args.temperature, max_tokens=args.max_tokens,
                       timeout_s=args.timeout, retries=args.retries, retry_backoff_s=args.retry_backoff,
                       stream=not args.no_stream, concurrency=args.concurrency)
    run = run_arena(args.suite, models=models or None, config=config, pricing_paths=_pricing_paths(args),
                    default_provider=args.provider, base_url=args.base_url,
                    progress=_progress_printer(args.quiet))
    gate = None
    if args.min_pass_rate is not None or args.max_cost is not None or args.max_mean_latency_ms is not None:
        gate = evaluate_gate(run, min_pass_rate=args.min_pass_rate, max_cost=args.max_cost,
                             max_mean_latency_ms=args.max_mean_latency_ms, models=_comma_list(args.gate_models) or None)
        run["gate"] = gate
    _save_json(run, args.out)
    written: List[str] = [args.out]
    if args.report:
        write_report(run, args.report)
        written.append(args.report)
    fmt = args.format
    if fmt == "json":
        sys.stdout.write(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    elif fmt == "csv":
        sys.stdout.write(to_csv(run, rows="matrix"))
    elif fmt == "md":
        sys.stdout.write(render_markdown(run))
    elif fmt == "html":
        sys.stdout.write(render_html(run))
    else:
        sys.stdout.write(render_table(run))
        if gate:
            sys.stdout.write("\n" + format_gate_text(gate))
    if fmt != "json":
        sys.stdout.flush()
        sys.stderr.write("\nSaved run: " + ", ".join(written) + "\n")
        sys.stderr.flush()
    if gate is not None and not gate["passed"]:
        return 3
    return 0


def cmd_report(args) -> int:
    run = _load_run(args.run)
    fmt = args.format
    if args.out:
        if not fmt:
            write_report(run, args.out)
            ext = os.path.splitext(args.out)[1] or ".txt"
            print(f"Wrote {ext.lstrip('.').upper() or 'text'} report to {args.out}")
            return 0
        write_report(run, args.out, fmt=fmt)
        print(f"Wrote {fmt.upper()} report to {args.out}")
        return 0
    fmt = fmt or "table"
    if fmt == "html":
        sys.stdout.write(render_html(run))
    elif fmt == "md":
        sys.stdout.write(render_markdown(run))
    elif fmt == "csv":
        sys.stdout.write(to_csv(run, rows=args.csv_rows))
    elif fmt == "json":
        sys.stdout.write(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    else:
        sys.stdout.write(render_table(run))
    return 0


def cmd_diff(args) -> int:
    a = _load_run(args.run_a)
    b = _load_run(args.run_b)
    diff = diff_runs(a, b, threshold=args.threshold)
    if args.format == "json":
        text = json.dumps(diff, ensure_ascii=False, indent=2) + "\n"
    elif args.format == "md":
        text = render_diff_markdown(diff)
    else:
        text = render_diff_text(diff)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"Wrote diff report to {args.out}")
    else:
        sys.stdout.write(text)
    if args.fail_on_regression and diff["summary"]["regressions"] > 0:
        sys.stderr.write(f"\nFAIL: {diff['summary']['regressions']} regression(s) detected\n")
        return 3
    return 0


def cmd_models(args) -> int:
    reg = PricingRegistry.load(_pricing_paths(args))
    entries = reg.list(provider=args.provider, verified_only=args.verified_only)
    if args.json:
        print(json.dumps({"updated_at": reg.updated_at, "models": [e.as_dict() for e in entries]},
                         ensure_ascii=False, indent=2))
        return 0
    print(f"Pricing registry (USD per 1M tokens) · updated {reg.updated_at}")
    header = f"{'provider':<14} {'model':<22} {'input':>7} {'output':>7} {'cached':>7}  {'verified':<8} {'synthetic':<9} source"
    print(header)
    print("-" * (len(header) + 10))
    for e in entries:
        print(f"{e.provider:<14} {e.model:<22} {e.input_per_mtok:>7.3g} {e.output_per_mtok:>7.3g} "
              f"{(f'{e.cached_input_per_mtok:.4g}' if e.cached_input_per_mtok is not None else 'n/a'):>7}  "
              f"{('yes' if e.verified else 'NO'):<8} {('yes' if e.synthetic else 'no'):<9} "
              f"{e.source_url or '-'}")
    print()
    print("verified=NO entries are synthetic (mock provider) or indicative — confirm prices on the vendor page.")
    sources = sorted({e.source_url for e in entries if e.source_url})
    if sources:
        print("Sources: " + ", ".join(sources))
    return 0


def cmd_gate(args) -> int:
    run = _load_run(args.run)
    min_pr, max_cost, max_lat = args.min_pass_rate, args.max_cost, args.max_mean_latency_ms
    if min_pr is None and max_cost is None and max_lat is None:
        recorded = (run.get("gate") or {}).get("thresholds") or {}
        min_pr, max_cost, max_lat = (recorded.get("min_pass_rate"), recorded.get("max_cost"),
                                     recorded.get("max_mean_latency_ms"))
    gate = evaluate_gate(run, min_pass_rate=min_pr, max_cost=max_cost, max_mean_latency_ms=max_lat,
                         models=_comma_list(args.models) or None)
    if args.json:
        print(json.dumps(gate, ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(format_gate_text(gate))
    return 0 if gate["passed"] else 3


def cmd_route_sim(args) -> int:
    run = _load_run(args.run)
    thresholds = tuple(float(x) for x in _comma_list(args.thresholds)) or (0.5, 0.75, 0.9, 1.0)
    res = simulate_routes(run, thresholds=thresholds, cache_hit_rate=args.cache_hit_rate,
                          max_accuracy_drop=args.max_accuracy_drop)
    if args.format == "json":
        text = json.dumps(res, ensure_ascii=False, indent=2) + "\n"
    elif args.format == "md":
        text = render_routes_markdown(res, top=args.top)
    else:
        text = render_routes_text(res, top=args.top)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"Wrote routing simulation to {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_init(args) -> int:
    target = os.path.abspath(args.dir)
    os.makedirs(target, exist_ok=True)
    files: Dict[str, Any] = {
        "arena.config.json": {
            "schema": "arena-config-v1",
            "suite": "default",
            "models": ["mock:mock-strong", "mock:mock-mid", "mock:mock-fast", "mock:mock-cheap"],
            "repeats": 3,
            "temperature": 0,
            "pricing_files": ["pricing.local.json"],
            "gate": {"min_pass_rate": 0.8, "max_cost": 1.0},
            "notes": "Template read by humans/CI. Copy the model list into `arena run --models ...`. "
                     "To call real providers export XAI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY or "
                     "OPENAI_COMPAT_BASE_URL, e.g. "
                     "`arena run --models grok:grok-4.7,openai:gpt-6.1-terra,anthropic:claude-haiku-5.5`.",
        },
        "pricing.local.json": {
            "schema": "arena-pricing-v1",
            "currency": "USD",
            "unit": "per 1M tokens",
            "updated_at": "2026-12-25",
            "notes": "Local price overrides. Entries replace built-in entries with the same provider+model. "
                     "Set verified=false unless you copied the numbers from the vendor pricing page today.",
            "entries": [
                {
                    "provider": "openai_compat",
                    "model": "my-local-model",
                    "input_per_mtok": 0.0,
                    "output_per_mtok": 0.0,
                    "cached_input_per_mtok": None,
                    "verified": False,
                    "source_url": None,
                    "fetched_at": "2026-12-25",
                    "source_note": "EXAMPLE ONLY — local Ollama/vLLM models cost $0 per token; replace with your numbers.",
                }
            ],
        },
        "suites/custom.suite.json": {
            "name": "custom",
            "version": "0.1",
            "description": "Starter suite — replace with your own tasks. Every task needs id, category, prompt, "
                           "grader and mock answers (tiers: perfect/accurate/good/partial/basic/weak).",
            "defaults": {"temperature": 0, "max_tokens": 300},
            "tasks": [
                {
                    "id": "capital_exact",
                    "category": "knowledge",
                    "prompt": "What is the capital of France? Reply with the city name only.",
                    "grader": {"type": "exact", "expected": "Paris"},
                    "mock": {"answers": {"correct": "Paris", "wrong": "Lyon"},
                             "tiers": {"perfect": "correct", "accurate": "correct", "good": "correct",
                                       "partial": "correct", "basic": "wrong", "weak": "wrong"}},
                },
                {
                    "id": "json_person",
                    "category": "extraction",
                    "prompt": "Return JSON {\"name\": string, \"age\": integer} for: 'Mina is 29 years old.'",
                    "grader": {"type": "json_schema", "schema": {
                        "type": "object", "required": ["name", "age"], "additionalProperties": False,
                        "properties": {"name": {"type": "string", "equals": "Mina"},
                                       "age": {"type": "integer", "minimum": 29, "maximum": 29}}}},
                    "mock": {"answers": {"correct": "{\"name\": \"Mina\", \"age\": 29}",
                                         "wrong": "{\"name\": \"Mina\", \"age\": \"29\"}"},
                             "tiers": {"perfect": "correct", "accurate": "correct", "good": "correct",
                                       "partial": "wrong", "basic": "wrong", "weak": "wrong"}},
                },
            ],
        },
        "README.md": (
            "# Arena workspace\n\n"
            "```bash\n"
            "arena run --suite default --models mock:mock-strong,mock:mock-mid --repeats 3 \\\n"
            "  --out run.json --report report.html --min-pass-rate 0.8\n"
            "arena route-sim run.json --cache-hit-rate 0.5\n"
            "arena report run.json --format md\n"
            "```\n\n"
            "Real providers: export `XAI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or set "
            "`OPENAI_COMPAT_BASE_URL` (+ optional `OPENAI_COMPAT_API_KEY`) for Ollama / vLLM / LM Studio.\n\n"
            "Custom suite: `arena run --suite suites/custom.suite.json --models mock:mock-strong`.\n"
            "Custom prices: `--pricing pricing.local.json`.\n"
        ),
    }
    created, skipped = [], []
    for rel, content in files.items():
        path = os.path.join(target, rel)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if os.path.exists(path) and not args.force:
            skipped.append(rel)
            continue
        if rel.endswith(".json"):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(content, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)
        created.append(rel)
    print(f"Initialized arena workspace in {target}")
    for f in created:
        print(f"  created  {f}")
    for f in skipped:
        print(f"  skipped  {f} (exists; use --force to overwrite)")
    print("\nNext steps:")
    print(f"  cd {target}")
    print("  arena run --models mock:mock-strong,mock:mock-mid,mock:mock-fast --repeats 3 --out run.json --report report.html")
    print("  arena route-sim run.json")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="arena",
                                description="Benchmark LLM providers on tokens, cost, latency (TTFT + total) and "
                                            "accuracy; Pareto frontier, diff, routing simulation and CI gates.")
    p.add_argument("--version", action="version", version=f"model-arena-cli {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("run", help="Run a benchmark suite across models")
    s.add_argument("--suite", default="default", help="'default' or a path to a suite JSON")
    s.add_argument("--models", help="Comma list of provider:model specs (default: 4 mock models)")
    s.add_argument("--provider", choices=list(PROVIDERS), help="Default provider for bare model names")
    s.add_argument("--repeats", type=int, default=1)
    s.add_argument("--temperature", type=float, default=None, help="Override temperature for all tasks (default: suite default)")
    s.add_argument("--max-tokens", type=int, default=512)
    s.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    s.add_argument("--retries", type=int, default=1, help="Retries for transient errors (timeout/429/5xx/bad JSON)")
    s.add_argument("--retry-backoff", type=float, default=0.5, help="Base backoff seconds (exponential)")
    s.add_argument("--concurrency", type=int, default=4)
    s.add_argument("--no-stream", action="store_true", help="Disable SSE streaming (TTFT == latency)")
    s.add_argument("--base-url", help="Override base URL (required for openai_compat unless env is set)")
    s.add_argument("--pricing", action="append", help="Pricing override JSON (repeatable)")
    s.add_argument("--out", default="arena-run.json", help="Where to save the run JSON")
    s.add_argument("--report", help="Also write a report; format from extension (.html/.md/.csv/.json)")
    s.add_argument("--format", choices=["table", "json", "csv", "md", "html"], default="table",
                   help="What to print to stdout")
    s.add_argument("--min-pass-rate", type=float, help="CI gate: minimum pass rate per gated model")
    s.add_argument("--max-cost", type=float, help="CI gate: maximum total cost (USD) per gated model")
    s.add_argument("--max-mean-latency-ms", type=float, help="CI gate: maximum mean latency (ms)")
    s.add_argument("--gate-models", help="Comma list of models the gate applies to (default: all)")
    s.add_argument("--quiet", action="store_true", help="Hide per-call progress")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("report", help="Render a saved run as table / md / csv / html / json")
    s.add_argument("run")
    s.add_argument("--format", choices=["table", "md", "csv", "html", "json"])
    s.add_argument("--csv-rows", choices=["matrix", "summary"], default="matrix")
    s.add_argument("--out", "-o")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("diff", help="Regression diff between two runs")
    s.add_argument("run_a")
    s.add_argument("run_b")
    s.add_argument("--format", choices=["text", "md", "json"], default="text")
    s.add_argument("--threshold", type=float, default=0.0, help="Minimum pass-rate delta to count")
    s.add_argument("--out", "-o")
    s.add_argument("--fail-on-regression", action="store_true", help="Exit 3 when any regression is found")
    s.set_defaults(func=cmd_diff)

    s = sub.add_parser("models", help="List the pricing registry")
    s.add_argument("--provider")
    s.add_argument("--verified-only", action="store_true")
    s.add_argument("--pricing", action="append")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("gate", help="Evaluate CI quality gates on a saved run")
    s.add_argument("run")
    s.add_argument("--min-pass-rate", type=float)
    s.add_argument("--max-cost", type=float, help="Maximum total cost (USD) per model")
    s.add_argument("--max-mean-latency-ms", type=float)
    s.add_argument("--models", help="Comma list of models to gate (default: all)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_gate)

    s = sub.add_parser("route-sim", help="Simulate routing (cheap→premium cascade / pre-route) and prompt caching")
    s.add_argument("run")
    s.add_argument("--thresholds", default="0.5,0.75,0.9,1.0")
    s.add_argument("--cache-hit-rate", type=float, default=0.5,
                   help="Fraction of prompt tokens served from cached-input price (0..1)")
    s.add_argument("--max-accuracy-drop", type=float, default=0.02,
                   help="Recommendation may give up at most this much accuracy vs the best model")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--format", choices=["table", "md", "json"], default="table")
    s.add_argument("--out", "-o")
    s.set_defaults(func=cmd_route_sim)

    s = sub.add_parser("init", help="Create a starter arena workspace (config, pricing override, custom suite)")
    s.add_argument("dir", nargs="?", default="arena-workspace")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_init)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ArenaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
