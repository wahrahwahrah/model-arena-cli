# model-arena-cli

**Benchmark Grok (xAI) / OpenAI / Anthropic / any OpenAI-compatible endpoint on the same task suite — tokens, cost, latency (TTFT + total), accuracy — and find the Pareto-optimal models. Plus trace replay, regression diff, routing simulation and CI quality gates.**

- **Pluggable provider adapters** — `grok` (xAI), `openai`, `anthropic`, `openai_compat` (Ollama / vLLM / LM Studio …) and an offline deterministic **`mock`** provider that reproduces the entire pipeline with no API key
- **Explicit, honest pricing registry** (`pricing.json`) — $/1M input/output/cached tokens with `verified`, `source_url`, `fetched_at`, `source_note`; synthetic mock prices are flagged `synthetic: true, verified: false`; override with `--pricing`
- **Real graders** — `exact`, `contains`, `regex`, `json_schema`, `numeric_tolerance`, `code_syntax` (Python AST), `weighted_composite`
- **Statistics & Pareto** — pass rate, mean score, P50/P95 latency, TTFT, total/mean cost, `cost_per_pass`, per-task matrix, accuracy-vs-cost Pareto frontier
- **Reports** — terminal tables, JSON, CSV, Markdown and a **self-contained HTML report** (inline SVG Pareto scatter + task pass/fail matrix, zero external assets)
- **Trace replay & diff** — `arena diff run_a.json run_b.json` finds per-model / per-task regressions and improvements
- **Routing simulator** — `arena route-sim run.json`: pre-route by task reliability, cheap→premium cascade, **prompt-caching** cost model, and a cost-optimal recommendation
- **CI quality gates** — `--min-pass-rate`, `--max-cost`, `--max-mean-latency-ms` on `arena run` or `arena gate` (exit code `3` on failure)
- **Zero runtime dependencies** (stdlib only; `pytest` for tests)

```
              ┌──────────────┐   ChatRequest    ┌────────────────────────────────────┐
 suite.json ─▶│   Runner     │─────────────────▶│ grok │ openai │ anthropic │ compat │ mock │
 (tasks +     │ (threads,    │◀─────────────────│  SSE streaming + usage + TTFT      │
  graders +   │  retries,    │   ChatResult     └────────────────────────────────────┘
  mock tiers) │  backoff)    │
              └──────┬───────┘
                     ▼ grade(task.grader, text) + pricing estimate_cost(usage)
              ┌──────────────────────────────────────────────────────────────────┐
              │ run.json: attempts · summary · pareto · gate                     │
              └───┬──────────┬───────────┬───────────┬──────────────┬────────────┘
                  ▼          ▼           ▼           ▼              ▼
             table/md    HTML/SVG    CSV    diff / route-sim   CI gate (exit 3)
```

## Install

```bash
pip install -e .          # console script: arena
arena --version           # model-arena-cli 0.1.0
# or without installing: python -m model_arena_cli --help
```

Python ≥ 3.10. No runtime dependencies. Tests: `pip install -e ".[dev]"` (pytest).

## Quickstart (offline, no API key)

```bash
arena run --models mock:mock-frontier,mock:mock-strong,mock:mock-mid,mock:mock-fast,mock:mock-cheap \
          --repeats 3 --out run.json --report report.html
arena report run.json --format md
arena route-sim run.json --cache-hit-rate 0.5
arena gate run.json --min-pass-rate 0.8 --max-cost 0.03
arena init ./arena-workspace        # starter config, pricing override, custom suite
```

Real output from the bundled `examples/demo-run.json` (7 mock models × 15 tasks × 3 repeats):

```text
Arena results — run-20261225T143245-4b59a321 · suite default v1.0 (15 tasks) · 7 models · repeats 3

model                        pass%  score    P50ms    P95ms   TTFTms    cost/task      total$       $/pass  err  pricing
------------------------------------------------------------------------------------------------------------------------
mock:mock-frontier          100.0%  1.000    671.1   1578.2    380.8    $0.003542     $0.0531    $0.001181    0  synthetic
mock:mock-strong             86.7%  0.867    478.9   1047.1    280.8    $0.001541     $0.0231    $0.000593    0  synthetic
mock:mock-mid                73.3%  0.823    222.0    598.9    140.8    $0.000371     $0.0056    $0.000169    0  synthetic
mock:mock-mid-plus           73.3%  0.823    238.5    646.8    150.8    $0.000927     $0.0139    $0.000421    0  synthetic
mock:mock-fast               53.3%  0.623     87.7    143.9     55.8    $0.000069     $0.0010    $0.000043    0  synthetic
mock:mock-cheap              40.0%  0.600     71.0    116.1     45.8    $0.000013     $0.0002    $0.000011    0  synthetic
mock:mock-weak               20.0%  0.454     63.6     93.4     40.8    $0.000007     $0.0001    $0.000012    0  synthetic

Pareto frontier (accuracy ↑ · cost/task ↓): mock:mock-weak (20.0%, $0.000007) → mock:mock-cheap (40.0%, $0.000013)
  → mock:mock-fast (53.3%, $0.000069) → mock:mock-mid (73.3%, $0.000371) → mock:mock-strong (86.7%, $0.001541)
  → mock:mock-frontier (100.0%, $0.003542)
  dominated: mock:mock-mid-plus (73.3%, $0.000927) by mock:mock-mid

Task matrix (✓ all passed, ◐ partial, ✗ failed, ! error)
task                             mock-frontier    mock-strong       mock-mid  mock-mid-plus      mock-fast     mock-cheap      mock-weak
math_chain (math)                            ✓              ✓              ✓              ✓              ✓              ✓              ✓
...
code_syntax_class (code)                     ✓              ✗              ✗              ✗              ✗              ✗              ✗
```

> The mock provider is **synthetic**: its prices are flagged `synthetic: true, verified: false` and marked `synthetic` in every table, CSV and HTML report. It exists for offline tests and reproducible demos, not as market data.

## Providers

| `provider:model` prefix | Adapter | Default endpoint | Auth (env) | Notes |
| --- | --- | --- | --- | --- |
| `grok:grok-4.7` | OpenAI-compatible (xAI) | `https://api.x.ai/v1/chat/completions` | `XAI_API_KEY` (or `GROK_API_KEY`) | `XAI_BASE_URL` overrides the base |
| `openai:gpt-6.1-terra` | OpenAI-compatible | `https://api.openai.com/v1/chat/completions` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` overrides |
| `anthropic:claude-sonnet-5.6` | Anthropic Messages API | `https://api.anthropic.com/v1/messages` | `ANTHROPIC_API_KEY` | `anthropic-version: 2023-06-01`; system prompt hoisted; consecutive same-role turns merged; `cache_read_input_tokens` counted as cached |
| `openai_compat:llama3` | OpenAI-compatible | `--base-url` or `OPENAI_COMPAT_BASE_URL` | optional `OPENAI_COMPAT_API_KEY` | Ollama `http://localhost:11434/v1`, vLLM, LM Studio … |
| `mock:mock-strong` | Offline deterministic | — | — | No network, no sleep: latency is simulated from a per-model profile, tokens estimated, answers taken from the task's mock tiers |

```bash
export XAI_API_KEY=...   OPENAI_API_KEY=...   ANTHROPIC_API_KEY=...
arena run --models grok:grok-4.7,openai:gpt-6.1-terra,anthropic:claude-haiku-5.5 \
          --suite default --repeats 3 --out real-run.json --report report.html
arena run --models openai_compat:llama3.1:8b --base-url http://localhost:11434/v1 --out local.json
```

### Request / response handling

- **Streaming by default** (`--no-stream` to disable): OpenAI-compatible requests send `stream: true, stream_options: {include_usage: true}`; Anthropic sends `stream: true`. TTFT is measured at the first content delta; total latency at the last byte. Usage is taken from the final `usage` chunk (`prompt_tokens_details.cached_tokens` / `cache_read_input_tokens` included). If a server reports no usage, tokens are estimated (flagged `usage_estimated: true`).
- **Retries** (`--retries`, default 1): only retryable failures are retried — timeouts, connection errors, `408/409/425/429`, `5xx`, malformed JSON / SSE chunks, empty streams. `Retry-After` is honoured; otherwise exponential backoff `--retry-backoff × 2^(attempt-1)`. `401/403/400/404` and in-stream API errors are **not** retried.
- **Never crashes**: unexpected provider exceptions are recorded on the attempt (`error.kind = "exception"`); concurrency workers are isolated; every failed attempt is still a row in the trace.

## Pricing registry

`model_arena_cli/data/pricing.json` (USD per 1M tokens, standard sync list prices):

```jsonc
{ "provider": "openai", "model": "gpt-6.1-terra",
  "input_per_mtok": 1.0, "output_per_mtok": 5.0, "cached_input_per_mtok": 0.05,
  "verified": true, "source_url": "https://platform.openai.com/docs/pricing",
  "fetched_at": "2026-12-25",
  "source_note": "OpenAI API pricing (Standard, Short context <= 272k input tokens). Long context rates differ." }
```

Prices included in the registry were read from the vendors' pricing pages on **2026-12-25** and each entry records the exact source URL and the caveat of that page:

| Provider | Models (standard rate) | Source |
| --- | --- | --- |
| grok (xAI) | `grok-4.7` $2 / $6 (cached n/a on that page) | docs.x.ai/docs/models (page last updated 2026-12-07) |
| openai | `gpt-6.3-astra` $8/$40, `gpt-6.2-sol` $2/$10, `gpt-6.1-terra` $1/$5, `gpt-6-luna` $0.10/$0.50 (+ cached rates) | platform.openai.com/docs/pricing (Standard, short context; Long / Fast / Batch / regional uplifts not modelled) |
| anthropic | `claude-fable-5.2` $8/$40, `claude-opus-5.6` $4/$20, `claude-sonnet-5.6` $2/$10, `claude-haiku-5.5` $0.10/$0.50 (prompts ≤ 100k; tiered rate above not modelled) (+ cache-hit rates) | docs.anthropic.com/en/docs/about-claude/pricing |
| mock | 7 synthetic models $0.03–$8 input | `synthetic: true, verified: false`, `"SYNTHETIC price"` note |

Rules the code enforces:

- a model without a registry entry has **cost `None`** — never a guessed number — is shown as `NO PRICE`, excluded from the Pareto frontier (listed under `unpriced`) and cannot be routed or pass a `--max-cost` gate ("cost unknown");
- `arena models --verified-only` lists only vendor-verified entries; `arena models` prints `verified=NO` for synthetic / unverified ones and the source URLs;
- `--pricing pricing.local.json` (repeatable; or `ARENA_PRICING` env, `os.pathsep`-separated) replaces entries by `provider+model` and can add new ones (e.g. a local $0 model or a negotiated rate). Same schema as built-in; invalid files fail with a clear error.
- **Cost formula**: `(uncached_prompt × input + cached_prompt × cached_input + completion × output) / 1,000,000`. If `cached_input_per_mtok` is null the input rate applies to cached tokens. Cache-write prices are not modelled.

## Task suites & graders

A suite is a JSON file (`--suite default` or a path):

```jsonc
{ "name": "custom", "version": "1", "defaults": {"temperature": 0, "max_tokens": 300},
  "tasks": [
    { "id": "capital_exact", "category": "knowledge",
      "prompt": "What is the capital of France? Reply with the city name only.",
      "system": "optional system prompt",
      "grader": {"type": "exact", "expected": "Paris"},
      "mock": {"answers": {"correct": "Paris", "wrong": "Lyon"},
               "tiers": {"perfect": "correct", "accurate": "correct", "good": "correct",
                         "partial": "correct", "basic": "wrong", "weak": "wrong"}} } ] }
```

- Validation at load: non-empty tasks, unique ids, prompt required, grader validated recursively, mock tiers limited to `perfect/accurate/good/partial/basic/weak`, malformed JSON / missing file → `SuiteError` (exit 2). Suite SHA-256 is recorded in the run so `arena diff` can warn when the suite changed.
- Prompt variables precedence: `task.temperature` → run `--temperature` → suite `defaults.temperature`; `max_tokens`: `task.max_tokens` → suite `defaults.max_tokens` → `--max-tokens`.
- Built-in `default` suite: **15 tasks** — math (`math_chain`, `math_discount`, `numeric_percent`, `numeric_explain`), extraction (`regex_order_id`, `json_extract`, `json_classify`), code (`code_syntax_dedupe`, `code_syntax_duration`, `code_syntax_class`), SQL (`weighted_sql`), instruction (`exact_flag`, `regex_bullets`, `json_schema_array`), knowledge (`contains_limits`). Every task has mock answers for all six tiers: `perfect` passes 15/15, `accurate` 13, `good` 11, `partial` 8, `basic` 6, `weak` 3.

| Grader | Config keys | Score |
| --- | --- | --- |
| `exact` | `expected`, `case_sensitive?` (false), `strip_quotes?` (true), `strip_punctuation?` (false) | 1 / 0 |
| `contains` | `all[]`, `any[]`, `none[]`, `case_sensitive?` (false) | passed = all ∧ any ∧ ¬none; score = matched `all` fraction, ×0.5 if `any` misses, 0 if a `none` term appears |
| `regex` | `pattern`, `flags` ∈ {i,m,s,x}, `min_matches?` (1), `full_match?` (false) | 1 / 0 |
| `json_schema` | `schema` (or inline keywords) — `type` (incl. unions), `enum`, `equals`/`const`, `minimum`/`maximum`/`exclusive*`, `minLength`/`maxLength`, `pattern`, `minItems`/`maxItems`, `items`, `properties`, `required`, `additionalProperties`; tolerates ```json fences and surrounding prose | 1 if valid, else `1 − errors/checks` |
| `numeric_tolerance` | `expected`, `tolerance`, `relative?` (false), `percent?` (false), `extract?` `"last"`/`"first"`; handles commas, negatives, scientific notation, `12.5%` / `0.125` | partial by distance |
| `code_syntax` | `language: "python"`, `must_contain_symbols[]` (methods count); prefers ```python fences, tolerates leading prose | syntax OK = pass; missing symbols → `0.5 × present/total` |
| `weighted_composite` | `components[{weight, grader}]`, `pass_threshold?` (0.75) | weighted mean score; passed if ≥ threshold |

## CLI reference

| Command | Purpose |
| --- | --- |
| `arena run [--suite default\|FILE] [--models provider:model,…] [--provider P] [--repeats N] [--temperature T] [--max-tokens N] [--timeout S] [--retries N] [--retry-backoff S] [--concurrency N] [--no-stream] [--base-url URL] [--pricing FILE]… [--out run.json] [--report report.html] [--format table\|json\|csv\|md\|html] [--min-pass-rate F] [--max-cost USD] [--max-mean-latency-ms MS] [--gate-models …] [--quiet]` | Run the benchmark, save the run, optionally write a report and evaluate CI gates |
| `arena report RUN [--format table\|md\|csv\|html\|json] [--csv-rows matrix\|summary] [--out FILE]` | Render a saved run; `--out` infers format from extension (`.html/.md/.csv/.json/.txt`) |
| `arena diff RUN_A RUN_B [--format text\|md\|json] [--threshold F] [--out FILE] [--fail-on-regression]` | Regression / improvement diff (exit 3 with `--fail-on-regression`) |
| `arena models [--provider P] [--verified-only] [--pricing FILE] [--json]` | Pricing registry with provenance |
| `arena gate RUN [--min-pass-rate F] [--max-cost USD] [--max-mean-latency-ms MS] [--models a,b] [--json]` | Evaluate CI gates on a saved run (exit 3 on failure); reuses thresholds recorded in the run when no flag is given |
| `arena route-sim RUN [--thresholds 0.5,0.75,0.9,1.0] [--cache-hit-rate 0.5] [--max-accuracy-drop 0.02] [--top 10] [--format table\|md\|json] [--out FILE]` | Routing + prompt-caching simulator |
| `arena init [DIR] [--force]` | Starter workspace: `arena.config.json`, `pricing.local.json`, `suites/custom.suite.json`, `README.md` |

Exit codes: `0` success, `1` not used, `2` config/provider/gate-definition error, `3` quality gate or regression failed.

### Run file

`run.json` (schema `1.0`) contains `run_id`, `created_at`, `suite` (name/version/sha256/task order/categories), `config`, `models` (id, provider, model, `pricing` snapshot, `priced`), `attempts` (one per call: `model_id`, `task_id`, `repeat`, `attempt`, `passed`, `score`, `detail`, `text` (first 4000 chars), `prompt_tokens`, `completion_tokens`, `cached_tokens`, `usage_estimated`, `cost_usd`, `latency_ms`, `ttft_ms`, `finish_reason`, `request_id`, `error{message,kind,status_code,retryable}`, `timestamp`), `summary`, `pareto`, `gate`. Reports, diff, route-sim and gate **recompute** summary/pareto from `attempts`, so edited or older run files cannot show stale numbers.

## Reports

- `table` (default): model table, Pareto frontier + dominated/unpriced notes, per-task matrix (`✓`, `✗`, `◐ 50%`, `!N` errors).
- `md`: summary table, frontier table, task matrix — for PR comments / READMEs.
- `csv`: model×task rows (`--csv-rows summary` gives one row per model with `on_pareto_frontier`).
- `html`: single self-contained file (no network): gradient header with suite chips, KPI cards, inline **SVG Pareto scatter** (log cost axis, Pareto staircase, hover tooltips, legend), frontier cards, model summary table with pricing provenance notes, colour-coded **task pass matrix**, optional CI gate section, embedded run JSON. All dynamic text is HTML-escaped and `</` in embedded JSON is escaped.

Pareto frontier: point A dominates B when `A.accuracy ≥ B.accuracy ∧ A.cost ≤ B.cost` with at least one strict (exact ties broken by id); accuracy = `pass_rate`, cost = `cost_per_task_usd` (`total_cost / n_tasks`, all repeats included). `cost_per_pass_usd = total_cost / passed_attempts`.

## Regression diff — `arena diff`

```text
$ arena diff examples/demo-run.json examples/candidate-run.json
arena diff: run-20261225T143245-4b59a321 → run-20261225T143245-a81ae55b
  NOTE: suite changed between runs (task set or prompts differ) — task deltas may not be comparable
  regressions: 2 · improvements: 1 · unchanged cells: 102

Model deltas
  model                        status               pass%   Δscore   Δcost/task    Δp95 ms     Δerr
  mock:mock-frontier           unchanged      100.0→100.0  +0.0000    +0.000000       +0.0   +0.000
  mock:mock-strong             unchanged        86.7→86.7  +0.0000    +0.000000       +0.0   +0.000
  mock:mock-mid                regressed        73.3→66.7  -0.0666    -0.000054     -128.7   +0.000
  mock:mock-mid-plus           regressed        73.3→66.7  -0.0666    -0.000136     -139.4   +0.000
  mock:mock-fast               improved         53.3→60.0  +0.0667    +0.000001       +0.0   +0.000
  ...

Regressions (2)
  - [mock:mock-mid] code_syntax_duration (code): pass 100% → 0% (-100.00 pts)
  - [mock:mock-mid-plus] code_syntax_duration (code): pass 100% → 0% (-100.00 pts)

Improvements (1)
  - [mock:mock-fast] regex_bullets (instruction): pass 0% → 100% (+100.00 pts)
```

(The example compares the default suite with `examples/candidate.suite.json`, a variant in which `code_syntax_duration`'s mock "good" answer is wrong and `regex_bullets`'s "partial" answer is right — hence the suite-changed warning.)

Diff compares **pass rate per model×task** (threshold `--threshold`, default 0), flags models as `regressed` on a pass-rate drop, a task-level regression or an error-rate jump > 5 points, reports added/removed models and tasks, and flags a changed suite hash. `--fail-on-regression` exits `3` — useful in CI.

## Routing & prompt-caching simulator — `arena route-sim`

Given a finished run, simulates sending each task to one model and compares policies (costs are **per single call for each task**, repeats averaged):

- **single baselines** — all tasks to one model; the **accuracy anchor** is the most accurate model (cheapest among ties);
- **pre-route** — for every ordered pair (cheap, premium) and threshold `t`: use the cheap model when its measured per-task pass rate ≥ `t`, else the premium model;
- **cascade** — call the cheap model first and escalate to the premium model on failure: expected pass `p_c + (1−p_c)·p_p`, expected cost `c_c + (1−p_c)·c_p` (assumes an independent retry and perfect failure detection such as a grader/verifier);
- **prompt caching** — every cost is also recomputed assuming `--cache-hit-rate` of prompt tokens is billed at the cached-input rate (`cached_input_per_mtok`, else input rate). Recorded token counts per task are used, so caching savings only appear when the pricing entry has a cached rate;
- **recommendation** — cheapest policy whose accuracy is within `--max-accuracy-drop` (default 2 points) of the anchor, with a per-task routing table for the chosen policy.

```text
$ arena route-sim examples/demo-run.json --cache-hit-rate 0.5
route-sim  run run-20261225T143245-4b59a321  (15 tasks · 1 call/task · cache hit rate 50%)
accuracy anchor: mock:mock-frontier  accuracy 100.0%  cost/task $0.001181  total $0.0177 (cached $0.0158)

Cascade (cheap first → escalate to premium on failure) — highest accuracy first
  policy                                            acc    Δacc  cost/task      total  saving     cached saving*
  cascade:mock:mock-mid→mock:mock-frontier       100.0%   +0.0%  $0.000562  $0.008430  52.41%  $0.007670  51.48%
  cascade:mock:mock-strong→mock:mock-frontier    100.0%   +0.0%  $0.000787    $0.0118  33.33%    $0.0106  32.94%
  ...

Pre-route (cheap when per-task pass rate ≥ threshold, else premium) — highest accuracy first
  policy                                         cheap%    acc    Δacc      total  saving     cached saving*
  pre-route[0.5]:mock:mock-mid→mock:mock-frontier    73% 100.0%   +0.0%  $0.007968  55.01%  $0.007273  53.99%
  ...

Recommended: pre-route[0.5]:mock:mock-mid→mock:mock-frontier  accuracy 100.0% (+0.0 pts)  total $0.007968  cached total $0.007273
  reason: lowest total cost ($0.0072735 with caching) among 31 policies within 2 pts of the best accuracy (100.0%)
```

Models without a pricing entry or with missing tasks are listed under `skipped_models` with the reason; a run with no routable model exits `2` with a clear error. `--format md` / `--format json` available; JSON includes the `recommended.per_task` breakdown.

## CI quality gates

```bash
# inline on a run: saves the run JSON (with "gate") and the HTML report even when the gate fails
arena run --models mock:mock-strong,mock:mock-fast --repeats 3 --out run.json --report report.html \
          --min-pass-rate 0.8 --max-cost 0.03
# or against a saved run (reuses the thresholds recorded in the run when no flag is given)
arena gate run.json --min-pass-rate 0.8 --max-cost 0.03 --max-mean-latency-ms 1200 --models mock-strong
```

```text
Quality gate: FAIL ✗
  [PASS] mock:mock-frontier: pass rate 100.0% ≥ required 80.0%
  [FAIL] mock:mock-frontier: total cost $0.053136 > budget $0.03
  [PASS] mock:mock-strong: pass rate 86.7% ≥ required 80.0%
  [PASS] mock:mock-strong: total cost $0.023112 ≤ budget $0.03
exit=3
```

Checks: `pass_rate ≥ --min-pass-rate`, `total_cost_usd ≤ --max-cost` (per gated model, all repeats; unknown cost = fail), `mean_latency_ms ≤ --max-mean-latency-ms`. `--models`/`--gate-models` selects the gated models (id or short model name); unknown names fail with the available list. Exit `3` on failure, `0` on pass; `--json` prints the structured gate.

## Tests

```bash
pytest -q
# 98 passed
```

Coverage: every grader (including validation errors), provider request/response parsing with a scripted transport (non-stream, SSE streams, TTFT ordering, missing usage → estimated, malformed chunks, in-stream errors, content parts, Anthropic event sequence and role merging), **real socket HTTP tests** (streaming, non-stream, 429 + Retry-After, 500, 401, timeout, broken JSON, connection refused), HTTP error classification, mock determinism and error plans, pricing loads/overrides/validation/cost formula, suite validation and mock tier patterns, stats percentiles/costs/error runs, Pareto dominance & ties, diff (regressions, improvements, thresholds, error spikes, suite change, added/removed models/tasks), routing math (cascade, pre-route thresholds, caching, recommendation tolerance, skipped models), gates (pass/fail each metric, unknown cost, model filter), reports (table/md/csv/html escaping, self-contained HTML, unpriced & empty runs, stale summaries), CLI subprocess tests (all commands, exit codes 0/2/3, pricing override, init workspace, gate reuse) and robustness (429/timeout/broken JSON/broken SSE retries with backoff and `Retry-After`, 401 no-retry, concurrency isolation, 4000-char truncation, unicode, hostile configs).

## Known limitations

- Pricing models standard synchronous list prices only: long-context tiers, batch/fast/priority modes, regional uplifts, cache-write prices and tiered prompt pricing (e.g. Haiku > 100k) are not represented. Update `pricing.local.json` if your rates differ and note it.
- The mock provider is synthetic and deterministic: repeats produce identical outcomes (no sampling variance); per-task pass rates are 0 or 1.
- TTFT/latency are client-side wall-clock measurements (streaming); without `--stream` TTFT equals total latency. Simulated mock latency is not real timing.
- Token estimates (when a server omits usage) use ~4 chars/token and are flagged `usage_estimated`.
- `code_syntax` supports Python only.
- `route-sim` cascade assumes independence between the cheap and premium attempts and perfect failure detection; pre-route thresholds use measured per-task pass rates from the run (task-level leakage: a tiny suite gives coarse estimates).
- Cost gates bound the total cost per model across all repeats in the run, not per-request cost.

## License

MIT © Seokjong Yoon
