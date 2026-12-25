"""Benchmark runner: executes suite x models x repeats, grades, prices, retries."""

from __future__ import annotations

import hashlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import SCHEMA_VERSION, __version__
from .errors import ConfigError, ProviderError
from .graders import grade
from .pareto import pareto_from_summary
from .pricing import PricingRegistry, Usage, estimate_cost
from .providers import (ChatRequest, MockProvider, mock_tier, make_provider, parse_model_spec)
from .stats import summarize_run
from .suite import Suite, load_suite


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@dataclass
class RunConfig:
    repeats: int = 1
    temperature: Optional[float] = None  # None -> suite default (or 0.0)
    max_tokens: int = 512  # task > suite defaults > this
    timeout_s: float = 60.0
    retries: int = 1
    retry_backoff_s: float = 0.5
    stream: bool = True
    concurrency: int = 4

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_model_specs(specs: List[str], default_provider: Optional[str] = None) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    seen = set()
    for s in specs:
        provider, model = parse_model_spec(s, default_provider)
        key = f"{provider}:{model}"
        if key not in seen:
            seen.add(key)
            out.append((provider, model))
    if not out:
        raise ConfigError("No models specified")
    return out


def build_model_entries(specs: List[Tuple[str, str]], pricing: PricingRegistry) -> List[Dict[str, Any]]:
    entries = []
    for provider, model in specs:
        entry = pricing.get(provider, model)
        entries.append({
            "id": f"{provider}:{model}", "provider": provider, "model": model,
            "priced": entry is not None,
            "pricing": entry.as_dict() if entry else None,
        })
    return entries


class Runner:
    def __init__(self, suite: Suite, model_specs: List[Tuple[str, str]], pricing: PricingRegistry,
                 config: RunConfig, *, provider_factory: Callable[..., Any] = make_provider,
                 base_url: Optional[str] = None, api_key: Optional[str] = None, transport: Optional[Any] = None,
                 sleep_fn: Callable[[float], None] = time.sleep,
                 progress: Optional[Callable[[int, int, Dict[str, Any]], None]] = None):
        if not suite.tasks:
            raise ConfigError("Suite has no tasks")
        if config.repeats < 1:
            raise ConfigError("repeats must be >= 1")
        if config.retries < 0:
            raise ConfigError("retries must be >= 0")
        if config.concurrency < 1:
            raise ConfigError("concurrency must be >= 1")
        self.suite = suite
        self.config = config
        self.pricing = pricing
        self.models = build_model_entries(model_specs, pricing)
        self.sleep_fn = sleep_fn
        self.progress = progress
        # validate provider config up front (missing API keys / base URL fail before any call)
        self.providers: Dict[str, Any] = {}
        for m in self.models:
            prov = m["provider"]
            if prov in self.providers:
                continue
            kwargs: Dict[str, Any] = {}
            if provider_factory is make_provider:
                kwargs = {"base_url": base_url, "api_key": api_key, "transport": transport}
            else:
                if base_url is not None:
                    kwargs["base_url"] = base_url
                if api_key is not None:
                    kwargs["api_key"] = api_key
                if transport is not None:
                    kwargs["transport"] = transport
            self.providers[prov] = provider_factory(prov, **kwargs)

    # ------------------------------------------------------------------
    def _make_request(self, model_entry: Dict[str, Any], task) -> ChatRequest:
        max_tokens = task.max_tokens or self.suite.defaults.get("max_tokens") or self.config.max_tokens
        if task.temperature is not None:
            temperature = task.temperature
        elif self.config.temperature is not None:
            temperature = self.config.temperature
        else:
            temperature = float(self.suite.defaults.get("temperature", 0.0))
        meta: Dict[str, Any] = {"task_id": task.id, "category": task.category}
        if model_entry["provider"] == "mock":
            meta["mock_answer"] = task.mock_answer(mock_tier(model_entry["model"]))
        return ChatRequest(model=model_entry["model"], messages=task.messages(), max_tokens=int(max_tokens),
                           temperature=float(temperature), stream=self.config.stream,
                           timeout_s=float(self.config.timeout_s), meta=meta)

    def _run_item(self, mi: int, ti: int, repeat: int) -> List[Dict[str, Any]]:
        model_entry = self.models[mi]
        task = self.suite.tasks[ti]
        provider = self.providers[model_entry["provider"]]
        req = self._make_request(model_entry, task)
        pricing_entry = self.pricing.get(model_entry["provider"], model_entry["model"])
        is_mock = model_entry["provider"] == "mock"
        attempts: List[Dict[str, Any]] = []
        for k in range(1, self.config.retries + 2):
            t0 = time.perf_counter()
            try:
                res = provider.complete(req)
                cost = estimate_cost(Usage(res.prompt_tokens, res.completion_tokens, res.cached_tokens,
                                           res.usage_estimated), pricing_entry)
                g = grade(task.grader, res.text)
                attempts.append({
                    "model_id": model_entry["id"], "provider": model_entry["provider"], "model": model_entry["model"],
                    "task_id": task.id, "category": task.category, "repeat": repeat, "attempt": k,
                    "passed": bool(g.passed), "score": round(float(g.score), 4), "detail": g.detail,
                    "text": res.text[:4000], "prompt_tokens": int(res.prompt_tokens),
                    "completion_tokens": int(res.completion_tokens), "cached_tokens": int(res.cached_tokens),
                    "usage_estimated": bool(res.usage_estimated),
                    "cost_usd": cost,
                    "latency_ms": round(float(res.latency_ms), 3), "ttft_ms": round(float(res.ttft_ms), 3),
                    "finish_reason": res.finish_reason, "request_id": res.request_id,
                    "error": None, "timestamp": utc_now_iso(),
                })
                break
            except ProviderError as exc:
                elapsed_ms = 0.0 if is_mock else round((time.perf_counter() - t0) * 1000.0, 3)
                attempts.append({
                    "model_id": model_entry["id"], "provider": model_entry["provider"], "model": model_entry["model"],
                    "task_id": task.id, "category": task.category, "repeat": repeat, "attempt": k,
                    "passed": False, "score": 0.0, "detail": f"{exc.kind}: {exc}", "text": "",
                    "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "usage_estimated": False,
                    "cost_usd": None, "latency_ms": elapsed_ms, "ttft_ms": elapsed_ms, "finish_reason": None,
                    "request_id": None,
                    "error": {"message": str(exc), "kind": exc.kind, "status_code": exc.status_code,
                              "retryable": exc.retryable},
                    "timestamp": utc_now_iso(),
                })
                if exc.retryable and k <= self.config.retries:
                    retry_after = getattr(exc, "retry_after", None)
                    delay = retry_after if retry_after is not None else self.config.retry_backoff_s * (2 ** (k - 1))
                    delay = max(0.0, min(float(delay), 60.0))
                    if delay > 0:
                        self.sleep_fn(delay)
                    continue
                break
            except Exception as exc:  # never let one bad call kill the whole run
                attempts.append({
                    "model_id": model_entry["id"], "provider": model_entry["provider"], "model": model_entry["model"],
                    "task_id": task.id, "category": task.category, "repeat": repeat, "attempt": k,
                    "passed": False, "score": 0.0, "detail": f"exception: {type(exc).__name__}: {exc}", "text": "",
                    "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "usage_estimated": False,
                    "cost_usd": None, "latency_ms": 0.0, "ttft_ms": 0.0, "finish_reason": None, "request_id": None,
                    "error": {"message": f"{type(exc).__name__}: {exc}", "kind": "exception", "status_code": None,
                              "retryable": False},
                    "timestamp": utc_now_iso(),
                })
                break
        return attempts

    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        started = time.perf_counter()
        created_at = utc_now_iso()
        items = [(mi, ti, rep) for mi in range(len(self.models)) for ti in range(len(self.suite.tasks))
                 for rep in range(1, self.config.repeats + 1)]
        total = len(items)
        results: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
        completed = 0
        if self.config.concurrency <= 1 or total <= 1:
            for mi, ti, rep in items:
                results[(mi, ti, rep)] = self._run_item(mi, ti, rep)
                completed += 1
                if self.progress:
                    self.progress(completed, total, results[(mi, ti, rep)][-1])
        else:
            with ThreadPoolExecutor(max_workers=min(self.config.concurrency, total)) as pool:
                futs = {pool.submit(self._run_item, mi, ti, rep): (mi, ti, rep) for mi, ti, rep in items}
                done = 0
                for fut in as_completed(futs):
                    key = futs[fut]
                    results[key] = fut.result()
                    done += 1
                    if self.progress:
                        self.progress(done, total, results[key][-1])
        attempts: List[Dict[str, Any]] = []
        for key in items:
            attempts.extend(results[key])
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        suffix = hashlib.sha1(f"{created_at}{uuid.uuid4()}".encode()).hexdigest()[:8]
        run: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": f"run-{created_at.replace(':', '').replace('-', '')[:15]}-{suffix}",
            "created_at": created_at,
            "elapsed_ms": elapsed_ms,
            "tool": {"name": "model-arena-cli", "version": __version__},
            "suite": {
                **self.suite.to_meta(),
                "task_order": [t.id for t in self.suite.tasks],
                "task_categories": {t.id: t.category for t in self.suite.tasks},
            },
            "config": self.config.as_dict(),
            "models": self.models,
            "attempts": attempts,
        }
        run["summary"] = summarize_run(run)
        run["pareto"] = pareto_from_summary(run["summary"])
        run["gate"] = None
        return run


def run_arena(suite_spec: str = "default", models: Optional[List[str]] = None,
              config: Optional[RunConfig] = None, pricing_paths: Optional[List[str]] = None,
              default_provider: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None,
              transport: Optional[Any] = None, sleep_fn: Callable[[float], None] = time.sleep,
              progress: Optional[Callable[[int, int, Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    suite = load_suite(suite_spec)
    if not models:
        models = ["mock:mock-strong", "mock:mock-mid", "mock:mock-fast", "mock:mock-cheap"]
    specs = resolve_model_specs(models, default_provider)
    pricing = PricingRegistry.load(pricing_paths)
    runner = Runner(suite, specs, pricing, config or RunConfig(), base_url=base_url, api_key=api_key,
                    transport=transport, sleep_fn=sleep_fn, progress=progress)
    return runner.run()
