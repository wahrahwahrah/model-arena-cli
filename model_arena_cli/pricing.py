"""Explicit pricing registry ($ per 1M tokens) with provenance and overrides.

Every entry carries ``verified`` plus ``source_url`` / ``fetched_at`` /
``source_note`` so a number is never presented as a confirmed price when it is
synthetic (mock provider) or merely indicative. Override prices with
``--pricing pricing.local.json`` (same schema; entries replace by
``provider`` + ``model``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .errors import ConfigError

DATA_DIR = Path(__file__).resolve().parent / "data"
BUILTIN_PRICING = DATA_DIR / "pricing.json"

REQUIRED_FIELDS = ("provider", "model", "input_per_mtok", "output_per_mtok", "verified")


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    estimated: bool = False


@dataclass
class PricingEntry:
    provider: str
    model: str
    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: Optional[float] = None
    verified: bool = False
    synthetic: bool = False
    source_url: Optional[str] = None
    source_note: str = ""
    fetched_at: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider, "model": self.model,
            "input_per_mtok": self.input_per_mtok, "output_per_mtok": self.output_per_mtok,
            "cached_input_per_mtok": self.cached_input_per_mtok, "verified": self.verified,
            "synthetic": self.synthetic, "source_url": self.source_url,
            "source_note": self.source_note, "fetched_at": self.fetched_at,
        }

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model}"


def _parse_entry(d: Dict[str, Any], where: str) -> PricingEntry:
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: pricing entry must be an object")
    for f in REQUIRED_FIELDS:
        if f not in d:
            raise ConfigError(f"{where}: pricing entry missing required field {f!r}")
    try:
        inp = float(d["input_per_mtok"])
        out = float(d["output_per_mtok"])
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: input_per_mtok/output_per_mtok must be numbers")
    cached = d.get("cached_input_per_mtok")
    if cached is not None:
        try:
            cached = float(cached)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}: cached_input_per_mtok must be a number or null")
    if inp < 0 or out < 0 or (cached is not None and cached < 0):
        raise ConfigError(f"{where}: prices must be >= 0")
    return PricingEntry(
        provider=str(d["provider"]), model=str(d["model"]), input_per_mtok=inp, output_per_mtok=out,
        cached_input_per_mtok=cached, verified=bool(d["verified"]), synthetic=bool(d.get("synthetic", False)),
        source_url=d.get("source_url"), source_note=str(d.get("source_note", "")),
        fetched_at=d.get("fetched_at"), raw=dict(d),
    )


def _read_pricing_file(path: Path, label: str) -> List[PricingEntry]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Cannot read pricing file {path}: {exc}")
    except ValueError as exc:
        raise ConfigError(f"Invalid JSON in pricing file {path}: {exc}")
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ConfigError(f"{label}: expected an object with an 'entries' array")
    return [_parse_entry(e, f"{label}[{i}]") for i, e in enumerate(data["entries"])]


class PricingRegistry:
    def __init__(self, entries: Iterable[PricingEntry] = (), updated_at: str = "", notes: str = ""):
        self.updated_at = updated_at
        self.notes = notes
        self._entries: Dict[str, PricingEntry] = {}
        for e in entries:
            self._entries[e.key.lower()] = e

    @classmethod
    def load(cls, extra_paths: Optional[Iterable[str | Path]] = None) -> "PricingRegistry":
        builtin = _read_pricing_file(BUILTIN_PRICING, "pricing.json")
        meta = json.loads(BUILTIN_PRICING.read_text(encoding="utf-8"))
        reg = cls(builtin, updated_at=meta.get("updated_at", ""), notes=meta.get("notes", ""))
        for p in extra_paths or []:
            if not p:
                continue
            path = Path(p)
            if not path.exists():
                raise ConfigError(f"Pricing override file not found: {path}")
            for e in _read_pricing_file(path, str(path)):
                reg._entries[e.key.lower()] = e
        return reg

    def get(self, provider: str, model: str) -> Optional[PricingEntry]:
        return self._entries.get(f"{provider}:{model}".lower())

    def add(self, entry: PricingEntry) -> None:
        self._entries[entry.key.lower()] = entry

    def entries(self) -> List[PricingEntry]:
        return sorted(self._entries.values(), key=lambda e: (e.provider, e.model))

    def list(self, provider: Optional[str] = None, verified_only: bool = False) -> List[PricingEntry]:
        out = self.entries()
        if provider:
            out = [e for e in out if e.provider.lower() == provider.lower()]
        if verified_only:
            out = [e for e in out if e.verified]
        return out

    def providers(self) -> List[str]:
        return sorted({e.provider for e in self._entries.values()})


def estimate_cost(usage: Usage, entry: Optional[PricingEntry]) -> Optional[float]:
    """Cost in USD. Returns None when the model has no pricing entry.

    Cached prompt tokens (if reported) are billed at the cached-input rate when
    known, otherwise at the normal input rate. All rates are $/1M tokens.
    """
    if entry is None:
        return None
    prompt = max(0, int(usage.prompt_tokens))
    completion = max(0, int(usage.completion_tokens))
    cached = max(0, min(int(usage.cached_tokens), prompt))
    uncached = prompt - cached
    cached_rate = entry.cached_input_per_mtok if entry.cached_input_per_mtok is not None else entry.input_per_mtok
    cost = (uncached * entry.input_per_mtok + cached * cached_rate + completion * entry.output_per_mtok) / 1_000_000.0
    return round(cost, 10)
