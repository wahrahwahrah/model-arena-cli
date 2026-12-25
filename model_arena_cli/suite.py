"""Suite loading, validation and deterministic mock answers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .errors import GraderError, SuiteError
from .graders import validate_grader

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_SUITE = DATA_DIR / "default.suite.json"

# Quality tiers used by the offline mock provider, best -> weakest.
MOCK_TIERS = ("perfect", "accurate", "good", "partial", "basic", "weak")


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    grader: Dict[str, Any]
    mock: Dict[str, Any] = field(default_factory=dict)
    system: Optional[str] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.append({"role": "user", "content": self.prompt})
        return msgs

    def mock_answer(self, tier: str) -> str:
        mock = self.mock or {}
        tiers = mock.get("tiers") or {}
        answers = mock.get("answers") or {}
        if tier not in MOCK_TIERS:
            tier = "weak"
        start = MOCK_TIERS.index(tier)
        for t in MOCK_TIERS[start:]:
            if t in tiers:
                val = tiers[t]
                return str(answers.get(val, val))
        return str(answers.get("wrong", "MOCK_ANSWER"))


@dataclass
class Suite:
    name: str
    version: str
    description: str
    tasks: List[Task]
    defaults: Dict[str, Any]
    sha256: str
    source: str

    def task(self, task_id: str) -> Optional[Task]:
        for t in self.tasks:
            if t.id == task_id:
                return t
        return None

    def categories(self) -> List[str]:
        return sorted({t.category for t in self.tasks})

    def to_meta(self) -> Dict[str, Any]:
        return {"name": self.name, "version": self.version, "sha256": self.sha256,
                "tasks": len(self.tasks), "source": self.source}


def _resolve_suite_path(spec: str) -> Path:
    p = Path(spec)
    if p.exists():
        return p
    if spec in ("default", "default.suite.json", "default.suite"):
        return DEFAULT_SUITE
    cand = DATA_DIR / f"{spec}.suite.json"
    if cand.exists():
        return cand
    raise SuiteError(f"Suite not found: {spec!r} (pass a path to a suite JSON file, or 'default')")


def load_suite(spec: str = "default") -> Suite:
    path = _resolve_suite_path(spec)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteError(f"Cannot read suite {path}: {exc}")
    try:
        data = json.loads(raw_text)
    except ValueError as exc:
        raise SuiteError(f"Invalid JSON in suite {path}: {exc}")
    if not isinstance(data, dict):
        raise SuiteError(f"Suite {path} must be a JSON object")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise SuiteError(f"Suite {path} has no tasks")
    tasks: List[Task] = []
    seen = set()
    for i, t in enumerate(raw_tasks):
        if not isinstance(t, dict):
            raise SuiteError(f"task[{i}] must be an object")
        tid = t.get("id")
        if not isinstance(tid, str) or not tid.strip():
            raise SuiteError(f"task[{i}] is missing a string 'id'")
        if tid in seen:
            raise SuiteError(f"duplicate task id {tid!r}")
        seen.add(tid)
        prompt = t.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise SuiteError(f"task {tid!r} is missing 'prompt'")
        grader = t.get("grader")
        try:
            validate_grader(grader, f"task {tid!r} grader")
        except GraderError as exc:
            raise SuiteError(str(exc))
        mock = t.get("mock") or {}
        if not isinstance(mock, dict):
            raise SuiteError(f"task {tid!r}: 'mock' must be an object")
        for k in (mock.get("tiers") or {}).keys():
            if k not in MOCK_TIERS:
                raise SuiteError(f"task {tid!r}: unknown mock tier {k!r} (use {', '.join(MOCK_TIERS)})")
        tasks.append(Task(
            id=tid.strip(), category=str(t.get("category", "general")), prompt=prompt, grader=grader, mock=mock,
            system=t.get("system"), max_tokens=t.get("max_tokens"), temperature=t.get("temperature"),
            tags=list(t.get("tags", []) or []), raw=t,
        ))
    canon = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(canon).hexdigest()
    return Suite(
        name=str(data.get("name", path.stem)), version=str(data.get("version", "0")),
        description=str(data.get("description", "")), tasks=tasks,
        defaults=dict(data.get("defaults") or {}), sha256=sha, source=str(path),
    )
