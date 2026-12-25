"""Grader framework: turn model output into {passed, score, detail}.

Built-in graders:
    exact, contains, regex, json_schema, numeric_tolerance, code_syntax,
    weighted_composite
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .errors import GraderError


@dataclass
class GradeResult:
    passed: bool
    score: float
    detail: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"passed": self.passed, "score": round(self.score, 4), "detail": self.detail}


def _ws(text: str) -> str:
    return " ".join(str(text).split())


# ---------------------------------------------------------------------------
# exact / contains / regex
# ---------------------------------------------------------------------------
def grade_exact(cfg: Dict[str, Any], output: str) -> GradeResult:
    if "expected" not in cfg:
        raise GraderError("exact grader requires 'expected'")
    expected = str(cfg["expected"])
    got = output.strip()
    if cfg.get("strip_quotes", True) and len(got) >= 2 and got[0] == got[-1] and got[0] in "\"'":
        got = got[1:-1].strip()
    if not cfg.get("case_sensitive", False):
        expected_n, got_n = expected.lower(), got.lower()
    else:
        expected_n, got_n = expected, got
    if cfg.get("strip_punctuation", False):
        punct = ".,;:!?\"'`"
        expected_n = expected_n.strip(punct)
        got_n = got_n.strip(punct)
    ok = _ws(got_n) == _ws(expected_n)
    return GradeResult(ok, 1.0 if ok else 0.0,
                       f"expected {expected_n!r}, got {_ws(got_n)[:120]!r}")


def grade_contains(cfg: Dict[str, Any], output: str) -> GradeResult:
    all_k = [str(x) for x in cfg.get("all", [])]
    any_k = [str(x) for x in cfg.get("any", [])]
    none_k = [str(x) for x in cfg.get("none", [])]
    if not all_k and not any_k and not none_k:
        raise GraderError("contains grader needs at least one of 'all', 'any', 'none'")
    cs = bool(cfg.get("case_sensitive", False))
    text = output if cs else output.lower()
    conv = (lambda s: s) if cs else (lambda s: s.lower())
    matched_all = [k for k in all_k if conv(k) in text]
    matched_any = [k for k in any_k if conv(k) in text]
    violated_none = [k for k in none_k if conv(k) in text]
    all_ok = len(matched_all) == len(all_k)
    any_ok = (not any_k) or bool(matched_any)
    none_ok = not violated_none
    # score: fraction of 'all' keywords matched; halved when 'any' is unsatisfied;
    # zeroed when a forbidden ('none') keyword appears
    score = (len(matched_all) / len(all_k)) if all_k else 1.0
    if any_k and not any_ok:
        score *= 0.5
    if not none_ok:
        score *= 0.0
    passed = all_ok and any_ok and none_ok
    parts = []
    if all_k:
        parts.append(f"all {len(matched_all)}/{len(all_k)}")
    if any_k:
        parts.append(f"any {'hit' if any_ok else 'miss'}")
    if none_k:
        parts.append(f"none {'clean' if none_ok else 'violated:' + ','.join(violated_none)}")
    if not passed and all_k:
        missing = [k for k in all_k if k not in matched_all]
        if missing:
            parts.append("missing:" + ",".join(missing[:4]))
    return GradeResult(passed, round(score, 4), "; ".join(parts))


def _compile_regex(cfg: Dict[str, Any], where: str = "regex") -> Tuple[re.Pattern, bool, int]:
    pattern = cfg.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise GraderError(f"{where} grader requires a non-empty 'pattern'")
    flags = 0
    for f in cfg.get("flags", []) or []:
        f = str(f).lower()
        if f not in ("i", "m", "s", "x"):
            raise GraderError(f"{where}: unsupported regex flag {f!r} (use i, m, s, x)")
        flags |= {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL, "x": re.VERBOSE}[f]
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        raise GraderError(f"{where}: invalid regex {pattern!r}: {exc}")
    min_matches = cfg.get("min_matches", 1)
    if not isinstance(min_matches, int) or isinstance(min_matches, bool) or min_matches < 1:
        raise GraderError(f"{where}: 'min_matches' must be an integer >= 1")
    return rx, bool(cfg.get("full_match", False)), min_matches


def grade_regex(cfg: Dict[str, Any], output: str) -> GradeResult:
    rx, full_match, min_matches = _compile_regex(cfg)
    text = output.strip()
    if full_match:
        ok = rx.fullmatch(text) is not None
        return GradeResult(ok, 1.0 if ok else 0.0, f"pattern {'matched' if ok else 'did not match'} full output")
    count = sum(1 for _ in rx.finditer(output))
    ok = count >= min_matches
    return GradeResult(ok, 1.0 if ok else 0.0, f"{count} match(es), need >= {min_matches}")


# ---------------------------------------------------------------------------
# JSON schema (subset) validation
# ---------------------------------------------------------------------------
def extract_json(text: str) -> Tuple[Optional[Any], str]:
    """Extract the first JSON value from model output (fences tolerated)."""
    raw = (text or "").strip()
    if not raw:
        return None, "empty output"
    fence = re.search(r"```(?:json|JSON)?\s*\n(.*?)```", raw, re.S)
    candidates: List[str] = []
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(raw)
    # raw_decode from the first '{' or '['
    for cand in list(candidates):
        idx = min([i for i in (cand.find("{"), cand.find("[")) if i >= 0], default=-1)
        if idx > 0:
            candidates.append(cand[idx:])
    last_err = "no JSON value found"
    dec = json.JSONDecoder()
    for cand in candidates:
        try:
            val, _ = dec.raw_decode(cand.lstrip())
            return val, ""
        except ValueError as exc:
            last_err = str(exc)
        try:
            return json.loads(cand), ""
        except ValueError as exc:
            last_err = str(exc)
    return None, f"invalid JSON: {last_err}"


def _type_ok(value: Any, typ: str) -> bool:
    if typ == "object":
        return isinstance(value, dict)
    if typ == "array":
        return isinstance(value, list)
    if typ == "string":
        return isinstance(value, str)
    if typ == "boolean":
        return isinstance(value, bool)
    if typ == "null":
        return value is None
    if typ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if typ == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return True


def _validate_json(value: Any, schema: Any, path: str, errors: List[str], counter: List[int]) -> None:
    counter[0] += 1
    if schema is True or schema == {}:
        return
    if schema is False:
        errors.append(f"{path}: schema is false")
        return
    if not isinstance(schema, dict):
        raise GraderError(f"json_schema: schema at {path} must be an object")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        for t in types:
            if t not in ("object", "array", "string", "integer", "number", "boolean", "null"):
                raise GraderError(f"json_schema: unsupported type {t!r} at {path}")
        if not any(_type_ok(value, t) for t in types):
            errors.append(f"{path}: expected type {'/'.join(types)}, got {type(value).__name__}")
            return
    if "enum" in schema:
        counter[0] += 1
        if value not in schema["enum"]:
            errors.append(f"{path}: {value!r} not in enum {schema['enum']}")
    if "equals" in schema:
        counter[0] += 1
        if value != schema["equals"]:
            errors.append(f"{path}: expected {schema['equals']!r}, got {value!r}")
    if "const" in schema:
        counter[0] += 1
        if value != schema["const"]:
            errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for kw, op in (("minimum", lambda a, b: a >= b), ("maximum", lambda a, b: a <= b),
                       ("exclusiveMinimum", lambda a, b: a > b), ("exclusiveMaximum", lambda a, b: a < b)):
            if kw in schema:
                counter[0] += 1
                if not op(value, schema[kw]):
                    errors.append(f"{path}: {value} violates {kw} {schema[kw]}")
    if isinstance(value, str):
        if "minLength" in schema:
            counter[0] += 1
            if len(value) < schema["minLength"]:
                errors.append(f"{path}: length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema:
            counter[0] += 1
            if len(value) > schema["maxLength"]:
                errors.append(f"{path}: length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema:
            counter[0] += 1
            try:
                rx = re.compile(schema["pattern"])
            except re.error as exc:
                raise GraderError(f"json_schema: invalid pattern at {path}: {exc}")
            if not rx.search(value):
                errors.append(f"{path}: does not match pattern {schema['pattern']!r}")
    if isinstance(value, list):
        if "minItems" in schema:
            counter[0] += 1
            if len(value) < schema["minItems"]:
                errors.append(f"{path}: {len(value)} items < minItems {schema['minItems']}")
        if "maxItems" in schema:
            counter[0] += 1
            if len(value) > schema["maxItems"]:
                errors.append(f"{path}: {len(value)} items > maxItems {schema['maxItems']}")
        if "items" in schema:
            for i, item in enumerate(value):
                _validate_json(item, schema["items"], f"{path}[{i}]", errors, counter)
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for req in schema.get("required", []) or []:
            counter[0] += 1
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        for k, v in value.items():
            if k in props:
                _validate_json(v, props[k], f"{path}.{k}", errors, counter)
            else:
                ap = schema.get("additionalProperties", True)
                if ap is False:
                    counter[0] += 1
                    errors.append(f"{path}: unexpected key {k!r}")
                elif isinstance(ap, dict):
                    _validate_json(v, ap, f"{path}.{k}", errors, counter)


def grade_json_schema(cfg: Dict[str, Any], output: str) -> GradeResult:
    schema = cfg.get("schema")
    if schema is None:
        schema = {k: v for k, v in cfg.items() if k != "type"}
    if not isinstance(schema, dict):
        raise GraderError("json_schema grader requires a 'schema' object")
    value, err = extract_json(output)
    if err:
        return GradeResult(False, 0.0, err)
    errors: List[str] = []
    counter = [0]
    _validate_json(value, schema, "$", errors, counter)
    if not errors:
        return GradeResult(True, 1.0, "valid")
    total = max(1, counter[0])
    score = max(0.0, 1.0 - len(errors) / total)
    return GradeResult(False, round(score, 4), "; ".join(errors[:5]))


# ---------------------------------------------------------------------------
# numeric tolerance
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?\s*%?")


def _numbers_with_pct(text: str) -> List[Tuple[float, bool]]:
    out: List[Tuple[float, bool]] = []
    for m in _NUM_RE.finditer(text or ""):
        raw = m.group(0).strip()
        is_pct = raw.endswith("%")
        if is_pct:
            raw = raw[:-1].strip()
        try:
            out.append((float(raw.replace(",", "")), is_pct))
        except ValueError:
            continue
    return out


def grade_numeric_tolerance(cfg: Dict[str, Any], output: str) -> GradeResult:
    if "expected" not in cfg:
        raise GraderError("numeric_tolerance grader requires 'expected'")
    expected = float(cfg["expected"])
    tol = float(cfg.get("tolerance", 0.0))
    if tol < 0:
        raise GraderError("numeric_tolerance: tolerance must be >= 0")
    relative = bool(cfg.get("relative", False))
    percent = bool(cfg.get("percent", False))
    which = cfg.get("extract", "last")
    if which not in ("last", "first"):
        raise GraderError("numeric_tolerance: extract must be 'last' or 'first'")
    nums = _numbers_with_pct(output)
    if not nums:
        return GradeResult(False, 0.0, "no number found in output")
    val, is_pct = nums[-1] if which == "last" else nums[0]
    if percent:
        # "12.5%" or "12.5" -> percentage points; a bare fraction below 1 (0.125) -> percent
        if is_pct:
            pass
        elif abs(val) < 1 and abs(expected) >= 1:
            val = val * 100.0
    allowed = tol * (abs(expected) if relative else 1.0)
    diff = abs(val - expected)
    ok = diff <= allowed + 1e-12
    score = 1.0 if ok else max(0.0, 1.0 - diff / max(abs(expected), 1e-9))
    if score < 0.05:
        score = 0.0
    return GradeResult(ok, round(score, 4), f"expected {expected:g} ± {allowed:g}, got {val:g}")


# ---------------------------------------------------------------------------
# code syntax (Python AST)
# ---------------------------------------------------------------------------
def extract_code(text: str, language: str = "python") -> str:
    fences = re.findall(r"```([A-Za-z0-9_+\-]*)\s*\n(.*?)```", text or "", re.S)
    lang_aliases = {"python": {"python", "py", "python3"}, "javascript": {"javascript", "js"}}
    wanted = lang_aliases.get(language, {language})
    if fences:
        for info, body in fences:
            if info.strip().lower() in wanted:
                return body.strip("\n")
        return fences[0][1].strip("\n")
    return (text or "").strip()


def _defined_names(tree: ast.AST) -> set:
    """Names defined anywhere in the module: functions, classes (methods
    included) and module-level assignments."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    for node in getattr(tree, "body", []):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    return names


def grade_code_syntax(cfg: Dict[str, Any], output: str) -> GradeResult:
    language = str(cfg.get("language", "python")).lower()
    if language not in ("python", "py"):
        raise GraderError(f"code_syntax: unsupported language {language!r} (only 'python' is supported)")
    code = extract_code(output, "python")
    must = [str(s) for s in cfg.get("must_contain_symbols", []) or []]
    if not code.strip():
        return GradeResult(False, 0.0, "no code in output")
    candidates = [code]
    # tolerate leading prose: try from the first top-level definition line
    m = re.search(r"(?m)^(?:async\s+def|def|class|import|from)\s+\w+", code)
    if m and m.start() > 0:
        candidates.append(code[m.start():])
    tree = None
    last_err = ""
    for cand in candidates:
        try:
            tree = ast.parse(cand)
            break
        except (SyntaxError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    if tree is None:
        return GradeResult(False, 0.0, f"syntax error: {last_err}")
    defined = _defined_names(tree)
    missing = [s for s in must if s not in defined]
    if missing:
        score = 0.5 * (len(must) - len(missing)) / len(must) if must else 0.5
        return GradeResult(False, round(score, 4), f"syntax OK but missing symbols: {', '.join(missing)}")
    return GradeResult(True, 1.0, "syntax OK" + (f", symbols: {', '.join(must)}" if must else ""))


# ---------------------------------------------------------------------------
# weighted composite
# ---------------------------------------------------------------------------
def grade_weighted_composite(cfg: Dict[str, Any], output: str) -> GradeResult:
    comps = cfg.get("components")
    if not isinstance(comps, list) or not comps:
        raise GraderError("weighted_composite requires a non-empty 'components' list")
    threshold = float(cfg.get("pass_threshold", 0.75))
    if not (0.0 <= threshold <= 1.0 + 1e-9):
        raise GraderError("weighted_composite: pass_threshold must be within [0, 1]")
    total_w = 0.0
    acc = 0.0
    details: List[str] = []
    for i, comp in enumerate(comps):
        if not isinstance(comp, dict) or "grader" not in comp:
            raise GraderError(f"weighted_composite components[{i}] needs 'grader'")
        w = float(comp.get("weight", 1.0))
        if w < 0:
            raise GraderError(f"weighted_composite components[{i}] weight must be >= 0")
        res = grade(comp["grader"], output)
        total_w += w
        acc += w * res.score
        details.append(f"{comp['grader'].get('type', '?')}={res.score:g}{'✓' if res.passed else '✗'}")
    if total_w <= 0:
        raise GraderError("weighted_composite: weights must sum to > 0")
    score = round(acc / total_w, 4)
    passed = score + 1e-9 >= threshold
    return GradeResult(passed, score, f"score {score:g} (threshold {threshold:g}): " + ", ".join(details))


GRADERS = {
    "exact": grade_exact,
    "contains": grade_contains,
    "regex": grade_regex,
    "json_schema": grade_json_schema,
    "numeric_tolerance": grade_numeric_tolerance,
    "code_syntax": grade_code_syntax,
    "weighted_composite": grade_weighted_composite,
}


def validate_grader(cfg: Any, where: str = "grader") -> None:
    """Validate a grader spec at suite-load time (raises GraderError)."""
    if not isinstance(cfg, dict):
        raise GraderError(f"{where}: grader must be an object")
    typ = cfg.get("type")
    if typ not in GRADERS:
        raise GraderError(f"{where}: unknown grader type {typ!r} (known: {', '.join(sorted(GRADERS))})")
    if typ == "exact":
        if "expected" not in cfg:
            raise GraderError(f"{where}: exact grader requires 'expected'")
    elif typ == "contains":
        if not any(k in cfg for k in ("all", "any", "none")):
            raise GraderError(f"{where}: contains grader needs 'all', 'any' or 'none'")
        for k in ("all", "any", "none"):
            if k in cfg and not isinstance(cfg[k], list):
                raise GraderError(f"{where}: contains.{k} must be a list")
    elif typ == "regex":
        _compile_regex(cfg, where)
    elif typ == "json_schema":
        schema = cfg.get("schema")
        if schema is None:
            schema = {k: v for k, v in cfg.items() if k != "type"}
        if not isinstance(schema, dict):
            raise GraderError(f"{where}: json_schema requires 'schema'")
        _validate_json_schema_definition(schema, where)
    elif typ == "numeric_tolerance":
        if "expected" not in cfg:
            raise GraderError(f"{where}: numeric_tolerance requires 'expected'")
        try:
            float(cfg["expected"])
            if float(cfg.get("tolerance", 0.0)) < 0:
                raise ValueError
        except (TypeError, ValueError):
            raise GraderError(f"{where}: numeric_tolerance expected/tolerance must be numbers (tolerance >= 0)")
        if cfg.get("extract", "last") not in ("last", "first"):
            raise GraderError(f"{where}: numeric_tolerance extract must be 'last' or 'first'")
    elif typ == "code_syntax":
        lang = str(cfg.get("language", "python")).lower()
        if lang not in ("python", "py"):
            raise GraderError(f"{where}: code_syntax supports language 'python' only")
        if "must_contain_symbols" in cfg and not isinstance(cfg["must_contain_symbols"], list):
            raise GraderError(f"{where}: must_contain_symbols must be a list")
    elif typ == "weighted_composite":
        comps = cfg.get("components")
        if not isinstance(comps, list) or not comps:
            raise GraderError(f"{where}: weighted_composite requires 'components'")
        total = 0.0
        for i, comp in enumerate(comps):
            if not isinstance(comp, dict) or "grader" not in comp:
                raise GraderError(f"{where}.components[{i}] needs 'grader'")
            try:
                w = float(comp.get("weight", 1.0))
            except (TypeError, ValueError):
                raise GraderError(f"{where}.components[{i}] weight must be a number")
            if w < 0:
                raise GraderError(f"{where}.components[{i}] weight must be >= 0")
            total += w
            validate_grader(comp["grader"], f"{where}.components[{i}].grader")
        if total <= 0:
            raise GraderError(f"{where}: weighted_composite weights must sum to > 0")


def _validate_json_schema_definition(schema: Any, where: str, depth: int = 0) -> None:
    if depth > 20:
        raise GraderError(f"{where}: json_schema nested too deeply")
    if not isinstance(schema, dict):
        return
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        for t in types:
            if t not in ("object", "array", "string", "integer", "number", "boolean", "null"):
                raise GraderError(f"{where}: json_schema unsupported type {t!r}")
    for k in ("properties",):
        if k in schema:
            if not isinstance(schema[k], dict):
                raise GraderError(f"{where}: json_schema '{k}' must be an object")
            for v in schema[k].values():
                _validate_json_schema_definition(v, where, depth + 1)
    for k in ("items", "additionalProperties"):
        if k in schema and isinstance(schema[k], dict):
            _validate_json_schema_definition(schema[k], where, depth + 1)
    if "required" in schema and not isinstance(schema["required"], list):
        raise GraderError(f"{where}: json_schema 'required' must be a list")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise GraderError(f"{where}: json_schema 'enum' must be a list")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except re.error as exc:
            raise GraderError(f"{where}: json_schema invalid pattern: {exc}")


def grade(grader_cfg: Dict[str, Any], output: str) -> GradeResult:
    typ = grader_cfg.get("type") if isinstance(grader_cfg, dict) else None
    fn = GRADERS.get(typ)
    if fn is None:
        raise GraderError(f"unknown grader type {typ!r}")
    res = fn(grader_cfg, output if output is not None else "")
    return GradeResult(bool(res.passed), max(0.0, min(1.0, float(res.score))), str(res.detail))
