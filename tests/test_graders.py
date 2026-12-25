from __future__ import annotations

import pytest

from model_arena_cli.errors import GraderError
from model_arena_cli.graders import extract_code, extract_json, grade, validate_grader


# ---------------------------------------------------------------------------
# exact
# ---------------------------------------------------------------------------
def test_exact_variants():
    g = {"type": "exact", "expected": "FALSE"}
    assert grade(g, "  false\n").passed is True
    assert grade(g, "\"FALSE\"").passed is True  # quotes stripped
    assert grade(g, "true").passed is False
    assert grade({"type": "exact", "expected": "False", "case_sensitive": True}, "false").passed is False
    assert grade({"type": "exact", "expected": "Paris", "strip_punctuation": True}, "Paris.").passed is True
    assert grade({"type": "exact", "expected": "a b"}, " a   b \n").passed is True


# ---------------------------------------------------------------------------
# contains
# ---------------------------------------------------------------------------
def test_contains_all_any_none_and_partial_score():
    g = {"type": "contains", "all": ["timeout", "3"], "any": ["retry", "attempt"], "none": ["DELETE"]}
    assert grade(g, "A TIMEOUT of 3s; retry later.").passed is True
    r = grade(g, "A timeout happens. No number here.")
    assert not r.passed and 0 < r.score < 1  # 'timeout' matched, '3' missing
    r2 = grade(g, "timeout 3 but this is a DELETE")
    assert not r2.passed and r2.score == 0.0  # none violated
    r3 = grade(g, "timeout 3 without the keyword")
    assert not r3.passed  # any missed
    r4 = grade({"type": "contains", "all": ["x"], "case_sensitive": True}, "X")
    assert not r4.passed
    assert grade({"type": "contains", "any": ["a", "b"]}, "b").passed is True


# ---------------------------------------------------------------------------
# regex
# ---------------------------------------------------------------------------
def test_regex_modes():
    assert grade({"type": "regex", "pattern": "ORD-\\d{5}", "full_match": True}, "ORD-48213").passed
    assert not grade({"type": "regex", "pattern": "ORD-\\d{5}", "full_match": True}, "id ORD-48213").passed
    assert grade({"type": "regex", "pattern": "ORD-\\d{5}"}, "id ORD-48213 ok").passed
    g = {"type": "regex", "pattern": "(?m)^-\\s+\\S.*$", "min_matches": 3}
    assert grade(g, "- a\n- b\n- c").passed
    assert not grade(g, "- a\n- b").passed
    g2 = {"type": "regex", "pattern": "having\\s+count", "flags": ["i"]}
    assert grade(g2, "HAVING COUNT(*) > 3").passed
    with pytest.raises(GraderError):
        validate_grader({"type": "regex", "pattern": "("})
    with pytest.raises(GraderError):
        validate_grader({"type": "regex", "pattern": "x", "flags": ["z"]})
    with pytest.raises(GraderError):
        validate_grader({"type": "regex", "pattern": "x", "min_matches": 0})


# ---------------------------------------------------------------------------
# json_schema
# ---------------------------------------------------------------------------
SCHEMA = {
    "type": "object", "required": ["name", "age", "hobbies"], "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "equals": "Alice"},
        "age": {"type": "integer", "minimum": 30, "maximum": 30},
        "hobbies": {"type": "array", "minItems": 3, "items": {"type": "string", "minLength": 1}},
    },
}


def test_json_schema_extraction_and_validation():
    g = {"type": "json_schema", "schema": SCHEMA}
    good = '{"name": "Alice", "age": 30, "hobbies": ["photography", "hiking", "chess"]}'
    assert grade(g, good).passed
    assert grade(g, "Here you go:\n```json\n" + good + "\n```").passed
    assert grade(g, "Sure! " + good + " hope that helps").passed
    r = grade(g, '{"name": "Alice", "age": "30", "hobbies": []}')
    assert not r.passed and 0 < r.score < 1 and "expected type integer" in r.detail
    assert not grade(g, good[:-5] + "}").passed  # missing key
    assert not grade(g, '{"name": "Bob", "age": 30, "hobbies": ["a","b","c"]}').passed
    assert not grade(g, '{"name": "Alice", "age": true, "hobbies": ["a","b","c"]}').passed  # bool is not integer
    assert not grade(g, '{"name": "Alice", "age": 30, "hobbies": ["a"], "extra": 1}').passed
    assert not grade(g, "not json at all").passed
    assert not grade(g, "").passed


def test_json_schema_array_enum_and_partial_score():
    schema = {"type": "array", "minItems": 3, "maxItems": 3, "items": {
        "type": "object", "required": ["id", "enabled"], "additionalProperties": False,
        "properties": {"id": {"type": "integer", "minimum": 1, "maximum": 3},
                       "enabled": {"type": "boolean"}}}}
    g = {"type": "json_schema", "schema": schema}
    assert grade(g, '[{"id":1,"enabled":true},{"id":2,"enabled":false},{"id":3,"enabled":true}]').passed
    assert not grade(g, '{"id": 1, "enabled": true}').passed
    assert not grade(g, '[{"id":1,"enabled":true},{"id":2,"enabled":false},{"id":3,"enabled":"yes"}]').passed
    g2 = {"type": "json_schema", "schema": {"type": "object", "required": ["sentiment", "confidence"],
                                            "properties": {"sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
                                                           "confidence": {"type": "number", "minimum": 0, "maximum": 1}}}}
    assert grade(g2, '{"sentiment":"negative","confidence":0.95}').passed
    assert not grade(g2, '{"sentiment":"angry","confidence":0.95}').passed
    assert not grade(g2, '{"sentiment":"negative","confidence":1.5}').passed
    assert grade(g2, '{"sentiment":"negative","confidence":1}').passed  # int is a number


def test_json_shorthand_without_schema_key():
    g = {"type": "json_schema", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    assert grade(g, '{"a": 1}').passed
    assert not grade(g, '{"b": 1}').passed
    with pytest.raises(GraderError):
        validate_grader({"type": "json_schema", "schema": {"type": "banana"}})


def test_extract_json_edge_cases():
    assert extract_json("null")[0] is None and extract_json("null")[1] == ""
    assert extract_json('[1,2]')[0] == [1, 2]
    assert extract_json("{bad")[1].startswith("invalid JSON")
    assert extract_json("")[1] == "empty output"
    assert extract_json('text {"a": 1} trailing')[0] == {"a": 1}
    assert extract_json("```\n[1]\n```")[0] == [1]


# ---------------------------------------------------------------------------
# numeric
# ---------------------------------------------------------------------------
def test_numeric_tolerance_modes():
    g = {"type": "numeric_tolerance", "expected": 18, "tolerance": 0.01}
    assert grade(g, "The answer is 18.").passed
    assert grade(g, "Step 1: 22.5 - 4.5\nFinal: 18").passed
    assert not grade(g, "Final: 22.5").passed
    g_first = {"type": "numeric_tolerance", "expected": 5, "tolerance": 0.01, "extract": "first"}
    assert grade(g_first, "5 items cost 20 dollars").passed
    g_rel = {"type": "numeric_tolerance", "expected": 100, "tolerance": 0.05, "relative": True}
    assert grade(g_rel, "about 104.9").passed
    assert not grade(g_rel, "about 106").passed
    g_pct = {"type": "numeric_tolerance", "expected": 12.5, "tolerance": 0.01, "percent": True}
    assert grade(g_pct, "12.5%").passed
    assert grade(g_pct, "0.125").passed       # fraction form
    assert grade(g_pct, "12.5").passed        # percentage points without sign
    assert not grade(g_pct, "10%").passed
    assert grade({"type": "numeric_tolerance", "expected": 1234.5, "tolerance": 0.1}, "1,234.5").passed
    assert grade({"type": "numeric_tolerance", "expected": -4, "tolerance": 0.01}, "-4").passed
    r = grade(g, "no digits here")
    assert not r.passed and "no number" in r.detail
    with pytest.raises(GraderError):
        validate_grader({"type": "numeric_tolerance", "expected": 1, "tolerance": -1})
    with pytest.raises(GraderError):
        validate_grader({"type": "numeric_tolerance", "expected": 1, "extract": "middle"})


# ---------------------------------------------------------------------------
# code syntax
# ---------------------------------------------------------------------------
def test_code_syntax_variants():
    g = {"type": "code_syntax", "language": "python", "must_contain_symbols": ["dedupe"]}
    assert grade(g, "def dedupe(items):\n    return list(dict.fromkeys(items))\n").passed
    assert grade(g, "Here is the code:\n```python\ndef dedupe(items):\n    return items\n```\nDone.").passed
    r = grade(g, "def dedupe(items):\n    return list(set(items)\n")
    assert not r.passed and "syntax error" in r.detail and r.score == 0.0
    r2 = grade(g, "def other():\n    return 1\n")
    assert not r2.passed and "missing symbols" in r2.detail and r2.score == 0.0
    r3 = grade({"type": "code_syntax", "must_contain_symbols": ["dedupe", "other"]}, "def other():\n    return 1\n")
    assert not r3.passed and r3.score == 0.25  # one of two symbols present
    assert grade(g, "Sure, here it is:\ndef dedupe(xs):\n    return xs\n").passed  # prose stripped
    assert not grade(g, "").passed
    g_cls = {"type": "code_syntax", "must_contain_symbols": ["RateLimiter", "allow"]}
    code = "class RateLimiter:\n    def allow(self, key):\n        return True\n"
    assert grade(g_cls, code).passed  # methods count as symbols
    with pytest.raises(GraderError):
        validate_grader({"type": "code_syntax", "language": "rust"})


def test_extract_code_prefers_matching_fence():
    text = "```bash\necho hi\n```\n```python\nx = 1\n```"
    assert extract_code(text, "python") == "x = 1"
    assert extract_code("plain code", "python") == "plain code"


# ---------------------------------------------------------------------------
# weighted composite
# ---------------------------------------------------------------------------
def test_weighted_composite_threshold_and_nesting():
    g = {"type": "weighted_composite", "pass_threshold": 0.9, "components": [
        {"weight": 0.5, "grader": {"type": "numeric_tolerance", "expected": 18, "tolerance": 0.01, "extract": "last"}},
        {"weight": 0.25, "grader": {"type": "contains", "all": ["Final:"]}},
        {"weight": 0.25, "grader": {"type": "contains", "any": ["discount"]}},
    ]}
    r = grade(g, "A 20% discount applies. Final: 18")
    assert r.passed and r.score == 1.0
    r2 = grade(g, "Final: 22.50")
    assert not r2.passed and 0 < r2.score < 0.9  # numeric+Final matched, discount missed
    r3 = grade(g, "discount Final: 18")  # numeric extract "last" picks 18 ✓
    assert r3.passed
    nested = {"type": "weighted_composite", "pass_threshold": 1.0, "components": [
        {"weight": 1, "grader": {"type": "weighted_composite", "pass_threshold": 0.5, "components": [
            {"weight": 1, "grader": {"type": "exact", "expected": "x"}}]}},
        {"weight": 1, "grader": {"type": "contains", "all": ["x"]}},
    ]}
    assert grade(nested, "x").passed
    with pytest.raises(GraderError):
        validate_grader({"type": "weighted_composite", "components": []})
    with pytest.raises(GraderError):
        validate_grader({"type": "weighted_composite", "components": [{"weight": 0, "grader": {"type": "exact", "expected": "a"}}]})
    with pytest.raises(GraderError):
        validate_grader({"type": "weighted_composite", "components": [{"grader": {"type": "nope"}}]})
    with pytest.raises(GraderError):
        validate_grader({"type": "unknown"})
    with pytest.raises(GraderError):
        grade({"type": "unknown"}, "x")
