"""Exception hierarchy for model-arena-cli."""

from __future__ import annotations

from typing import Optional


class ArenaError(Exception):
    """Base error."""


class ConfigError(ArenaError):
    """Bad CLI options, suite file, pricing file or run file."""


class SuiteError(ConfigError):
    """Invalid benchmark suite."""


class GraderError(ConfigError):
    """Invalid grader configuration."""


class ProviderError(ArenaError):
    """A provider call failed.

    Attributes:
        status_code: HTTP status if any (429, 500, ...)
        retryable: whether the runner may retry (timeouts, 429, 5xx, broken responses)
        kind: short machine-readable category (http_429, timeout, bad_response, auth, missing_key, ...)
    """

    def __init__(self, message: str, status_code: Optional[int] = None, retryable: bool = False,
                 kind: str = "error"):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.kind = kind
