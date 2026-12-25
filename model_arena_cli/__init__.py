"""model-arena-cli — benchmark LLM providers on tokens, cost, latency and accuracy.

Compare Grok (xAI) / OpenAI / Anthropic / any OpenAI-compatible endpoint
(Ollama, vLLM, LM Studio, …) on the same task suite, find the Pareto-optimal
models (accuracy vs cost), replay traces through graders, diff two runs for
regressions, simulate routing policies and enforce CI quality gates.

An offline deterministic ``mock`` provider reproduces the full pipeline
without any API key.
"""

__version__ = "0.1.0"
SCHEMA_VERSION = "1.0"
