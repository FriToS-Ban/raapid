"""Every LLM call is logged as one JSON line: tokens and latency feed the cost report.
No query text or document text is logged, so the log would stay PHI-free on real data."""
import json
import time

from . import config


def log_call(provider, model, prompt_version, r):
    config.LOG_DIR.mkdir(exist_ok=True)
    with open(config.LOG_DIR / "calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "provider": provider,
                            "model": model, "prompt": prompt_version,
                            "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                            "latency_ms": r.latency_ms, "tool_calls": len(r.tool_calls)}) + "\n")
