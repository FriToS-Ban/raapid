"""CLI: python -m src.cli "your question" [--provider anthropic] [--prompt v1] [--fault bad_enum] [--tool-failure timeout]"""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser(description="Grounded clinical-document QA micro-service (CLI)")
    p.add_argument("query")
    p.add_argument("--provider", choices=["nvidia", "anthropic", "openai", "mock"])
    p.add_argument("--model")
    p.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    p.add_argument("--fault", help="mock only: fenced_json | bad_enum | always_bad | bad_quote | invent_code")
    p.add_argument("--tool-failure", choices=["timeout", "flaky"], help="simulate ICD-10 service failure")
    p.add_argument("--trace", action="store_true", help="print verification + trace too")
    a = p.parse_args()
    if a.fault:
        os.environ["MOCK_FAULT"] = a.fault
    if a.tool_failure:
        os.environ["SIMULATE_TOOL_FAILURE"] = a.tool_failure

    from .agent import answer
    r = answer(a.query, provider=a.provider, model=a.model, prompt_version=a.prompt)
    out = r.model_dump() if a.trace else {"status": r.status, "result": r.result and r.result.model_dump(),
                                          "error": r.error,
                                          "guardrail_actions": r.verification.guardrail_actions}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
