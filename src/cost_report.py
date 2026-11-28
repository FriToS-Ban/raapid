"""python -m src.cost_report --results evals/results_anthropic_v2.json --model claude-haiku-5-5 --docs-per-day 5000
Uses the REAL token counts measured during an eval run and projects them to a daily volume."""
import argparse
import json

from . import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(config.ROOT / "evals" / "results_mock_v2.json"))
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--docs-per-day", type=int, default=5000)
    ap.add_argument("--input-price", type=float, help="USD per 1M input tokens (overrides the table)")
    ap.add_argument("--output-price", type=float, help="USD per 1M output tokens (overrides the table)")
    ap.add_argument("--batch-discount", type=float, default=0.5, help="Batch API price multiplier")
    a = ap.parse_args()
    data = json.load(open(a.results, encoding="utf-8"))
    traces = [c["response"]["trace"] for c in data["cases"] if c["response"]["trace"]["llm_calls"] > 0]
    n = len(traces)
    tin = sum(t["input_tokens"] for t in traces) / n
    tout = sum(t["output_tokens"] for t in traces) / n
    calls = sum(t["llm_calls"] for t in traces) / n
    lat = sorted(t["latency_ms"] for t in traces)
    price = dict(config.PRICE_PER_MTOK.get(a.model, {"input": 0.0, "output": 0.0}))
    if a.input_price is not None:
        price["input"] = a.input_price
    if a.output_price is not None:
        price["output"] = a.output_price
    per_q = tin / 1e6 * price["input"] + tout / 1e6 * price["output"]
    day = per_q * a.docs_per_day
    print(f"measured over {n} queries that reached the LLM ({a.results})")
    print(f"  avg input tokens/query  {tin:,.0f}\n  avg output tokens/query {tout:,.0f}\n  avg LLM calls/query     {calls:.2f}")
    print(f"  latency p50 {lat[n // 2]} ms, max {lat[-1]} ms")
    print(f"\nprojected on {a.model} (${price['input']}/${price['output']} per MTok in/out):")
    print(f"  per query  ${per_q:.6f}")
    print(f"  per day    ${day:,.2f}  ({a.docs_per_day:,} docs)")
    print(f"  per month  ${day * 30:,.2f}   | with Batch API: ${day * 30 * a.batch_discount:,.2f}")


if __name__ == "__main__":
    main()
