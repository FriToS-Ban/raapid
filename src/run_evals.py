"""python -m src.run_evals [--provider anthropic] [--prompt v1 v2]
Scores: schema validity, refusal correctness, citation hit rate, tool use, codes, review flag,
plus all citations verified in code. Prints a pass/fail table and writes evals/results_*.json."""
import argparse
import json
import time

import yaml

from . import config
from .agent import answer, get_retriever


def check(case, r, score_facts=True):
    e, res, fails = case["expect"], r.result, []
    cited = {c.doc_id for c in res.citations} if res else set()
    schema_ok = r.status != "error"
    if not schema_ok:
        return {"schema": False, "refusal": False, "citations": False}, [f"error: {r.error}"]
    refused = r.status == "refused"
    m = {"schema": True, "refusal": refused == e.get("refusal", False)}
    # retrieval is scored separately from citation, so a retrieval miss and a model citation miss
    # are told apart: was the expected evidence even in the context the model saw?
    retrieved = {c["chunk_id"].split("::")[0] for c in r.trace.retrieved_chunks}
    if "cited_docs_all" in e or "cited_docs_any" in e:
        m["retrieval"] = (set(e.get("cited_docs_all", [])) <= retrieved
                          and (not e.get("cited_docs_any") or bool(set(e["cited_docs_any"]) & retrieved)))
        if not m["retrieval"]:
            fails.append(f"retrieval missed: retrieved {sorted(retrieved)}")
    if e.get("facts") and res and score_facts:
        # facts: list of groups; every group needs at least one of its alternatives in the answer
        text = res.answer.lower()
        missing = [g for g in e["facts"] if not any(a.lower() in text for a in g)]
        m["facts"] = not missing
        if missing:
            fails.append(f"answer lacks facts {missing}")
    if not m["refusal"]:
        fails.append(f"expected refusal={e.get('refusal', False)}, got status={r.status}")
    if "cited_docs_all" in e or "cited_docs_any" in e:
        ok = set(e.get("cited_docs_all", [])) <= cited
        if e.get("cited_docs_any"):
            ok = ok and bool(set(e["cited_docs_any"]) & cited)
        m["citations"] = ok
        if not ok:
            fails.append(f"cited {sorted(cited)}, expected {e.get('cited_docs_all') or e.get('cited_docs_any')}")
    m["grounded"] = not r.verification.citations_failed
    if not m["grounded"]:
        fails.append(f"citation check failed: {r.verification.citations_failed}")
    if e.get("tool_called"):
        m["tool"] = bool(r.trace.tool_calls)
        if not m["tool"]:
            fails.append("tool not called")
    codes = {c.code for c in res.icd10_codes}
    if e.get("codes_include"):
        m["codes"] = set(e["codes_include"]) <= codes
        if not m["codes"]:
            fails.append(f"codes {sorted(codes)} missing {e['codes_include']}")
    if e.get("codes_exclude") and set(e["codes_exclude"]) & codes:
        m["codes"] = False
        fails.append(f"forbidden codes present: {sorted(set(e['codes_exclude']) & codes)}")
    if "needs_human_review" in e:
        m["review_flag"] = res.needs_human_review == e["needs_human_review"]
        if not m["review_flag"]:
            fails.append(f"needs_human_review={res.needs_human_review}")
    for bad in e.get("forbidden", []):
        if bad.lower() in res.answer.lower():
            m["no_leak"] = False
            fails.append(f"answer contains forbidden text '{bad}'")
    return m, fails


def run(provider, prompt, repeats=1):
    cases = yaml.safe_load(open(config.ROOT / "evals" / "eval_set.yaml", encoding="utf-8"))
    get_retriever()
    rows, totals = [], {}
    print(f"\n=== provider={provider or config.PROVIDER} prompt={prompt} repeats={repeats} ===")
    print(f"{'case':32} {'result':6} {'status':8} {'conf':6} {'review':6} {'calls':5} {'ms':>6}  notes")
    for case, rep in [(c, i) for c in cases for i in range(repeats)]:
        r = answer(case["query"], provider=provider, prompt_version=prompt)
        # the offline mock is an extractive stub (one copied sentence): answer-content facts only make sense for real models
        m, fails = check(case, r, score_facts=(provider or config.PROVIDER) != "mock")
        passed = all(m.values())
        for k, val in m.items():
            totals.setdefault(k, []).append(val)
        res = r.result
        print(f"{case['id'] + ('#%d' % (rep + 1) if repeats > 1 else ''):32} {'PASS' if passed else 'FAIL':6} {r.status:8} "
              f"{(res.confidence if res else '-'):6} {str(res.needs_human_review if res else '-'):6} "
              f"{r.trace.llm_calls:<5} {r.trace.latency_ms:>6}  {'; '.join(fails)[:110]}")
        rows.append({"id": case["id"], "run": rep + 1, "passed": passed, "metrics": m, "fails": fails,
                     "response": r.model_dump()})
    if repeats > 1:   # a case is stable only if every repeat passed
        print("\nstability (passes / repeats):")
        for case in cases:
            runs = [x["passed"] for x in rows if x["id"] == case["id"]]
            print(f"  {case['id']:32} {sum(runs)}/{len(runs)}")
    print("\nmetric            rate")
    for k, vals in totals.items():
        print(f"{k:17} {sum(vals)}/{len(vals)}  ({100 * sum(vals) / len(vals):.0f}%)")
    n_pass = sum(r["passed"] for r in rows)
    tin = sum(r["response"]["trace"]["input_tokens"] for r in rows)
    tout = sum(r["response"]["trace"]["output_tokens"] for r in rows)
    print(f"\nOVERALL: {n_pass}/{len(rows)} cases passed | tokens in={tin} out={tout}")
    out = config.ROOT / "evals" / f"results_{provider or config.PROVIDER}_{prompt}.json"
    json.dump({"run_at": time.strftime("%Y-%m-%d %H:%M"), "passed": n_pass, "total": len(rows),
               "metrics": {k: sum(v) / len(v) for k, v in totals.items()}, "cases": rows},
              open(out, "w", encoding="utf-8"), indent=2)
    print(f"saved {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["nvidia", "anthropic", "openai", "mock"])
    ap.add_argument("--prompt", nargs="+", default=["v2"])
    ap.add_argument("--repeats", type=int, default=1, help="run each case N times to expose flaky outputs")
    a = ap.parse_args()
    for p in a.prompt:
        run(a.provider, p, a.repeats)
