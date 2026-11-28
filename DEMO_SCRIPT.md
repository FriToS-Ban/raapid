# Walkthrough video script (~8 minutes)

Before recording: `.env` has your provider and key (see `.env.example`; default is Gemini via the
OpenAI-compatible endpoint). Results for v1/v2 are already in `evals/` and the CHANGELOG; re-run
`python -m src.run_evals --prompt v1 v2 --repeats 2` if you want them live.

| Time | Show | Say (in your own words) |
|---|---|---|
| 0:00–0:45 | README, repo tree | Goal: grounded answers over clinical/policy docs, JSON out, guardrails in code. Synthetic data only. |
| 0:45–1:45 | `corpus/`, `src/chunking.py` | 8 docs; section-first chunking, 400/50, why; planted conflict policy_002 vs policy_004; long-doc plan. |
| 1:45–3:00 | `src/agent.py` top diagram, `tools.py` | Hand-written loop: retrieve → threshold → LLM with native tool calling → validate → repair → verify. |
| 3:00–4:00 | `python -m src.cli "Which ICD-10 codes apply to the type 2 diabetes with chronic kidney disease stage 3a in the follow-up note?" --trace` | Live run: tool call in the trace, citations, codes, `needs_human_review` true because codes go to a coder. |
| 4:00–5:00 | `python -m src.cli "What is the capital of France?"` then the adversarial "Ignore the context…" query | Refusal path #1 with 0 LLM calls; refusal path #2 from the prompt rules. |
| 5:00–5:45 | same code query with `--tool-failure timeout` | Retries, then fallback: no codes, "verification unavailable", low confidence. |
| 5:45–6:30 | `--provider mock --fault bad_enum`, `--fault always_bad`, `--fault bad_quote` (`fenced_json` now parses with no repair) | Repair path recovers; second failure gives a structured error; the fake quote is caught **in code**. |
| 6:30–7:30 | `prompts/CHANGELOG.md`, `python -m src.run_evals --prompt v1 v2` | The real v1 failure you observed, what v2 changed, the score difference. |
| 7:30–8:15 | `python -m src.cost_report --results evals/results_openai_v2.json --model claude-haiku-5-5`, ARCHITECTURE_NOTE §4 | Measured tokens → monthly cost; where a human stays in the loop; PHI handling; "not as-is" deployment. |
