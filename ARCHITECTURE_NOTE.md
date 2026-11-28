# Task 1: Architecture note (Grounded GenAI micro-service)

## 1. Architecture
```
query ─► hybrid retrieve (dense + TF-IDF, top-k=4) ─ dense threshold ─(nothing clears)─► REFUSE (no LLM call)
                        │
                        ▼
      system prompt v2 + <chunk id=..> context + JSON Schema
                        │
                        ▼
      LLM (Gemini default; NVIDIA NIM / Anthropic / OpenAI) ◄─ tool results ─┐
           │ tool_call: lookup_icd10                        │
           └──► mock ICD-10 service (timeout 1.5s, 2 retries, backoff, fallback)
           │ final message
           ▼
      Pydantic validation ──fail──► 1 repair turn (error sent back) ──fail──► structured error
           │
           ▼
      code guardrails: quote-in-chunk check · tool-only codes · policy-conflict check · review invariant
           │
           ▼
      ServiceResponse {status, result, verification, trace}  +  token/latency log (no text, no PHI)
```
The service is a CLI (`src/cli.py`) plus a FastAPI wrapper (`src/api.py`). The agent loop is
hand-written (`src/agent.py`) on top of thin provider clients. There's no LangChain, so every
step can be inspected. The provider can be switched: Google Gemini (default, via its
OpenAI-compatible endpoint), NVIDIA NIM, Anthropic, OpenAI, or a deterministic offline mock used for
tests and CI. Two decoding choices matter: the first turn of a code question **forces** the
`lookup_icd10` call (`tool_choice`), and every turn that produces the final answer is sent with the
output JSON Schema as `response_format` (**constrained decoding**), with no tools offered on that turn.

## 2. Chunking strategy
- **Split on section headers first** (HPI, Labs, Medications, Assessment/Plan). Clinical
  notes are section-structured, and a diagnosis separated from its supporting evidence breaks
  grounding, so the section is the natural unit.
- **Cap at ~400 tokens with ~50 tokens of overlap**, applied only when a section is longer,
  and split on sentence boundaries. 400 tokens fits a full Assessment/Plan; the overlap keeps
  a sentence pair together across a split. Each chunk is prefixed with its document title and
  section (a contextual header), which helps retrieval match "assessment" or "heart failure".
- **Documents longer than the context window:** (1) retrieve at section level so only the
  relevant sections are sent; (2) for whole-chart tasks, map-reduce: summarise each section
  or encounter with citations kept as chunk IDs (map), then answer over those summaries
  (reduce), with the final quotes still verified against the original chunks.

## 3. Prompt and reasoning design
`prompts/system_v1.md` → `system_v2.md`; see `prompts/CHANGELOG.md`. v2 adds: answer only from
chunks; verbatim quotes with exact chunk IDs; a fixed refusal shape; a prompt-injection clause;
codes only via the tool; no coding of "history of / resolved" conditions (MEAT); surface
conflicts rather than picking one; defined confidence levels; strict raw-JSON output.
The design principle: **every rule that matters is also enforced in code**, because a prompt is
a request, not a guarantee.

## 4. Grounding and guardrails
| Risk | Control (where) |
|---|---|
| Nothing relevant in the corpus | Similarity threshold → refusal **without an LLM call** (`retriever.py`, `agent.py`) |
| Answer from parametric knowledge | v2 grounding rules + adversarial eval case + `forbidden` checks |
| Fabricated or paraphrased citation | Each `quote` must appear verbatim in the cited chunk, and that chunk must have been retrieved → else `confidence=low`, `needs_human_review=true` (`guardrails.py`) |
| Invented ICD-10 code | Codes kept only if `lookup_icd10` returned them in this run; descriptions replaced with the tool's canonical text |
| Tool outage | Timeout → retry with backoff → `status: unavailable` → no codes, "verification unavailable", human review |
| Malformed JSON / bad enum / extra field | Constrained decoding (schema as `response_format`) → tolerant JSON extraction (fences, `<think>`, chatty text) → Pydantic (`extra="forbid"`) → one repair turn → structured error |
| Reasoning model burns `max_tokens` (empty output) | Thinking switched off for NIM (`enable_thinking=false`); repair message that names empty/truncated output |
| Model skips the tool and writes codes from memory | First turn forces `lookup_icd10` for code questions; codes not returned by the tool are removed anyway |
| Right chunks, wrong ranking | Hybrid ranking (0.7 dense + 0.3 TF-IDF) so exact terms ("stage 3a", "follow-up note") count; refusal threshold stays on the dense score |
| Truncated output | `finish_reason=length` detected and recorded |
| Conflicting policies | Same-topic policies with different effective dates → conflict listed, confidence capped at medium, human review |
| Rate limits (429) / 5xx | Exponential backoff in `llm.with_retries` |

**Signals a reviewer can act on:** `confidence`, `missing_information[]`, `needs_human_review`,
plus a `verification` block that shows exactly which check fired.

**Human in the loop.** Every suggested code, every non-high-confidence answer, every policy
conflict and every refusal is routed to a certified coder (`needs_human_review=true` by
invariant). Nothing goes into a chart or a payer submission automatically. Why: a wrong
diagnosis code is an overpayment and audit (RADV) risk for the payer, coding often needs
clinical judgment the documents don't settle, and policy_001 itself requires a provider query
when documentation is ambiguous.

**PHI/PII on real data.** Use an LLM endpoint covered by a BAA with no data retention (or a
self-hosted NIM inside the VPC, so text never leaves our network). Minimum-necessary context
(only retrieved chunks are sent). De-identify or tokenise direct identifiers before indexing,
with the mapping in a separate secured store. Encrypt the index and logs at rest and in
transit. Logs here already hold token counts and latency only, never text. Add access-audited
retrieval, RBAC on who can query which charts, and retention limits.

## 5. Evaluation results
`evals/eval_set.yaml`: 10 cases (6 answerable incl. one tool-dependent, one conflict, one
"history of" non-codeable; 2 unanswerable; 1 adversarial; plus refusal checks). Metrics: schema
validity, refusal correctness, **retrieval** (was the expected doc in the context the model saw?),
**facts** (the answer states the expected facts), citation hit, verified grounding, tool use, codes,
review flag, knowledge-leak check. Retrieval and citation are scored separately so a retrieval miss
and a model citation miss can be told apart. `--repeats 2` runs every case twice to expose flaky outputs.

| Run | Passed | Schema | Refusal | Retrieval | Facts | Citation | Grounded |
|---|---|---|---|---|---|---|---|
| mock (offline, pipeline check; facts not scored) | 10/10 | 100% | 100% | 100% | n/a | 100% | 100% |
| Gemini 3.1 flash-lite, prompt v1 (2 repeats) | 17/20 | 100% | 100% | 100% | 100% | 93% | 90% |
| **Gemini 3.1 flash-lite, prompt v2 (2 repeats)** | **20/20** | 100% | 100% | 100% | 100% | 100% | 100% |
| NVIDIA nemotron-3.5-lightning, prompt v2 (1 run) | 7/10 | 100% | 100% | 100% | 80% | 86% | 90% |

How to read this: v1 → v2 on the same model fixed a stitched, non-verbatim quote (q05) and a policy
conflict answered from one side only (q06); see `prompts/CHANGELOG.md` for the real outputs. The
NVIDIA model passes the pipeline checks but is weaker as an answerer: on q05 it called the tool and
still returned no codes, on q06 it cited one policy with a non-verbatim quote, and on q07 its answer
omitted that the condition is past and resolved. Every one of those was visible in the metrics, and
the code guardrails stopped the unsupported content from being presented as verified. Small sample
(10 cases, one run per model on NVIDIA), so treat the percentages as indicative, not statistical.

`pytest` (20 tests) covers refusal-without-LLM, tool use, both repair outcomes, the fabricated
quote, the invented code, the policy conflict, and one regression test per production bug found
while building this (reasoning-model empty output, skipped tool, Gemini thought signatures, tool
suppression under constrained decoding, tolerant JSON parsing, hybrid retrieval).

## 6. Cost, latency, scale
Every call logs tokens and latency (`logs/calls.jsonl`); `src/cost_report.py` projects measured
averages to a daily volume. Measured on the Gemini v2 eval (20 runs): ~1,350 input and ~175 output tokens per query on average
(about 2× input for the tool-using code question, which makes two model round trips), median latency
~3.3 s, max ~13.6 s. For thousands of docs a day:
embed once at ingestion (a cheap batch job), move the index from numpy to FAISS/pgvector past
~100k chunks, run queries through an async worker queue with per-provider rate limiting, and use
batch inference for non-urgent chart review. The full arithmetic is in TASK2_ANSWERS.md.

## 7. Known limitations
- A tiny synthetic corpus; thresholds are tuned to it and would need recalibration.
- The quote check proves a quote *exists* in the chunk, not that it *supports* the claim
  (entailment needs an NLI check or an LLM judge calibrated against coders).
- Conflict detection relies on document metadata (topic, effective date).
- The mock ICD table has 22 codes; no code-set versioning (FY updates) and no HCC mapping.
- Constrained decoding is on (`response_format`), but it fixes the *shape* only: quotes, codes and
  conflicts are still checked in code. Anthropic has no `response_format`, so there the shape relies on
  Pydantic + repair. Gemini ignores the schema if tools are offered on the same turn, so constrained
  turns offer none, which means a second, dependent tool lookup after the first is not possible.
- Weaker models (the NVIDIA nemotron run, 7/10) still pass the pipeline checks but answer worse.

## 8. Productionising inside RAAPID
Constrained/structured output; a versioned ICD-10/HCC code service; a document-ingestion pipeline
with de-identification; a gold set adjudicated by coders, wired into CI (a prompt or model change
can't merge if evals regress); shadow mode next to coders before any workflow integration;
dashboards for refusal rate, citation-failure rate, repair rate, cost and latency.
