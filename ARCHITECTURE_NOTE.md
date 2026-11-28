# Task 1: Architecture note (Grounded GenAI micro-service)

## 1. Architecture
```
query ─► embed ─► cosine top-k (k=4) + threshold ──(nothing clears)──► REFUSE (no LLM call)
                        │
                        ▼
      system prompt v2 + <chunk id=..> context + JSON Schema
                        │
                        ▼
      LLM (NVIDIA NIM, Llama 3.3 70B) ◄─── tool results ───┐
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
step can be inspected. The provider can be switched: NVIDIA NIM (default, OpenAI-compatible),
Anthropic, OpenAI, or a deterministic offline mock used for tests and CI.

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
| Malformed JSON / bad enum / extra field | Pydantic (`extra="forbid"`) → one repair turn → structured error |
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
`evals/eval_set.yaml`: 10 cases. 6 answerable (one tool-dependent, one conflict, one
"history of" non-codeable), 2 unanswerable (one off-topic, one plausible-but-absent),
1 adversarial, plus refusal checks. Metrics: schema validity, refusal correctness, citation
hit rate, verified grounding, tool use, codes, review flag, knowledge-leak check.

| Run | Passed | Schema | Refusal | Citation hit | Grounded |
|---|---|---|---|---|---|
| mock (offline, pipeline check) | 10/10 | 100% | 100% | 100% | 100% |
| nvidia / llama-3.3-70b, prompt v1 | _fill in_ | | | | |
| nvidia / llama-3.3-70b, prompt v2 | _fill in_ | | | | |

`pytest` (9 tests) covers refusal-without-LLM, tool use, both repair outcomes, the fabricated
quote, the invented code and the policy conflict.

## 6. Cost, latency, scale
Every call logs tokens and latency (`logs/calls.jsonl`); `src/cost_report.py` projects measured
averages to a daily volume. Expect about 1,000–1,500 input tokens per query for a direct answer
and about 2× that for a tool-using answer (two model round trips). For thousands of docs a day:
embed once at ingestion (a cheap batch job), move the index from numpy to FAISS/pgvector past
~100k chunks, run queries through an async worker queue with per-provider rate limiting, and use
batch inference for non-urgent chart review. The full arithmetic is in TASK2_ANSWERS.md.

## 7. Known limitations
- A tiny synthetic corpus; thresholds are tuned to it and would need recalibration.
- The quote check proves a quote *exists* in the chunk, not that it *supports* the claim
  (entailment needs an NLI check or an LLM judge calibrated against coders).
- Conflict detection relies on document metadata (topic, effective date).
- The mock ICD table has 22 codes; no code-set versioning (FY updates) and no HCC mapping.
- Llama 3.3 via the prompt alone still sometimes needs the repair turn; constrained decoding
  would remove that class of failure (see Task 2).

## 8. Productionising inside RAAPID
Constrained/structured output; a versioned ICD-10/HCC code service; a document-ingestion pipeline
with de-identification; a gold set adjudicated by coders, wired into CI (a prompt or model change
can't merge if evals regress); shadow mode next to coders before any workflow integration;
dashboards for refusal rate, citation-failure rate, repair rate, cost and latency.
