# Task 2: Written answers

## 1. Debug it
**Bug (seen in this build's repair path):** the model returns
```json
{"answer": "...", "confidence": "High", ...}
```
wrapped in markdown fences, with `"High"` instead of `"high"`. `GroundedAnswer.model_validate_json`
fails twice: the fences aren't JSON, and the enum is case-sensitive. A related variant is a
**partial JSON payload** when generation hits `max_tokens` (the closing `}` and half of
`citations` are missing). A third is an **unexpected field** (e.g. `"reasoning": ...`), which
`extra="forbid"` rejects.

**Detection:** strict Pydantic validation on every response; `verification.repair_attempts`
and `guardrail_actions` record each repair; `finish_reason == "length"` is recorded as
`output truncated at max_tokens`; the repair-rate and structured-error rate go on a dashboard
with an alert threshold. Eval cases check schema validity on every prompt/model change.

**Immediate fix:** one repair turn that sends the exact validation error back. In this build,
`fenced_json` and `bad_enum` recover on the repair turn, and `always_bad` returns a structured
`status: error` instead of crashing or passing through junk. For truncation: raise the output
cap and cap quote length (v2 rule 3, max 30 words).

**Underlying design flaw:** the output format is enforced by *asking* in the prompt, then
validating afterwards. The fix is to make invalid output impossible or rare at decode time:
use the provider's structured-output / JSON-schema mode or a forced "submit_answer" tool whose
input schema is the Pydantic schema (NIM also supports guided JSON decoding). Keep the
Pydantic validation and the repair turn as defence in depth, since constrained decoding fixes
the shape but not the content.

## 2. RAG vs long-context vs fine-tuning (HCC risk adjustment)
- **RAG: the default.** HCC coding has to point at evidence in a specific encounter, and
  retrieved chunks give auditable, verifiable citations (our quote check depends on them).
  Guidelines and payer policies change every year; with RAG you update the index, not the
  weights. Cost grows with retrieved context, not chart length.
- **Long context: for whole-chart reasoning at low volume.** It fits when the MEAT evidence
  is spread across a long chart, or for a second-pass verification of a candidate code.
  The trade-offs are cost per chart, "lost in the middle" recall, and harder citation. Price
  tiers can also jump with prompt length: Claude Haiku 5.5 charges $0.10/$0.50 per million
  input/output tokens up to 100K tokens and $0.50/$2.50 above that, so chunking long charts
  below the threshold matters.
- **Fine-tuning: later, for behaviour, never as the knowledge source.** It's useful once there
  are thousands of coder-labelled examples, to teach output format, coding style, or a small
  fast classifier/extractor for candidate generation. Guidelines baked into weights go stale
  and can't be cited.
- **What changes the call:** higher volume → RAG with a small model plus batch inference,
  possibly a fine-tuned small extractor in front. Higher accuracy requirements → hybrid:
  RAG for candidates, a long-context verification pass on the shortlisted evidence, coder
  review. More labelled data → fine-tune the extractor, keep RAG for policy and evidence.

## 3. Cost and latency estimate
**Workflow:** 50,000 chart summaries/month, ~2,000 tokens of chart context each, one LLM call
plus one tool call per document. With native tool calling, one tool call means **two model
round trips** (call → tool result → final answer).

**Per-document tokens (assumptions stated):**
| | Input | Output |
|---|---|---|
| Call 1: system prompt + schema + tool def (~800) + context (2,000) + question (50) | 2,850 | 50 (tool call) |
| Call 2: call 1 prefix + tool call + tool result (~150) | 3,050 | 400 (JSON answer) |
| **Total per document** | **5,900** | **450** |

**Monthly:** 50,000 × 5,900 = **295M input tokens**; 50,000 × 450 = **22.5M output tokens**.

| Model tier (published USD per 1M tokens, in/out) | Input cost | Output cost | Monthly | With Batch (−50%) |
|---|---|---|---|---|
| Claude Haiku 5.5 ($0.10 / $0.50) | 295 × 0.10 = $29.50 | 22.5 × 0.50 = $11.25 | **$40.75** | $20.38 |
| Claude Sonnet 5.5 ($2 / $10) | 295 × 2 = $590 | 22.5 × 10 = $225 | **$815** | $407.50 |

Prices are from Anthropic's pricing page as of Nov 2026, so re-check them before submitting.
The build itself runs on NVIDIA NIM's hosted endpoint (Llama 3.3 70B), which is meant for
prototyping. In production, Llama on NIM would usually be **self-hosted**: cost is then
GPU-hours rather than tokens, and becomes cheaper than per-token pricing only at sustained
high utilisation.

**Latency:** two sequential round trips, roughly 1–4 s each for a small/mid model with ~3K
input and ~400 output tokens, so ~3–8 s per document interactively (measure it: `cost_report.py`
prints p50/max from the logged calls). 50k docs/month is ~1,700/day, which is tiny for an async
worker pool. Latency per document doesn't matter much because chart review isn't real-time.

**Highest-leverage change: run it as a batch job.** Chart review is asynchronous, so Batch
APIs (Haiku 5.5's batch rate is $0.05 in / $0.25 out) cut **~50% off every token** with no
change to the model, prompt or accuracy; the cost is hours of turnaround instead of seconds.
Runners-up: (a) **prompt caching** of the static prefix (system prompt, schema, tool spec)
and of call 1's prefix reused by call 2; (b) **remove the second round trip** by running the
ICD lookup deterministically on extracted candidate terms, which cuts input tokens by ~48%,
at the cost of less flexible tool use. Downgrading the model tier saves more in dollars,
but it's an accuracy decision that must go through the eval set, not a free cut.

## 4. Failure-mode audit (Task 1 architecture)
Architecture: threshold retrieval → hand-written tool-calling loop → Pydantic validation +
one repair → code guardrails → reviewer flags (see ARCHITECTURE_NOTE.md §1).

| # | Failure mode | Realistic trigger | Engineering control |
|---|---|---|---|
| 1 | **Ungrounded answer or fabricated citation** | Model fills a gap from general knowledge, or paraphrases a quote | Similarity-threshold refusal before the LLM; v2 grounding rules; **in-code quote-in-chunk verification** that forces `confidence=low` + human review; adversarial eval case |
| 2 | **Wrong or invented codes / tool outage** | Model writes a plausible code from memory (e.g. E11.29); code service times out | Codes accepted only if `lookup_icd10` returned them in this run; timeout + retry with backoff + "unavailable" fallback that strips codes and flags review |
| 3 | **Conflicting or superseded policy** | Legacy 2019 bulletin (policy_004) contradicts the current guideline (policy_002) | Metadata-based conflict detection, confidence capped, **human checkpoint**; in production, policy versioning with an explicit "superseded_by" field |
| 4 | **Rate limits and malformed output under load** | 429s during a batch; fenced JSON | Exponential backoff, a queue with per-provider concurrency limits; constrained decoding + repair turn |

## 5. Evaluation approach for suggested HCC codes
- **Gold set adjudicated by coders:** a stratified sample of real (de-identified) charts, each
  coded independently by two certified coders, with disagreements adjudicated. Measure **inter-rater
  agreement (Cohen's kappa)** first. That's the ceiling, and the model shouldn't be judged
  against a stricter standard than humans meet.
- **Per-HCC precision and recall**, not one overall accuracy. In risk adjustment, false positives
  are the compliance risk (unsupported codes found in audits) and false negatives are missed
  revenue, so report both and weight precision higher.
- **"Evidence-supported" judgments instead of exact match:** for each suggested code, the
  reviewer answers (a) is the condition present and current, (b) does the cited span support it
  (MEAT), (c) is the code at the right specificity. Partial credit for a correct condition at the
  wrong specificity.
- **Hallucination rate,** defined concretely: share of suggested codes or claims with no
  supporting evidence in the chart. Partly automated (quote-in-chunk check, tool-only codes), plus
  an LLM-as-judge for entailment that's **calibrated against coder labels** before it's trusted,
  plus random human audit samples.
- **Ongoing:** shadow mode against production coders, drift monitoring when guidelines or the
  model change, and every eval wired into CI so a regression blocks a release.

## 6. Deployment call
**Not as-is.** It works on synthetic data, but it isn't ready for real users or PHI.

**If RAAPID needed it tomorrow (internal pilot, synthetic or de-identified data only):**
- **Hosting:** a Docker container on the company cloud inside a private VPC (ECS/Kubernetes),
  FastAPI behind an internal load balancer. Model: a self-hosted NIM in the same VPC, or a
  vendor endpoint covered by a BAA. Secrets in a secrets manager, never in `.env` files.
- **Access control:** SSO (company IdP) with RBAC: coders can query, admins can change config.
  No public endpoint.
- **Monitoring/logging:** the existing structured per-call logs (tokens, latency, no text),
  plus request IDs, refusal rate, citation-failure rate, repair rate, tool-failure rate and
  cost per day, with alerts on spikes. A separate audit log of who queried what (IDs only).
- **Rollback:** pinned model ID, versioned prompts in git, immutable image tags; blue/green or a
  feature flag so we can roll back to the previous image + prompt in one step; evals run in CI
  as a release gate.

**Needed before real data or real users:** a BAA (or self-hosting), a PHI de-identification
pipeline, audit logging without raw PHI, a pen-test/security review, a larger coder-adjudicated
gold set with agreed accuracy thresholds, constrained decoding, a versioned code service, and
**shadow mode with mandatory coder review** before any suggestion enters a workflow. The system
should assist coders, never submit codes.
