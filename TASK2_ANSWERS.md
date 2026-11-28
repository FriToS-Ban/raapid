# Task 2: Written answers

## 1. Debug it
**The bug (it happened in this build, against the live API).** Running the first demo query on
`nvidia/nemotron-3.5-lightning` returned `status: error` with
`Invalid JSON: EOF while parsing a value ... input_value=''`. The model is a *reasoning* model:
its hidden thinking (`reasoning_content`) counts against `max_tokens`. With `MAX_OUTPUT_TOKENS=1024`
it spent the whole budget thinking and returned `content=""` with `finish_reason=length`. The repair
turn then failed the same way, because it asked for the same output under the same cap. Related
variants of the same family: a partial JSON payload when generation is cut off mid-object, fenced
JSON (` ```json `), and an unexpected field, which `extra="forbid"` rejects.

**Detection.** The error text alone points at the wrong layer (parsing), so the useful signals
are the ones recorded around it: `finish_reason == "length"` is logged as `output truncated at
max_tokens`, per-call output tokens sit at exactly the cap (calls 3 and 4 were 1024 and 1024 with
`text_len=0`), and `repair_attempts` shows the repair was used. A dashboard alert on "empty or
truncated completions" and on repair rate catches it in production. I reproduced it by logging
tokens and text length per call, then tested one hypothesis at a time: raising the cap to 4096
helped but call 3 still ran out, which proved the reasoning is unbounded and a bigger cap only
postpones the failure. A direct probe showed `chat_template_kwargs: {enable_thinking: false}` cuts
a trivial request from ~530 tokens to 10.

**Immediate fix.** Switch thinking off for this model (opt-in with `NVIDIA_ENABLE_THINKING=1`),
plus a repair message that says "your reply was empty / cut off, answer with only the short JSON"
instead of a pydantic error the model can't act on. A regression test pins the setting.

**Underlying design flaw.** The output contract was only *requested* in the prompt and checked
afterwards, and the code treated "empty text" and "malformed text" as the same failure. Fixes
in the build: (1) **constrained decoding**: the JSON Schema is sent as `response_format` on every
turn that produces the final answer, so the shape is enforced at decode time (verified live on
Gemini and NIM; skipped on the forced-tool turn so a schema can't suppress the tool call, and the
client retries once without it if a provider rejects it); (2) tolerant extraction of the JSON object
(fences, `<think>` blocks, chatty text) so formatting noise doesn't burn a repair turn; (3) Pydantic
validation and one repair turn stay as defence in depth, since constrained decoding fixes the
shape but not the content (quotes and codes are still verified in code).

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
The build itself was measured on Google Gemini 3.1 flash-lite and NVIDIA NIM hosted endpoints, which are
meant for prototyping. **Measured here** (Gemini v2 eval, 20 runs): ~1,350 input / ~175 output tokens per
query on average, median latency ~3.3 s, max ~13.6 s; the 2,000-token chart workflow below is a larger
planning case. In production, an open model on NIM would usually be **self-hosted**: cost is then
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
