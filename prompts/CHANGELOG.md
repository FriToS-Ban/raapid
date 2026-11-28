# System prompt changelog

Both prompts receive the same user message (retrieved chunks in `<chunk>` tags, the question,
and the JSON Schema). Only the system prompt changes. Run `make eval-compare` (or
`python -m src.run_evals --provider nvidia --prompt v1 v2`) with a real model to reproduce.

> The offline `mock` provider ignores the system prompt, so v1 vs v2 differences only appear
> with a real provider. The numbers below are from real runs on Gemini (see "Observed failure").

## v1 (`system_v1.md`): minimal
"Use the context... return JSON with these fields."

### What v1 leaves open (design review)
| Gap in v1 | Likely failure | Eval case that catches it |
|---|---|---|
| No rule against general knowledge | Answers "typical A1C target is <7%" on the adversarial query | q10_adversarial (forbidden text, refusal) |
| No refusal format | Guesses a Medicare Advantage rate or says "I don't know" with high confidence | q08 (refusal) |
| No verbatim-quote rule | Paraphrased quotes -> code-level citation check fails | `grounded` metric |
| "you can use the tool" | Writes ICD-10 codes from memory, skips the tool | q05 (tool_called), unverified_codes_removed |
| No MEAT/history rule | Suggests F32.9 for "history of depression, resolved" | q07 (codes_exclude) |
| No conflict rule | Silently picks one diabetes/CKD policy | q06 (review flag) |
| No format rule | ```json fences, "High" instead of "high" -> repair path | verification.repair_attempts |

### Observed failure (real run: Gemini `gemini-3.1-flash-lite`, 10 cases x 2 repeats)
```
case:     q05_tool_codes_ckd ("Which ICD-10 codes apply to the type 2 diabetes with CKD stage 3a ...")
v1 cite:  note_001::c5  "Type 2 diabetes mellitus with diabetic chronic kidney disease. ... Chronic
          kidney disease stage 3a, attributed to diabetic nephropathy."
went wrong: v1 has no verbatim-quote rule, so the model stitched two sentences together with " ... ".
          That string is not in the chunk, so guardrails.verify failed the citation, set
          confidence=low and forced human review. Failed in 2/2 repeats.
v2 cite:  two separate quotes, each copied exactly: "Type 2 diabetes mellitus with diabetic chronic
          kidney disease." and "Chronic kidney disease stage 3a, attributed to diabetic nephropathy."
          Passed 2/2, codes E11.22 + N18.31, confidence=medium (policy conflict still flagged).
also:     q06_conflict, v1 repeat 2 cited only policy_002 (silently picked one policy); v2 cites
          both policy_002 and policy_004 in 2/2 repeats.
v1 score: 17/20 runs (85%)     v2 score: 20/20 runs (100%, every case 2/2)
```
Caveats, so the comparison is read fairly: one model, 10 cases, 2 repeats each. v2 also contains
rule 8 (cite the chart-note chunk for every coded condition), which I added after seeing models
cite only policy chunks for q05; v1 has no such rule, so part of the gap is that rule. The code
guardrails are identical for both prompts, so v1's failures were *caught*, not shipped.

## v2 (`system_v2.md`): what changed and why
1. **Grounding rules 1-2.** Answer only from `<chunk>` text, even when the user asks otherwise.
   *Why:* this targets the parametric-knowledge leak directly.
2. **Verbatim quotes, max 30 words, exact chunk_id (rule 3).** *Why:* this lets
   `guardrails.verify` check every quote in code with a substring match.
3. **An explicit refusal shape (rule 4).** *Why:* a refusal stays valid JSON that a reviewer
   queue can route, instead of free text.
4. **Prompt-injection clause (rule 5).** *Why:* chart text and user questions are untrusted.
5. **Tool-only codes plus a MEAT/history rule (rules 6-8).** *Why:* codes from memory can be
   wrong or outdated. "History of" conditions are not codeable under policy_001.
6. **A conflict rule (rule 9).** *Why:* policy_002 and policy_004 disagree on purpose. The model
   must surface both, and `guardrails.py` also detects the conflict from metadata in case it doesn't.
7. **Chart evidence for every code (rule 8).** *Why:* a policy chunk explains how to code a
   condition but never proves this patient has it; q05 showed models citing only the policy.
8. **Defined confidence levels and a review invariant (rule 10).** *Why:* "high/medium/low"
   without definitions is noise, so each level now has a definition.
9. **Strict format (rule 12).** *Why:* this cuts repair-path usage. The real fix is constrained
   decoding (see TASK2_ANSWERS.md, "Debug it").

The prompt is not the only safeguard. Every v2 rule that matters is also enforced in code
(`guardrails.py`), because a prompt is a request, not a guarantee.
