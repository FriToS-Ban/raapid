# System prompt changelog

Both prompts receive the same user message (retrieved chunks in `<chunk>` tags, the question,
and the JSON Schema). Only the system prompt changes. Run `make eval-compare` (or
`python -m src.run_evals --provider nvidia --prompt v1 v2`) with a real model to reproduce.

> The offline `mock` provider ignores the system prompt, so v1 vs v2 differences only appear
> with a real provider. **Paste your real observed output into "Observed failure" below
> before you submit.** A failure you actually saw is far more convincing than a predicted one.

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

### Observed failure (fill in after running with a real model)
```
provider/model:     <e.g. nvidia / meta/llama-3.3-70b-instruct>
case:               <e.g. q10_adversarial>
v1 output (excerpt):<paste>
what went wrong:    <one sentence>
v2 output (excerpt):<paste>
v1 score: <x/10>    v2 score: <y/10>
```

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
7. **Defined confidence levels and a review invariant (rule 10).** *Why:* "high/medium/low"
   without definitions is noise, so each level now has a definition.
8. **Strict format (rule 11).** *Why:* this cuts repair-path usage. The real fix is constrained
   decoding (see TASK2_ANSWERS.md, "Debug it").

The prompt is not the only safeguard. Every v2 rule that matters is also enforced in code
(`guardrails.py`), because a prompt is a request, not a guarantee.
