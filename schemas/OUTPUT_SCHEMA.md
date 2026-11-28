# Output schema

Every call to the service (`python -m src.cli`, `POST /query`) returns one `ServiceResponse`.
The machine-readable versions are generated from `src/schema.py`:

- `service_response.schema.json`: what the service returns (envelope)
- `grounded_answer.schema.json`: what the LLM must produce (the `result` part)
- `example_response.json`: a real response (Gemini v2, eval case `q05`)

## ServiceResponse (envelope)

| Field | Type | Meaning |
|---|---|---|
| `status` | `"ok"` \| `"refused"` \| `"error"` | `refused` = nothing in the corpus supports an answer; `error` = model output unusable after one repair |
| `result` | GroundedAnswer \| null | Present for `ok` and `refused`; `null` for `error` |
| `error` | string \| null | Reason, only when `status="error"` |
| `verification` | Verification | Checks done in code after generation |
| `trace` | Trace | Tokens, latency, retrieved chunks, tool calls |

## GroundedAnswer (`result`)

| Field | Type | Notes |
|---|---|---|
| `answer` | string | Answer, grounded in the retrieved chunks only |
| `citations` | Citation[] | `[]` only for refusals |
| `icd10_codes` | ICD10Code[] | Only codes returned by `lookup_icd10` in this run; may be empty |
| `confidence` | `"high"` \| `"medium"` \| `"low"` | Lowercase. Code checks can lower it, never raise it |
| `missing_information` | string[] | What was missing or conflicting |
| `needs_human_review` | boolean | Always `true` if confidence is not `high` or any code is suggested |

`Citation`: `chunk_id` (e.g. `policy_002::c1`, required), `quote` (verbatim from that chunk, min 3 chars, required),
`doc_id` (optional, filled from the chunk if omitted; a wrong value is flagged).
`ICD10Code`: `code`, `description` (both required; the description is replaced with the tool's canonical text).

All models use `extra="forbid"`: unknown fields fail validation.

## Verification

| Field | Type | Meaning |
|---|---|---|
| `citations_checked` | int | Number of quotes checked against their chunks |
| `citations_failed` | string[] | `"<chunk_id>: <reason>"` for each quote not found verbatim |
| `unverified_codes_removed` | string[] | Codes the model wrote that the tool never returned |
| `conflicts_detected` | string[] | Same-topic policies with different effective dates |
| `tool_status` | `"not_called"` \| `"ok"` \| `"failed_fallback"` | ICD-10 lookup outcome |
| `repair_attempts` | int | 0 or 1 |
| `guardrail_actions` | string[] | Human-readable log of every guardrail that fired |

## Trace

`llm_calls`, `constrained_calls` (calls sent with the schema as `response_format`), `input_tokens`, `output_tokens`, `latency_ms` (ints), `retrieved_chunks` (`{chunk_id, score}[]`),
`tool_calls` (`{name, args, status, attempts, codes}[]`).

## Minimal example

```json
{
  "status": "ok",
  "result": {
    "answer": "...",
    "citations": [{"doc_id": "policy_002", "chunk_id": "policy_002::c2", "quote": "For CKD stage 3a assign N18.31."}],
    "icd10_codes": [{"code": "N18.31", "description": "Chronic kidney disease, stage 3a"}],
    "confidence": "medium",
    "missing_information": [],
    "needs_human_review": true
  },
  "error": null,
  "verification": {"citations_checked": 1, "citations_failed": [], "unverified_codes_removed": [],
                   "conflicts_detected": [], "tool_status": "ok", "repair_attempts": 0, "guardrail_actions": []},
  "trace": {"llm_calls": 2, "input_tokens": 3488, "output_tokens": 267, "latency_ms": 3395,
            "retrieved_chunks": [], "tool_calls": []}
}
```

Regenerate the JSON files after any change to `src/schema.py`:
`python -c "import json; from src.schema import *; json.dump(ServiceResponse.model_json_schema(), open('schemas/service_response.schema.json','w'), indent=2); json.dump(GroundedAnswer.model_json_schema(), open('schemas/grounded_answer.schema.json','w'), indent=2)"`
