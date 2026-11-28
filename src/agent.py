"""The hand-written agent loop.

  query -> retrieve (threshold) --empty--> refuse, no LLM call
                 |
                 v
        LLM call with tools <----------------+
                 | tool_calls?  yes -> run lookup_icd10 (retry/timeout/fallback) -> results
                 | no                                                                    |
                 v                                                                       |
        parse + validate JSON  --fail--> one repair turn --fail--> structured error      |
                 |                                                                        
                 v
        code guardrails (citations, codes, conflicts) -> ServiceResponse
"""
import json
import re
import time

from pydantic import ValidationError

from . import config
from .guardrails import verify
from .llm import get_client
from .logging_utils import log_call
from .prompts import build_user_message, load_system_prompt, output_schema, repair_message
from .retriever import Retriever
from .schema import GroundedAnswer, ServiceResponse, Trace, Verification
from .tools import TOOL_SPEC, TOOLS

_RETRIEVER = None
_CODE_Q = re.compile(r"\b(icd|icd-10|code|codes)\b", re.I)


def needs_tool(query: str) -> bool:
    """Code questions must go through lookup_icd10; we force the call on the first turn instead of
    trusting the prompt (models run without 'thinking' often answer codes from memory)."""
    return bool(_CODE_Q.search(query))


def extract_json(text: str) -> str:
    """Models often wrap JSON in ```fences```, <think> blocks or chatty text. Pull out the object so
    that formatting noise doesn't burn a repair turn; real schema errors still fail validation."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    i, j = t.find("{"), t.rfind("}")
    return t[i:j + 1] if i != -1 and j > i else t


def get_retriever() -> Retriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = Retriever()
    return _RETRIEVER


def answer(query: str, provider: str = None, model: str = None, prompt_version: str = "v2",
           retriever: Retriever = None) -> ServiceResponse:
    retriever = retriever or get_retriever()
    t_start = time.time()
    v, trace = Verification(), Trace()

    # ---- 1. Retrieval with a similarity threshold
    hits = retriever.search(query)
    trace.retrieved_chunks = [{"chunk_id": c.chunk_id, "score": round(s, 3)} for c, s in hits]
    if not hits:
        v.guardrail_actions.append("empty_retrieval -> refused without calling the LLM")
        trace.latency_ms = int((time.time() - t_start) * 1000)
        return ServiceResponse(status="refused", verification=v, trace=trace, result=GroundedAnswer(
            answer="I can't answer this: no document in the corpus is relevant to the question.",
            citations=[], icd10_codes=[], confidence="low",
            missing_information=["No chunk matched the query above the similarity threshold "
                                 f"({retriever.threshold})."],
            needs_human_review=True))

    # ---- 2. Agent loop with native tool calling
    client = get_client(provider, model)
    conv = client.new_conversation(load_system_prompt(prompt_version), build_user_message(query, hits))
    allowed_codes, tool_results_status = {}, []

    def call_llm(force_tool=False):
        # Constrain only turns that produce the final answer: a schema on the forced-tool turn
        # could suppress the tool call itself.
        r = client.generate(conv, [TOOL_SPEC], force_tool=force_tool,
                            json_schema=None if force_tool else output_schema())
        trace.constrained_calls += int(not force_tool and config.CONSTRAINED_DECODING)
        trace.llm_calls += 1
        trace.input_tokens += r.input_tokens
        trace.output_tokens += r.output_tokens
        log_call(provider or config.PROVIDER, client.model, prompt_version, r)
        return r

    final_text, was_truncated = None, False
    for turn in range(config.MAX_AGENT_TURNS):
        r = call_llm(force_tool=(turn == 0 and needs_tool(query)))
        if not r.tool_calls:
            final_text = r.text
            was_truncated = r.truncated
            if r.truncated:  # partial JSON: say so explicitly instead of a confusing parse error
                v.guardrail_actions.append("output truncated at max_tokens")
            break
        results = []
        for tc in r.tool_calls:
            fn = TOOLS.get(tc.name)
            res = fn(**tc.args) if fn else {"status": "error", "message": f"unknown tool {tc.name}"}
            tool_results_status.append(res["status"])
            for item in res.get("results", []):
                allowed_codes[item["code"]] = item["description"]
            trace.tool_calls.append({"name": tc.name, "args": tc.args, "status": res["status"],
                                     "attempts": res.get("attempts"),
                                     "codes": [i["code"] for i in res.get("results", [])]})
            results.append((tc.id, res))
        client.add_tool_results(conv, results)
    if tool_results_status:
        v.tool_status = "ok" if all(s == "ok" for s in tool_results_status) else "failed_fallback"
    if final_text is None:
        trace.latency_ms = int((time.time() - t_start) * 1000)
        return ServiceResponse(status="error", error="agent exceeded max turns without a final answer",
                               verification=v, trace=trace)

    # ---- 3. Parse + validate, with exactly one repair attempt
    result, last_error = None, None
    for attempt in range(2):
        try:
            result = GroundedAnswer.model_validate_json(extract_json(final_text))
            break
        except ValidationError as e:
            last_error = str(e)
        if attempt == 0:
            v.repair_attempts += 1
            v.guardrail_actions.append("output failed validation -> repair turn sent")
            client.add_user(conv, repair_message(last_error, empty=not (final_text or "").strip(),
                                                 truncated=was_truncated))
            r = call_llm()
            final_text, was_truncated = r.text, r.truncated
    if result is None:
        trace.latency_ms = int((time.time() - t_start) * 1000)
        v.guardrail_actions.append("repair failed -> structured error returned")
        return ServiceResponse(status="error", verification=v, trace=trace,
                               error=f"Model output failed schema validation after 1 repair: {last_error[:500]}")

    # ---- 4. Code-level guardrails
    result = verify(result, hits, retriever.by_id, allowed_codes, v.tool_status, v)
    status = "refused" if not result.citations and result.confidence == "low" else "ok"
    trace.latency_ms = int((time.time() - t_start) * 1000)
    return ServiceResponse(status=status, result=result, verification=v, trace=trace)
