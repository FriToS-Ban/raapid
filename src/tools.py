"""Mock ICD-10-CM lookup tool, exposed to the model through native function calling.

Failure mode #2 lives here: the 'remote' lookup can time out. We retry with backoff, and if
all attempts fail we return a structured fallback, so the agent knows codes are unverified and
forces human review instead of letting the model invent codes."""
import concurrent.futures as cf
import os
import random
import re
import time

from . import config

# A small, real-world-accurate slice of ICD-10-CM (descriptions shortened).
ICD10_DB = {
    "E11.9": "Type 2 diabetes mellitus without complications",
    "E11.22": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
    "E11.65": "Type 2 diabetes mellitus with hyperglycemia",
    "E11.40": "Type 2 diabetes mellitus with diabetic neuropathy, unspecified",
    "Z79.84": "Long term (current) use of oral hypoglycemic drugs",
    "Z79.4": "Long term (current) use of insulin",
    "N18.30": "Chronic kidney disease, stage 3 unspecified",
    "N18.31": "Chronic kidney disease, stage 3a",
    "N18.32": "Chronic kidney disease, stage 3b",
    "N18.4": "Chronic kidney disease, stage 4 (severe)",
    "I10": "Essential (primary) hypertension",
    "I12.9": "Hypertensive chronic kidney disease with stage 1-4 or unspecified chronic kidney disease",
    "I50.22": "Chronic systolic (congestive) heart failure",
    "I50.32": "Chronic diastolic (congestive) heart failure",
    "I11.0": "Hypertensive heart disease with heart failure",
    "J44.9": "Chronic obstructive pulmonary disease, unspecified",
    "J44.1": "Chronic obstructive pulmonary disease with (acute) exacerbation",
    "E66.01": "Morbid (severe) obesity due to excess calories",
    "Z68.41": "Body mass index [BMI] 40.0-44.9, adult",
    "F33.1": "Major depressive disorder, recurrent, moderate",
    "F32.9": "Major depressive disorder, single episode, unspecified",
    "E78.5": "Hyperlipidemia, unspecified",
}

TOOL_SPEC = {
    "name": "lookup_icd10",
    "description": (
        "Look up ICD-10-CM codes in the organisation's code table. Pass either an exact code "
        "(e.g. 'E11.22') or a short clinical description (e.g. 'chronic kidney disease stage 3a'). "
        "Returns up to 5 matching codes with official descriptions. You MUST use this tool for "
        "every ICD-10 code you output; never output a code that this tool did not return."
    ),
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Code or clinical description"}},
        "required": ["query"],
    },
}

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"with", "and", "the", "of", "due", "to", "unspecified", "type"}


def _search(query: str):
    q = query.strip().upper()
    if q in ICD10_DB:
        return [{"code": q, "description": ICD10_DB[q]}]
    qwords = set(_WORD.findall(query.lower())) - _STOP
    scored = []
    for code, desc in ICD10_DB.items():
        dwords = set(_WORD.findall(desc.lower())) - _STOP
        overlap = len(qwords & dwords)
        if overlap:
            scored.append((overlap / (len(dwords) ** 0.5), code, desc))
    scored.sort(reverse=True)
    return [{"code": c, "description": d} for _, c, d in scored[:5]]


def _remote_call(query: str, simulate: str):
    """Pretend this is a network service. `simulate` lets the demo force failures."""
    if simulate == "timeout" or (simulate == "flaky" and random.random() < 0.5):
        time.sleep(config.TOOL_TIMEOUT_S + 1)
    else:
        time.sleep(0.02)
    return _search(query)


_POOL = cf.ThreadPoolExecutor(max_workers=4)


def lookup_icd10(query: str, simulate: str = None) -> dict:
    simulate = simulate or os.getenv("SIMULATE_TOOL_FAILURE", "")
    attempts = []
    for attempt in range(1, config.TOOL_MAX_RETRIES + 2):
        fut = _POOL.submit(_remote_call, query, simulate)
        try:
            results = fut.result(timeout=config.TOOL_TIMEOUT_S)
            return {"status": "ok", "query": query, "results": results, "attempts": attempt}
        except cf.TimeoutError:
            attempts.append(f"attempt {attempt}: timeout after {config.TOOL_TIMEOUT_S}s")
            time.sleep(0.2 * 2 ** (attempt - 1))  # exponential backoff
    return {
        "status": "unavailable",
        "query": query,
        "results": [],
        "attempts": len(attempts),
        "message": "ICD-10 lookup service unavailable. Do not output any ICD-10 codes; list "
                   "'ICD-10 code verification unavailable' under missing_information.",
    }


TOOLS = {"lookup_icd10": lookup_icd10}
