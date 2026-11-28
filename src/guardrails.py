"""Post-generation checks done in code. The model's self-reported confidence is never trusted
on its own: these checks can only lower confidence or raise needs_human_review, never the reverse."""
import re
from typing import Dict, List

from .schema import GroundedAnswer, Verification

POLICY_TYPES = {"coding_guideline", "payer_policy"}


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().strip('"\'.,;: ')


def verify(result: GroundedAnswer, hits, by_id: Dict, allowed_codes: Dict[str, str],
           tool_status: str, v: Verification) -> GroundedAnswer:
    retrieved_ids = {c.chunk_id for c, _ in hits}
    downgrade = False

    # 1. Citation grounding: every quote must literally appear in the chunk it cites.
    for cit in result.citations:
        v.citations_checked += 1
        chunk = by_id.get(cit.chunk_id)
        if chunk is not None and cit.doc_id is None:
            cit.doc_id = chunk.doc_id  # derivable from chunk_id
        reason = None
        if chunk is None:
            reason = "unknown chunk_id"
        elif cit.chunk_id not in retrieved_ids:
            reason = "chunk was not in the retrieved context"
        elif chunk.doc_id != cit.doc_id:
            reason = f"doc_id mismatch (chunk belongs to {chunk.doc_id})"
        elif _norm(cit.quote) not in _norm(chunk.text):
            reason = "quote not found verbatim in chunk"
        if reason:
            v.citations_failed.append(f"{cit.chunk_id}: {reason}")
            downgrade = True
    if v.citations_failed:
        v.guardrail_actions.append("citation_check_failed -> confidence=low, human review")

    # 2. Codes must come from a successful tool result in THIS run.
    kept = []
    for code in result.icd10_codes:
        if tool_status == "ok" and code.code in allowed_codes:
            code.description = allowed_codes[code.code]  # canonical description from the tool
            kept.append(code)
        else:
            v.unverified_codes_removed.append(code.code)
    if v.unverified_codes_removed:
        result.icd10_codes = kept
        v.guardrail_actions.append("removed codes not returned by lookup_icd10")
        result.missing_information.append("Some suggested codes could not be verified and were removed.")
        downgrade = True
    if tool_status == "failed_fallback":
        result.icd10_codes = []
        if "ICD-10 code verification unavailable" not in result.missing_information:
            result.missing_information.append("ICD-10 code verification unavailable")
        downgrade = True

    # 3. Conflicting policies on the same topic in the retrieved context.
    by_topic: Dict[str, List] = {}
    for c, _ in hits:
        if c.metadata.get("doc_type") in POLICY_TYPES:
            by_topic.setdefault(c.metadata.get("topic"), {})[c.doc_id] = c.metadata.get("effective_date")
    for topic, docs in by_topic.items():
        if len(docs) > 1:
            desc = ", ".join(f"{d} (effective {e})" for d, e in sorted(docs.items(), key=lambda x: str(x[1]), reverse=True))
            v.conflicts_detected.append(f"{topic}: {desc}")
    if v.conflicts_detected:
        result.missing_information.append(
            "Retrieved policies on the same topic may conflict: " + "; ".join(v.conflicts_detected)
            + ". Confirm which policy is in force before coding.")
        result.needs_human_review = True
        if result.confidence == "high":
            result.confidence = "medium"
        v.guardrail_actions.append("policy conflict -> human review")

    # 4. A substantive answer with no citations is ungrounded.
    if not result.citations and result.confidence != "low":
        v.guardrail_actions.append("answer had no citations -> confidence=low")
        downgrade = True

    if downgrade:
        result.confidence = "low"
    # Invariant: anything not high-confidence, or any suggested code, goes to a human.
    if result.confidence != "high" or result.icd10_codes:
        result.needs_human_review = True
    return result
