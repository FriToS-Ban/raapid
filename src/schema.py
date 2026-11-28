"""The output contract. Every response the service returns is one of these Pydantic models."""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Redundant with chunk_id ("note_001::c3"): optional so the model can't get it wrong;
    # guardrails.verify fills it from the chunk and still flags a wrong value if one is given.
    doc_id: Optional[str] = Field(default=None, description="Document id, e.g. note_001 (optional)")
    chunk_id: str = Field(description="Chunk id exactly as shown in the context, e.g. note_001::c3")
    quote: str = Field(min_length=3, description="Verbatim span copied from that chunk")


class ICD10Code(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    description: str


class GroundedAnswer(BaseModel):
    # Schema the LLM must return. extra="forbid": unexpected fields fail validation.
    model_config = ConfigDict(extra="forbid")
    answer: str
    citations: List[Citation]
    icd10_codes: List[ICD10Code] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    missing_information: List[str] = Field(default_factory=list)
    needs_human_review: bool


class Verification(BaseModel):
    """Checks done in code AFTER generation. These never trust the model's self-report."""
    citations_checked: int = 0
    citations_failed: List[str] = Field(default_factory=list)
    unverified_codes_removed: List[str] = Field(default_factory=list)
    conflicts_detected: List[str] = Field(default_factory=list)
    tool_status: str = "not_called"   # not_called | ok | failed_fallback
    repair_attempts: int = 0
    guardrail_actions: List[str] = Field(default_factory=list)


class Trace(BaseModel):
    llm_calls: int = 0
    constrained_calls: int = 0   # calls sent with response_format (constrained decoding)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    retrieved_chunks: List[dict] = Field(default_factory=list)
    tool_calls: List[dict] = Field(default_factory=list)


class ServiceResponse(BaseModel):
    status: Literal["ok", "refused", "error"]
    result: Optional[GroundedAnswer] = None
    error: Optional[str] = None
    verification: Verification = Field(default_factory=Verification)
    trace: Trace = Field(default_factory=Trace)
