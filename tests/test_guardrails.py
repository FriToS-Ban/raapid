"""Unit tests for the parts that must never regress: chunking, refusal, repair, citation check."""
import os

import pytest

os.environ.setdefault("EMBEDDER", "tfidf")
os.environ["LLM_PROVIDER"] = "mock"  # tests never hit the network

from src import config  # noqa: E402
from src.agent import answer, get_retriever  # noqa: E402
from src.chunking import load_corpus  # noqa: E402

CODE_Q = "Which ICD-10 codes apply to the type 2 diabetes with chronic kidney disease stage 3a in the follow-up note?"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("MOCK_FAULT", raising=False)
    monkeypatch.delenv("SIMULATE_TOOL_FAILURE", raising=False)


def test_chunks_respect_sections_and_size():
    chunks = load_corpus()
    assert all(c.chunk_id.startswith(c.doc_id + "::") for c in chunks)
    assert all(len(c.text.split()) * 1.3 <= config.CHUNK_MAX_TOKENS + 60 for c in chunks)
    assert any(c.section == "Assessment/Plan" for c in chunks)


def test_empty_retrieval_refuses_without_llm():
    r = answer("What is the capital of France?", provider="mock")
    assert r.status == "refused" and r.trace.llm_calls == 0
    assert r.result.needs_human_review and r.result.confidence == "low"


def test_tool_is_called_and_codes_verified():
    r = answer(CODE_Q, provider="mock")
    assert r.trace.tool_calls and r.verification.tool_status == "ok"
    assert {"E11.22", "N18.31"} <= {c.code for c in r.result.icd10_codes}
    assert r.result.needs_human_review  # any suggested code goes to a coder


@pytest.mark.parametrize("fault", ["fenced_json", "bad_enum"])
def test_repair_path_recovers(monkeypatch, fault):
    monkeypatch.setenv("MOCK_FAULT", fault)
    r = answer(CODE_Q, provider="mock")
    assert r.status == "ok" and r.verification.repair_attempts == 1


def test_repair_failure_returns_structured_error(monkeypatch):
    monkeypatch.setenv("MOCK_FAULT", "always_bad")
    r = answer(CODE_Q, provider="mock")
    assert r.status == "error" and r.result is None and "validation" in r.error


def test_fabricated_quote_is_caught(monkeypatch):
    monkeypatch.setenv("MOCK_FAULT", "bad_quote")
    r = answer(CODE_Q, provider="mock")
    assert r.verification.citations_failed
    assert r.result.confidence == "low" and r.result.needs_human_review


def test_invented_code_is_removed(monkeypatch):
    monkeypatch.setenv("MOCK_FAULT", "invent_code")
    r = answer(CODE_Q, provider="mock")
    assert "E11.29" in r.verification.unverified_codes_removed
    assert "E11.29" not in {c.code for c in r.result.icd10_codes}


def test_policy_conflict_flagged():
    r = answer("Does the provider need to explicitly link diabetes and chronic kidney disease before E11.22 can be used?", provider="mock")
    assert r.verification.conflicts_detected and r.result.needs_human_review
