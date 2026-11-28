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


def test_repair_path_recovers(monkeypatch):
    monkeypatch.setenv("MOCK_FAULT", "bad_enum")  # a real schema violation still needs a repair turn
    r = answer(CODE_Q, provider="mock")
    assert r.status == "ok" and r.verification.repair_attempts == 1


def test_fenced_json_needs_no_repair(monkeypatch):
    monkeypatch.setenv("MOCK_FAULT", "fenced_json")  # formatting noise is stripped, no extra LLM call
    r = answer(CODE_Q, provider="mock")
    assert r.status == "ok" and r.verification.repair_attempts == 0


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


def test_nvidia_client_disables_reasoning_by_default(monkeypatch):
    """Regression: reasoning models (nemotron) spend max_tokens on hidden thinking and return
    empty content (finish_reason=length). The NIM client must switch thinking off."""
    from src.llm import NvidiaNIMClient
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    c = NvidiaNIMClient("")
    assert c.extra["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_prompt_schema_has_no_python_docstring_noise():
    from src.prompts import build_user_message
    msg = build_user_message("q", [])
    assert "extra='forbid'" not in msg and "Schema the LLM must return" not in msg


def test_citation_doc_id_is_optional_and_filled_from_chunk():
    from src.schema import GroundedAnswer
    a = GroundedAnswer.model_validate({"answer": "x", "confidence": "low", "needs_human_review": True,
                                       "citations": [{"chunk_id": "note_001::c1", "quote": "abc"}]})
    assert a.citations[0].doc_id is None
    chunk = get_retriever().chunks[0]
    from src.guardrails import verify
    from src.schema import Verification
    a.citations[0].chunk_id, a.citations[0].quote = chunk.chunk_id, chunk.text[:20]
    out = verify(a, [(chunk, 1.0)], get_retriever().by_id, {}, "not_called", Verification())
    assert out.citations[0].doc_id == chunk.doc_id


def test_fenced_or_chatty_json_is_parsed_without_repair():
    from src.agent import extract_json
    raw = '{"a": 1}'
    assert extract_json("```json\n" + raw + "\n```") == raw
    assert extract_json("Sure! Here you go:\n" + raw + "\nHope it helps") == raw
    assert extract_json("<think>x {y}</think>" + raw) == raw


def test_repair_message_explains_empty_or_truncated_output():
    from src.prompts import repair_message
    assert "empty" in repair_message("Invalid JSON", empty=True).lower()
    assert "cut off" in repair_message("Invalid JSON", truncated=True).lower()


def test_code_question_forces_tool_on_first_turn():
    from src.agent import needs_tool
    assert needs_tool("Which ICD-10 codes apply to the diabetes note?")
    assert not needs_tool("What is the A1C target in the guideline?")


def test_openai_client_replays_gemini_thought_signature():
    """Regression: Gemini 3 (OpenAI-compat) returns tool_call.extra_content.google.thought_signature
    and 400s on the next turn if it is not sent back with the assistant message."""
    from types import SimpleNamespace as NS
    from src.llm import OpenAIClient
    sig = {"google": {"thought_signature": "abc123"}}
    tc = NS(id="c1", function=NS(name="lookup_icd10", arguments='{"query": "x"}'), model_extra={"extra_content": sig})
    resp = NS(choices=[NS(message=NS(content=None, tool_calls=[tc]), finish_reason="tool_calls")],
              usage=NS(prompt_tokens=1, completion_tokens=1))
    c = OpenAIClient.__new__(OpenAIClient)
    c.model, c.extra = "m", {}
    c.client = NS(chat=NS(completions=NS(create=lambda **kw: resp)))
    conv = c.new_conversation("sys", "user")
    c.generate(conv, [])
    assert conv[-1]["tool_calls"][0]["extra_content"] == sig


class _FlatEmbedder:
    """Dense scores tie for every chunk, so only the lexical part of the hybrid can order them."""
    name = "sentence-transformers"

    def fit(self, texts):
        return self

    def encode(self, texts):
        import numpy as np
        return np.ones((len(texts), 1))


def test_hybrid_retrieval_uses_lexical_signal_but_threshold_stays_dense():
    from src.chunking import Chunk
    from src.retriever import Retriever
    chunks = [Chunk("a::c1", "a", "S", "gardening tips for roses and tulips"),
              Chunk("b::c1", "b", "S", "assessment plan chronic kidney disease stage 3a follow-up note")]
    r = Retriever(chunks=chunks, embedder=_FlatEmbedder())
    hits = r.search("chronic kidney disease stage 3a follow-up note", k=2)
    assert [c.chunk_id for c, _ in hits][0] == "b::c1"          # lexical overlap breaks the dense tie
    assert all(score >= r.threshold for _, score in hits)         # returned score is still the dense one
    r.threshold = 2.0                                             # nothing clears a dense threshold of 2
    assert r.search("chronic kidney disease", k=2) == []


def _fake_openai(create):
    from types import SimpleNamespace as NS
    from src.llm import OpenAIClient
    c = OpenAIClient.__new__(OpenAIClient)
    c.model, c.extra, c.strict_schema = "m", {}, False
    c.client = NS(chat=NS(completions=NS(create=create)))
    return c


def _ok_response(content="{}"):
    from types import SimpleNamespace as NS
    return NS(choices=[NS(message=NS(content=content, tool_calls=None), finish_reason="stop")],
              usage=NS(prompt_tokens=1, completion_tokens=1))


def test_constrained_decoding_sends_response_format_only_when_asked():
    seen = []
    c = _fake_openai(lambda **kw: (seen.append(kw), _ok_response())[1])
    schema = {"type": "object", "properties": {}}
    tools = [{"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}]
    c.generate(c.new_conversation("s", "u"), tools)
    c.generate(c.new_conversation("s", "u"), tools, json_schema=schema)
    assert "response_format" not in seen[0] and "tools" in seen[0]
    # Regression: Gemini given response_format AND tools ignores the schema and emits a tool call on
    # every turn (empty text -> "max turns"). A constrained turn produces the final answer: no tools.
    assert "tools" not in seen[1]
    assert seen[1]["response_format"]["json_schema"]["schema"] == schema
    assert seen[1]["response_format"]["type"] == "json_schema"


def test_constrained_decoding_falls_back_when_provider_rejects_it():
    calls = []

    class Rejected(Exception):
        status_code = 400

    def create(**kw):
        calls.append("response_format" in kw)
        if "response_format" in kw:
            raise Rejected("response_format is not supported")
        return _ok_response('{"ok": 1}')

    r = _fake_openai(create).generate(_fake_openai(create).new_conversation("s", "u"), [], json_schema={"type": "object"})
    assert calls == [True, False] and r.text == '{"ok": 1}'


def test_agent_constrains_only_turns_that_produce_the_final_answer(monkeypatch):
    from src import agent
    from src.llm import MockClient
    seen = []

    class Recorder(MockClient):
        def generate(self, conv, tools, force_tool=False, json_schema=None):
            seen.append((force_tool, json_schema is not None))
            return super().generate(conv, tools, force_tool=force_tool)

    monkeypatch.setattr(agent, "get_client", lambda p=None, m=None: Recorder())
    agent.answer(CODE_Q, provider="mock")
    assert seen[0] == (True, False)     # forced tool turn: no schema, it must not suppress the tool call
    assert seen[-1] == (False, True)    # final turn after tool results: schema enforced
    seen.clear()
    agent.answer("What does MEAT stand for in the coding guideline?", provider="mock")
    assert seen == [(False, True)]      # no tool needed: constrained from the first call
