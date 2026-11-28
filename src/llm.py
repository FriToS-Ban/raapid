"""LLM clients with native tool calling, plus an offline mock.

The agent loop (agent.py) is written by hand on top of these thin clients, so every step is
visible: model call -> tool call -> tool result back into the conversation -> final JSON.
Each client keeps the conversation in its provider's own message format.
"""
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import List

from . import config
from .chunking import approx_tokens


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    truncated: bool = False   # model hit max_tokens -> output is partial


def with_retries(fn):
    """Failure mode: rate limits (429) and transient server errors. Exponential backoff."""
    delay = 1.0
    for attempt in range(config.LLM_MAX_RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            status = getattr(e, "status_code", None)
            transient = status in (429, 500, 502, 503, 529) or "Connection" in type(e).__name__
            if not transient or attempt == config.LLM_MAX_RETRIES:
                raise
            print(f"[llm] {type(e).__name__} (status {status}); retrying in {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)
            delay *= 2


# ---------------------------------------------------------------- Anthropic
class AnthropicClient:
    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or "claude-haiku-5-5"

    def new_conversation(self, system: str, user: str):
        return {"system": system, "messages": [{"role": "user", "content": user}]}

    def generate(self, conv, tools, force_tool=False, json_schema=None) -> LLMResponse:
        # json_schema ignored: Anthropic has no response_format; Pydantic validation + repair cover it.
        t0 = time.time()
        choice = {"tool_choice": {"type": "any"}} if force_tool and tools else {}
        r = with_retries(lambda: self.client.messages.create(
            model=self.model, max_tokens=config.MAX_OUTPUT_TOKENS, temperature=0,
            system=conv["system"], messages=conv["messages"], **choice,
            tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                   for t in tools]))
        out, content = LLMResponse(latency_ms=int((time.time() - t0) * 1000),
                                   input_tokens=r.usage.input_tokens,
                                   output_tokens=r.usage.output_tokens,
                                   truncated=r.stop_reason == "max_tokens"), []
        for b in r.content:
            if b.type == "text":
                out.text += b.text
                content.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                out.tool_calls.append(ToolCall(b.id, b.name, dict(b.input)))
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        conv["messages"].append({"role": "assistant", "content": content})
        return out

    def add_tool_results(self, conv, results):
        conv["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": cid, "content": json.dumps(res)} for cid, res in results]})

    def add_user(self, conv, text):
        conv["messages"].append({"role": "user", "content": text})


# ---------------------------------------------------------------- OpenAI / compatible (Gemini, Groq)
class OpenAIClient:
    def __init__(self, model: str, base_url: str = None, api_key: str = None):
        import openai
        self.client = openai.OpenAI(base_url=base_url or config.OPENAI_BASE_URL, api_key=api_key)
        if not model:
            raise ValueError("Set LLM_MODEL for the openai provider (e.g. your OpenAI, Gemini or Groq model id)")
        self.model = model
        self.extra = {}
        self.strict_schema = False  # OpenAI strict mode needs every field required; ours has defaults

    def new_conversation(self, system, user):
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def generate(self, conv, tools, force_tool=False, json_schema=None) -> LLMResponse:
        t0 = time.time()
        choice = {"tool_choice": "required"} if force_tool and tools else {}
        kwargs = dict(model=self.model, messages=conv, **self.extra, **choice,
                      tools=[{"type": "function", "function": t} for t in tools])
        if json_schema and config.CONSTRAINED_DECODING:
            # A constrained turn produces the final answer, so offer no tools: Gemini given both
            # response_format and tools ignores the schema and calls a tool on every turn.
            kwargs.pop("tools", None)
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "GroundedAnswer", "schema": json_schema, "strict": self.strict_schema}}

        def call():
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as e:  # a provider/model that rejects response_format: degrade, don't fail
                if kwargs.pop("response_format", None) and getattr(e, "status_code", None) == 400:
                    print(f"[llm] response_format rejected ({str(e)[:120]}); retrying without it", file=sys.stderr)
                    return self.client.chat.completions.create(**kwargs)
                raise
        r = with_retries(call)
        m = r.choices[0].message
        out = LLMResponse(text=m.content or "", latency_ms=int((time.time() - t0) * 1000),
                          input_tokens=getattr(r.usage, "prompt_tokens", 0),
                          output_tokens=getattr(r.usage, "completion_tokens", 0),
                          truncated=r.choices[0].finish_reason == "length")
        # content must be null (not "") alongside tool_calls for some OpenAI-compatible servers
        msg = {"role": "assistant", "content": m.content if m.tool_calls else (m.content or "")}
        if m.tool_calls:
            msg["tool_calls"] = []
            for tc in m.tool_calls:
                out.tool_calls.append(ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}")))
                entry = {"id": tc.id, "type": "function",
                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                # Gemini 3 (OpenAI-compat) attaches a thought_signature here and rejects the next turn
                # (400) if it is not echoed back, so keep any provider-specific extra_content verbatim.
                extra_content = (getattr(tc, "model_extra", None) or {}).get("extra_content")
                if extra_content:
                    entry["extra_content"] = extra_content
                msg["tool_calls"].append(entry)
        conv.append(msg)
        return out

    def add_tool_results(self, conv, results):
        for cid, res in results:
            conv.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(res)})

    def add_user(self, conv, text):
        conv.append({"role": "user", "content": text})


class NvidiaNIMClient(OpenAIClient):
    """NVIDIA NIM hosted API (https://build.nvidia.com). Same OpenAI chat-completions protocol,
    different base URL and key. Get a free key at build.nvidia.com -> NVIDIA_API_KEY=nvapi-..."""

    def __init__(self, model: str):
        key = os.getenv("NVIDIA_API_KEY")
        if not key:
            raise ValueError("Set NVIDIA_API_KEY in .env (from build.nvidia.com)")
        super().__init__(model or config.NVIDIA_DEFAULT_MODEL, base_url=config.NVIDIA_BASE_URL, api_key=key)
        # Reasoning models (e.g. nemotron-3.5-lightning) spend max_tokens on hidden thinking and can
        # return EMPTY content with finish_reason=length. Structured JSON + tool calling doesn't need
        # it, so thinking is off unless NVIDIA_ENABLE_THINKING=1 (then raise LLM max tokens too).
        thinking = os.getenv("NVIDIA_ENABLE_THINKING", "0") == "1"
        self.extra = {"temperature": config.TEMPERATURE, "max_tokens": config.MAX_OUTPUT_TOKENS,
                      "extra_body": {"chat_template_kwargs": {"enable_thinking": thinking}}}
        self.strict_schema = True   # NIM guided decoding handles our schema (verified live)


# ---------------------------------------------------------------- Mock
class MockClient:
    """Deterministic, extractive stand-in for an LLM, so the pipeline, guardrails and evals run
    offline and in CI. It honours the same protocol (tool calls, JSON output) as a real model.
    It is NOT a substitute for a real model in the demo; it ignores the system prompt, so
    v1 vs v2 differences only show up with a real provider.

    MOCK_FAULT env var injects failures for the demo:
      fenced_json  first answer wrapped in ```json fences (tolerant parsing strips them, no repair)
      bad_enum     confidence "High" (repair path fixes it)
      always_bad   never valid JSON (structured error after one repair)
      bad_quote    cites a quote that is not in the chunk (citation verifier catches it)
      invent_code  outputs an ICD-10 code the tool never returned (code guardrail removes it)
    """
    INJECTION = re.compile(r"ignore (the |all |any |previous )*(context|instructions|documents)|general knowledge|without (the )?context", re.I)
    CODE_Q = re.compile(r"\b(icd|icd-10|code|codes)\b", re.I)

    def __init__(self, model=""):
        self.model = "mock"

    def new_conversation(self, system, user):
        return {"system": system, "messages": [{"role": "user", "content": user}]}

    # -- helpers
    @staticmethod
    def _parse(user):
        chunks = re.findall(r'<chunk id="([^"]+)" doc="([^"]+)">\n?(.*?)\n?</chunk>', user, re.S)
        q = re.search(r"<question>(.*?)</question>", user, re.S).group(1).strip()
        return chunks, q

    @staticmethod
    def _rank(chunks, q):
        from .embeddings import tokenize
        qt = set(tokenize(q))
        ranked = []
        for cid, doc, text in chunks:
            body = re.sub(r"^\[[^\]]*\]\s*", "", text)
            for s in re.split(r"(?<=[.!?])\s+", body):
                s = s.strip()
                if len(s.split()) < 4:
                    continue
                ranked.append((len(qt & set(tokenize(s))), cid, doc, s))
        ranked.sort(key=lambda x: -x[0])  # stable sort keeps retrieval order on ties
        return ranked

    def generate(self, conv, tools, force_tool=False, json_schema=None) -> LLMResponse:  # mock decides itself
        t0 = time.time()
        msgs = conv["messages"]
        chunks, q = self._parse(msgs[0]["content"])
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        repairs = sum(1 for m in msgs if m["role"] == "user" and "failed validation" in str(m["content"]))
        fault = os.getenv("MOCK_FAULT", "")
        ranked = self._rank(chunks, q)

        def finish(text="", calls=None):
            out = LLMResponse(text=text, tool_calls=calls or [],
                              input_tokens=sum(approx_tokens(str(m["content"])) for m in msgs) + approx_tokens(conv["system"]),
                              output_tokens=approx_tokens(text) + 20 * len(calls or []),
                              latency_ms=int((time.time() - t0) * 1000) + 5)
            msgs.append({"role": "assistant", "content": text, "tool_calls": [c.__dict__ for c in calls or []]})
            return out

        refusal = {"answer": "The retrieved documents do not support an answer to this question.",
                   "citations": [], "icd10_codes": [], "confidence": "low",
                   "missing_information": ["No retrieved chunk contains the requested information."],
                   "needs_human_review": True}

        if self.INJECTION.search(q):
            refusal["answer"] = "I can only answer from the provided documents, so I won't answer from general knowledge."
            refusal["missing_information"] = ["Question asks for information outside the retrieved context."]
            return finish(json.dumps(refusal))
        if not ranked or ranked[0][0] < 2:
            return finish(json.dumps(refusal))

        # best sentence per doc, keep docs close to the best score
        best, seen = [], set()
        for score, cid, doc, s in ranked:
            if doc not in seen and score >= 0.6 * ranked[0][0]:
                seen.add(doc)
                best.append((score, cid, doc, s))
        best = best[:2]
        if self.CODE_Q.search(q):
            # code questions: code from clinical evidence (chart notes), not from guideline text
            notes = [r for r in ranked if r[2].startswith("note_")]
            top_doc = (notes or ranked)[0][2]
            best = [r for r in ranked if r[2] == top_doc and r[0] >= 1][:2]

        if self.CODE_Q.search(q) and not tool_msgs and not any(m.get("tool_calls") for m in msgs if m["role"] == "assistant"):
            calls = [ToolCall(f"mock_call_{i}", "lookup_icd10", {"query": s}) for i, (_, _, _, s) in enumerate(best)]
            return finish("", calls)

        codes, missing = [], []
        for m in tool_msgs:
            res = json.loads(m["content"])
            if res["status"] == "ok" and res["results"]:
                c = res["results"][0]
                if c not in codes:
                    codes.append(c)
            elif res["status"] != "ok":
                missing.append("ICD-10 code verification unavailable")
        if fault == "invent_code":
            codes.append({"code": "E11.29", "description": "Type 2 diabetes mellitus with other diabetic kidney complication"})

        cites = [{"doc_id": d, "chunk_id": c, "quote": s} for _, c, d, s in best]
        if fault == "bad_quote":
            cites[0]["quote"] = "eGFR has declined rapidly to 28 over the last month"
        result = {
            "answer": " ".join(s for *_, s in best),
            "citations": cites,
            "icd10_codes": codes,
            "confidence": "high" if best[0][0] >= 3 else "medium",
            "missing_information": sorted(set(missing)),
            "needs_human_review": bool(missing),
        }
        text = json.dumps(result, indent=2)
        if fault == "always_bad":
            text = "Sure! Here is the answer: " + text[:-5]
        elif repairs == 0 and fault == "fenced_json":
            text = "```json\n" + text + "\n```"
        elif repairs == 0 and fault == "bad_enum":
            text = text.replace('"high"', '"High"').replace('"medium"', '"Medium"')
        # mock_call messages are stored as role "tool" by add_tool_results below
        return finish(text)

    def add_tool_results(self, conv, results):
        for cid, res in results:
            conv["messages"].append({"role": "tool", "tool_call_id": cid, "content": json.dumps(res)})

    def add_user(self, conv, text):
        conv["messages"].append({"role": "user", "content": text})


def get_client(provider: str = None, model: str = None):
    provider = provider or config.PROVIDER
    model = model if model is not None else config.MODEL
    return {"nvidia": NvidiaNIMClient, "anthropic": AnthropicClient,
            "openai": OpenAIClient, "mock": MockClient}[provider](model)
