"""Central configuration. Everything tunable lives here so it is easy to show in the walkthrough."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CORPUS_DIR = ROOT / "corpus"
PROMPTS_DIR = ROOT / "prompts"
LOG_DIR = ROOT / "logs"

# --- Chunking (approximate tokens; see chunking.py for the reasoning) ---
CHUNK_MAX_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 50

# --- Retrieval ---
TOP_K = 4
# Hybrid ranking: score = alpha * dense + (1 - alpha) * lexical (TF-IDF). The refusal threshold
# below is still applied to the DENSE score only, so adding the lexical signal can reorder
# chunks but never makes an off-topic query retrievable. 1.0 = dense only.
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.7"))
# Cosine thresholds differ by embedder because the score distributions differ.
SIMILARITY_THRESHOLD = {
    "sentence-transformers": float(os.getenv("ST_THRESHOLD", "0.30")),
    "tfidf": float(os.getenv("TFIDF_THRESHOLD", "0.12")),
}
EMBEDDER = os.getenv("EMBEDDER", "auto")  # auto | sentence-transformers | tfidf
ST_MODEL = os.getenv("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- LLM ---
PROVIDER = os.getenv("LLM_PROVIDER", "nvidia")  # nvidia | anthropic | openai | mock
MODEL = os.getenv("LLM_MODEL", "")             # e.g. claude-haiku-5-5, or your OpenAI/Gemini/Groq model id
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None  # set for Gemini / Groq OpenAI-compatible endpoints
# NVIDIA NIM hosted API (build.nvidia.com): OpenAI-compatible, key starts with "nvapi-"
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"   # tool calling supported on NIM
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
MAX_AGENT_TURNS = 4
# Constrained decoding: send the output JSON Schema as response_format on the turns that produce the
# final answer. Pydantic validation + repair stay on as defence in depth (shape is guaranteed, content is not).
CONSTRAINED_DECODING = os.getenv("CONSTRAINED_DECODING", "1") == "1"
MAX_OUTPUT_TOKENS = 1024
LLM_MAX_RETRIES = 3            # for rate limits (429) and transient 5xx

# --- Tool ---
TOOL_TIMEOUT_S = 1.5
TOOL_MAX_RETRIES = 2

# --- Prices for the cost report (USD per 1M tokens). Check the provider pricing page before quoting. ---
PRICE_PER_MTOK = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    "mock": {"input": 0.0, "output": 0.0},
}
