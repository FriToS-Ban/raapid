import json

from . import config
from .schema import GroundedAnswer


def load_system_prompt(version: str = "v2") -> str:
    return (config.PROMPTS_DIR / f"system_{version}.md").read_text(encoding="utf-8")


def output_schema() -> dict:
    """The JSON Schema for the model's final answer (titles stripped). Used both in the prompt text
    and as response_format for constrained decoding, so the two can never drift apart."""
    return _strip_titles(GroundedAnswer.model_json_schema())


def build_user_message(query: str, hits) -> str:
    blocks = "\n".join(
        f'<chunk id="{c.chunk_id}" doc="{c.doc_id}">\n{c.text}\n</chunk>' for c, _ in hits)
    schema = json.dumps(output_schema(), separators=(",", ":"))
    return (f"<context>\n{blocks}\n</context>\n\n<question>{query}</question>\n\n"
            f"Respond with a JSON object that validates against this JSON Schema:\n{schema}")


def _strip_titles(node):
    """Drop pydantic's auto "title" keys (pure token noise); keep real fields named "title"."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items()
                if not (k == "title" and isinstance(v, str))}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def repair_message(error: str, empty: bool = False, truncated: bool = False) -> str:
    if empty or truncated:
        why = "was empty" if empty else "was cut off before the JSON was complete"
        return (f"Your previous response {why} (output token limit reached). Reply NOW with ONLY the "
                "final JSON object, as short as possible: no reasoning, no code fences, no commentary. "
                "Keep 'answer' to 2 sentences and quotes under 30 words.")
    return (f"Your previous response failed validation:\n{error}\n\n"
            "Return ONLY the corrected JSON object. No code fences, no commentary, lowercase "
            "enum values, and no fields that are not in the schema.")
