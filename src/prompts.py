import json

from . import config
from .schema import GroundedAnswer


def load_system_prompt(version: str = "v2") -> str:
    return (config.PROMPTS_DIR / f"system_{version}.md").read_text(encoding="utf-8")


def build_user_message(query: str, hits) -> str:
    blocks = "\n".join(
        f'<chunk id="{c.chunk_id}" doc="{c.doc_id}">\n{c.text}\n</chunk>' for c, _ in hits)
    schema = json.dumps(GroundedAnswer.model_json_schema(), indent=None)
    return (f"<context>\n{blocks}\n</context>\n\n<question>{query}</question>\n\n"
            f"Respond with a JSON object that validates against this JSON Schema:\n{schema}")


def repair_message(error: str) -> str:
    return (f"Your previous response failed validation:\n{error}\n\n"
            "Return ONLY the corrected JSON object. No code fences, no commentary, lowercase "
            "enum values, and no fields that are not in the schema.")
