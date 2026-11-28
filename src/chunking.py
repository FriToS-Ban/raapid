"""Section-aware chunking.

Why: clinical notes are section-structured (HPI, Labs, Assessment/Plan). A diagnosis in the
Assessment/Plan and its supporting evidence usually sit in the same section, so splitting on
section headers first keeps a claim next to its evidence. Only sections longer than
CHUNK_MAX_TOKENS are split further, on sentence boundaries, with CHUNK_OVERLAP_TOKENS of
overlap so a sentence pair that straddles a boundary still appears together in one chunk.
Each chunk is prefixed with its section name, so retrieval can match "assessment" or "labs".

Documents longer than the context window: see ARCHITECTURE_NOTE.md (section-level retrieval
+ per-section map-reduce summarisation).
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml

from . import config

SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def approx_tokens(text: str) -> int:
    """~1.3 tokens per word is close enough for English clinical prose; avoids a tokenizer dependency."""
    return int(len(text.split()) * 1.3) + 1


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    metadata: Dict = field(default_factory=dict)


def parse_document(path: Path):
    raw = path.read_text(encoding="utf-8")
    meta, body = {}, raw
    if raw.startswith("---"):
        _, fm, body = raw.split("---", 2)
        meta = yaml.safe_load(fm) or {}
    return meta, body.strip()


def split_sections(body: str):
    matches = list(SECTION_RE.finditer(body))
    if not matches:
        return [("Body", body)]
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((m.group(1), body[m.end():end].strip()))
    return sections


def split_long(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    if approx_tokens(text) <= max_tokens:
        return [text]
    sentences = SENT_RE.split(text)
    pieces, current = [], []
    for s in sentences:
        if current and approx_tokens(" ".join(current + [s])) > max_tokens:
            pieces.append(" ".join(current))
            # carry trailing sentences forward as overlap
            carry, tok = [], 0
            for prev in reversed(current):
                tok += approx_tokens(prev)
                if tok > overlap_tokens:
                    break
                carry.insert(0, prev)
            current = carry
        current.append(s)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_document(path: Path) -> List[Chunk]:
    meta, body = parse_document(path)
    doc_id = meta.get("doc_id", path.stem)
    chunks, n = [], 0
    for section, text in split_sections(body):
        for piece in split_long(text, config.CHUNK_MAX_TOKENS, config.CHUNK_OVERLAP_TOKENS):
            n += 1
            chunks.append(Chunk(
                chunk_id=f"{doc_id}::c{n}",
                doc_id=doc_id,
                section=section,
                # contextual header: title + section help retrieval; quotes are checked against the body
                text=f"[{meta.get('title', doc_id)} | {section}] {piece}",
                metadata=meta,
            ))
    return chunks


def load_corpus(corpus_dir: Path = config.CORPUS_DIR) -> List[Chunk]:
    chunks: List[Chunk] = []
    for p in sorted(corpus_dir.glob("*.md")):
        chunks.extend(chunk_document(p))
    return chunks
