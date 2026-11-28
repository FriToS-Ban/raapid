"""Embedders. sentence-transformers is the default; a pure-numpy TF-IDF fallback keeps the
project runnable offline (and makes evals deterministic in CI)."""
import math
import sys
import re
from collections import Counter
from typing import List

import numpy as np

from . import config

STOP = set("""a an the of and or to in on for with is are was were be been by at as it this that
these those from what which who does do did has have had any all its into than then there their
patient patients""".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _stem(t: str) -> str:
    """Very light stemming (plurals) so 'credentials' matches 'credential'."""
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize(text: str) -> List[str]:
    return [_stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class TfidfEmbedder:
    name = "tfidf"

    def fit(self, texts: List[str]):
        df = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        n = len(texts)
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        self.idf = np.array([math.log((1 + n) / (1 + df[w])) + 1 for w in sorted(df)])
        return self

    def encode(self, texts: List[str]) -> np.ndarray:
        m = np.zeros((len(texts), len(self.vocab)))
        for r, t in enumerate(texts):
            for w, c in Counter(tokenize(t)).items():
                if w in self.vocab:
                    m[r, self.vocab[w]] = (1 + math.log(c)) * self.idf[self.vocab[w]]
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


class STEmbedder:
    name = "sentence-transformers"

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy
        self.model = SentenceTransformer(config.ST_MODEL)

    def fit(self, texts):
        return self

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


def get_embedder():
    choice = config.EMBEDDER
    if choice in ("auto", "sentence-transformers"):
        try:
            return STEmbedder()
        except Exception as e:  # not installed / model download blocked
            if choice == "sentence-transformers":
                raise
            print(f"[embeddings] sentence-transformers unavailable ({type(e).__name__}); using TF-IDF fallback", file=sys.stderr)
    return TfidfEmbedder()
