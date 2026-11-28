"""In-memory vector store: numpy matrix + cosine similarity. No vector DB needed at this size."""
from typing import List, Tuple

import numpy as np

from . import config
from .chunking import Chunk, load_corpus
from .embeddings import TfidfEmbedder, get_embedder


class Retriever:
    def __init__(self, chunks: List[Chunk] = None, embedder=None):
        self.chunks = chunks if chunks is not None else load_corpus()
        self.embedder = embedder or get_embedder()
        texts = [c.text for c in self.chunks]
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)
        # Lexical index: catches exact-term hints ("follow-up note", "stage 3a") that dense models blur.
        self.lexical = TfidfEmbedder().fit(texts)
        self.lex_matrix = self.lexical.encode(texts)
        self.alpha = config.HYBRID_ALPHA
        self.threshold = config.SIMILARITY_THRESHOLD[self.embedder.name]
        self.by_id = {c.chunk_id: c for c in self.chunks}

    def search(self, query: str, k: int = config.TOP_K) -> List[Tuple[Chunk, float]]:
        """Return top-k chunks whose cosine similarity clears the threshold.
        An empty list means 'nothing in the corpus supports this' and the agent refuses
        WITHOUT calling the LLM (failure mode #1: empty retrieval)."""
        sims = self.matrix @ self.embedder.encode([query])[0]          # dense: gates AND is reported
        lex = self.lex_matrix @ self.lexical.encode([query])[0]
        rank = self.alpha * sims + (1 - self.alpha) * lex                # hybrid: orders only
        order = [i for i in np.argsort(-rank) if sims[i] >= self.threshold][:k]
        return [(self.chunks[i], float(sims[i])) for i in order]
