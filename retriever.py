from typing import List
from embeddings_store import EmbeddingStore

class Retriever:
    def __init__(self, store: EmbeddingStore):
        self.store = store

    def retrieve(self, question: str, top_k: int = 8):
        hits = self.store.retrieve(question, top_k=top_k)
        # optional re-ranking: score by keyword overlap + embedding score
        for h in hits:
            # small lexical boost
            overlap = sum(1 for t in question.lower().split() if t in h["text"].lower())
            h["score"] = h["score"] + 0.01 * overlap
        hits = sorted(hits, key=lambda x: x["score"], reverse=True)
        return hits
