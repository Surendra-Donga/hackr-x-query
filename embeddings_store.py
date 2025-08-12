import os
import faiss
import json
import numpy as np
from typing import Dict, Optional
from chunker import chunk_text
import openai
import pickle

class EmbeddingStore:
    def __init__(self, index_dir="faiss_index", openai_api_key=None, embedding_model="text-embedding-3-small"):
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)
        self.mapping_path = os.path.join(index_dir, "meta.pkl")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        openai.api_key = self.openai_api_key
        # load or init FAISS
        self.dim = 1536  # adjust to embedding model dims if necessary; handle dynamically below
        self.index_path = os.path.join(index_dir, "faiss.idx")
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.mapping_path, "rb") as f:
                self.meta = pickle.load(f)
            # set dim to existing index dim
            self.dim = self.index.d
        else:
            # use inner product for cosine after normalization
            self.index = faiss.IndexIDMap(faiss.IndexFlatIP(1536))
            self.meta = {}
        self.next_id = max(self.meta.keys())+1 if self.meta else 1

    def _embed(self, texts):
        # texts: list[str]
        resp = openai.Embedding.create(model="text-embedding-3-small", input=texts)
        embs = [r["embedding"] for r in resp["data"]]
        arr = np.array(embs).astype("float32")
        # normalize for cosine via inner product
        faiss.normalize_L2(arr)
        return arr

    def add_document(self, doc_id: str, text: str, metadata: Optional[dict]=None):
        chunks = chunk_text(text)
        if not chunks:
            return
        embs = self._embed(chunks)
        ids = np.arange(self.next_id, self.next_id + len(chunks)).astype("int64")
        self.next_id += len(chunks)
        self.index.add_with_ids(embs, ids)
        for i, c in enumerate(chunks):
            self.meta[int(ids[i])] = {"doc_id": doc_id, "text": c, "metadata": metadata or {}}
        self._persist()

    def retrieve(self, query: str, top_k: int = 5):
        q_emb = self._embed([query])
        D, I = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            m = self.meta.get(int(idx))
            if not m:
                continue
            results.append({"id": int(idx), "doc_id": m["doc_id"], "text": m["text"], "score": float(score)})
        return results

    def _persist(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.mapping_path, "wb") as f:
            pickle.dump(self.meta, f)
