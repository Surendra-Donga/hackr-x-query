from fastapi import FastAPI, HTTPException, Request, Header
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os

from ingest import extract_texts_from_urls
from embeddings_store import EmbeddingStore
from retriever import Retriever
from llm_ask import query_llm
from scoring import compute_score

app = FastAPI(title="HackRx MVP Retrieval API")

# Initialize components (simple single-process)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in environment")

# persistent index files
INDEX_DIR = os.getenv("INDEX_DIR", "faiss_index")
os.makedirs(INDEX_DIR, exist_ok=True)

store = EmbeddingStore(index_dir=INDEX_DIR, openai_api_key=OPENAI_API_KEY)
retriever = Retriever(store=store)

class RunRequest(BaseModel):
    documents: List[str]
    questions: List[str]
    # optional weights (for scoring) — simple dict {q_idx: weight}
    question_weights: Optional[dict] = None
    document_weights: Optional[dict] = None

@app.post("/api/v1/hackrx/run")
async def run_submission(req: RunRequest, authorization: Optional[str] = Header(None)):
    # Basic token check
    if authorization is None:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    
    # Ingest docs
    try:
        docs = extract_texts_from_urls([req.documents] if isinstance(req.documents, str) else req.documents)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ingest error: {str(e)}")

    # Upsert into index
    for meta in docs:
        store.add_document(meta["doc_id"], meta["text"], metadata=meta["metadata"])

    answers_only = []
    for question in req.questions:
        hits = retriever.retrieve(question, top_k=8)
        supporting_clauses = [{"text": h["text"], "doc_id": h["doc_id"], "score": float(h["score"])} for h in hits]
        answer_text, _ = query_llm(question, supporting_clauses, openai_api_key=OPENAI_API_KEY)
        
        # Extract plain answer (if LLM outputs JSON, parse it)
        if answer_text.strip().startswith("{") and "answer" in answer_text:
            import json
            try:
                parsed = json.loads(answer_text)
                answers_only.append(parsed.get("answer", answer_text))
            except:
                answers_only.append(answer_text)
        else:
            answers_only.append(answer_text)

    return {"answers": answers_only}
