import openai
import os
from typing import List, Dict

def query_llm(question: str, supporting_clauses: List[dict], openai_api_key: str):
    openai.api_key = openai_api_key
    # build concise system + user prompt
    system = (
        "You are a helpful assistant that answers insurance/contract queries. "
        "Provide a short answer, a clear rationale that cites supporting clauses by index, "
        "and list the exact clause text used. Keep reasoning concise and explain any assumptions."
    )
    clause_texts = "\n\n".join([f"[{i}] (score={c['score']:.3f}) {c['text']}" for i,c in enumerate(supporting_clauses)])
    user = (
        f"Question: {question}\n\n"
        f"Supporting clauses (most relevant first):\n{clause_texts}\n\n"
        "Produce a JSON-like answer with fields: answer, rationale, cited_clause_indexes (list of ints). "
        "If coverage is unclear, say 'Not covered' or 'Requires more info' and cite clauses."
    )

    resp = openai.ChatCompletion.create(
        model="gpt-4", # replace if not available; keep generic
        messages=[{"role":"system","content":system},{"role":"user","content":user}],
        temperature=0.0,
        max_tokens=500
    )
    txt = resp["choices"][0]["message"]["content"].strip()
    # simple parse: return raw text and a short rationale
    # Best effort: try to extract 'cited_clause_indexes' using simple search
    # For reliability, we return the assistant output as 'answer' and include the supporting_clauses separately
    rationale = "Model output (see answer) — supporting clause indexes should be matched to 'supporting_clauses'."
    return txt, rationale
