import nltk
nltk.download('punkt', quiet=True)
from nltk.tokenize import sent_tokenize

def chunk_text(text: str, max_tokens: int = 400, overlap: int = 50):
    # naive token estimate: 1 token ~ 4 chars; but here we use character windows for simplicity
    sentences = sent_tokenize(text)
    chunks = []
    cur = []
    cur_len = 0
    for s in sentences:
        s_len = len(s)
        if cur_len + s_len > max_tokens * 4 and cur:
            chunks.append(" ".join(cur))
            # keep overlap from end
            cur = cur[-overlap:] if overlap < len(cur) else cur
            cur_len = sum(len(x) for x in cur)
        cur.append(s)
        cur_len += s_len
    if cur:
        chunks.append(" ".join(cur))
    return chunks
