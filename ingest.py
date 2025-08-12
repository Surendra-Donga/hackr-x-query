import requests, uuid, os
from io import BytesIO
from typing import List, Dict
from PyPDF2 import PdfReader
import docx
import email
from urllib.parse import urlparse

def _text_from_pdf_bytes(b: bytes) -> str:
    reader = PdfReader(BytesIO(b))
    out = []
    for p in reader.pages:
        out.append(p.extract_text() or "")
    return "\n".join(out)

def _text_from_docx_bytes(b: bytes) -> str:
    doc = docx.Document(BytesIO(b))
    paragraphs = [p.text for p in doc.paragraphs]
    return "\n".join(paragraphs)

def _text_from_email_bytes(b: bytes) -> str:
    msg = email.message_from_bytes(b)
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                parts.append(part.get_payload(decode=True).decode(errors="ignore"))
    else:
        parts.append(msg.get_payload(decode=True).decode(errors="ignore"))
    headers = "\n".join([f"{k}: {v}" for k,v in msg.items()])
    return headers + "\n\n" + "\n".join(parts)

def _guess_type_from_url(url: str):
    path = urlparse(url).path
    if path.endswith(".pdf"):
        return "pdf"
    if path.endswith(".docx") or path.endswith(".doc"):
        return "docx"
    if path.endswith(".eml"):
        return "email"
    # fallback by content-type
    return None

def extract_texts_from_urls(urls: List[str]) -> List[Dict]:
    results = []
    for url in urls:
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"Failed to download {url} status {r.status_code}")
        b = r.content
        t = _guess_type_from_url(url)
        if t == "pdf":
            text = _text_from_pdf_bytes(b)
        elif t == "docx":
            text = _text_from_docx_bytes(b)
        elif t == "email":
            text = _text_from_email_bytes(b)
        else:
            # try PDF first
            try:
                text = _text_from_pdf_bytes(b)
            except Exception:
                try:
                    text = _text_from_docx_bytes(b)
                except Exception:
                    text = _text_from_email_bytes(b)
        doc_id = str(uuid.uuid4())
        results.append({
            "doc_id": doc_id,
            "text": text,
            "metadata": {
                "source_url": url,
                "original_type": t or "unknown"
            }
        })
    return results
