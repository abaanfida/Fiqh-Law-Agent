import os
import re
import json
import glob
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from openai import OpenAI

@dataclass
class Config:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_file: str = "faiss_index.bin"
    vector_dim: int = 384
    chunk_len: int = 800
    overlap: int = 128
    top_k: int = 10
    llm_model: str = "gpt-4o-mini"

cfg = Config()
client = OpenAI(api_key="sk-xxx")

def normalize_arabic(text: str) -> str:
    text = re.sub(r'[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]', '', text)
    replacements = {
        "أ": "ا", "إ": "ا", "آ": "ا",
        "ى": "ي", "ئ": "ي", "ؤ": "و",
        "ة": "ه"
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return re.sub(r'\s+', ' ', text).strip()

def clean_text(txt: str) -> str:
    txt = txt.replace('\r', ' ')
    txt = re.sub(r"\u00A0", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()

def prep_for_index(text: str) -> str:
    text = clean_text(text)
    return normalize_arabic(text) if re.search(r'[\u0600-\u06FF]', text) else text

def split_chunks(text: str, size: int, overlap: int) -> List[str]:
    text = prep_for_index(text)
    if len(text) <= size:
        return [text]
    pieces, i = [], 0
    while i < len(text):
        j = min(i + size, len(text))
        pieces.append(text[i:j].strip())
        if j >= len(text):
            break
        i = j - overlap
    return pieces

def extract_citations(text: str) -> List[str]:
    pats = [r"\(([^)]{1,80})\)", r"\[([^]]{1,80})\]"]
    found = []
    for p in pats:
        found += re.findall(p, text)[:5]
    return list(dict.fromkeys([x.strip() for x in found if x.strip()]))

def load_docs(folder: str) -> Dict[str, str]:
    files = {}
    for f in glob.glob(os.path.join(folder, "**/*"), recursive=True):
        if f.lower().endswith((".txt", ".md")):
            try:
                files[f] = open(f, encoding="utf-8").read()
            except Exception:
                files[f] = open(f, encoding="utf-8", errors="ignore").read()
    return files

class VectorIndex:
    def __init__(self, config: Config):
        self.cfg = config
        self.encoder = SentenceTransformer(config.embedding_model)
        self.index = None
        self.meta: List[Dict] = []

    def encode(self, texts: List[str]) -> np.ndarray:
        arr = self.encoder.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return arr.astype("float32")

    def build(self, vecs: np.ndarray, meta: List[Dict]):
        dim = vecs.shape[1]
        self.cfg.vector_dim = dim
        self.index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(vecs)
        self.index.add(vecs)
        self.meta = meta

    def save(self, path: str):
        faiss.write_index(self.index, path)
        with open(path + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        self.index = faiss.read_index(path)
        self.meta = json.load(open(path + ".meta.json", encoding="utf-8"))

    def search(self, query: str, k: int = 5, boost: float = 0.15) -> List[Tuple[float, Dict, str]]:
        q = prep_for_index(query)
        qv = self.encoder.encode([q], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(qv)
        D, I = self.index.search(qv, len(self.meta))

        terms = set(q.lower().split())
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            m = self.meta[idx]
            txt = m.get("text", "").lower()
            if any(t in txt for t in terms if len(t) > 3):
                score += boost
                m["boosted"] = True
            else:
                m["boosted"] = False
            results.append((float(score), m, m.get("text", "")))

        return sorted(results, key=lambda x: x[0], reverse=True)[:k]

PROMPT = (
    "You are an Islamic knowledge assistant. Use ONLY the CONTEXT.\n"
    "If not in the context, say you don't know.\n\n"
    "CONTEXT:\n{ctx}\n\nQUESTION: {q}\n\nANSWER:\n"
)

def format_context(results: List[Tuple[float, Dict, str]], limit: int = 12000) -> str:
    parts, total = [], 0
    for score, meta, txt in results:
        snippet = txt[:1200] + ("..." if len(txt) > 1200 else "")
        block = f"[source: {meta.get('source','?')} | school: {meta.get('school','N/A')} | score: {score:.4f}]\n{snippet}"
        parts.append(block)
        total += len(block)
        if total > limit:
            break
    return "\n\n---\n\n".join(parts)

def generate_answer(question: str, context: str, cfg: Config) -> str:
    prompt = PROMPT.format(ctx=context, q=question)
    resp = client.chat.completions.create(
        model=cfg.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=800,
    )
    return resp.choices[0].message.content.strip()

class RAGAgent:
    def __init__(self, index: VectorIndex, cfg: Config):
        self.index = index
        self.cfg = cfg

    def ask(self, q: str, k: int = None) -> Dict:
        k = k or self.cfg.top_k
        results = self.index.search(q, k=k)
        if not results:
            return {"answer": "I don't know.", "sources": [], "confident": False}

        print("\n🔍 Retrieved:")
        for sc, m, _ in results:
            flag = " (BOOSTED)" if m.get("boosted") else ""
            print(f"  - {m.get('source','?')} | {sc:.4f}{flag}")

        ctx = format_context(results)
        ans = generate_answer(q, ctx, self.cfg)
        return {
            "answer": ans,
            "sources": [r[1].get("source") for r in results],
            "confident": results[0][0] >= 0.05,
            "top_score": results[0][0]
        }

def build_index(folder: str, save: Optional[str] = None) -> VectorIndex:
    if save and os.path.exists(save) and os.path.exists(save + ".meta.json"):
        v = VectorIndex(cfg)
        v.load(save)
        print(f"Loaded index {save}")
        return v

    docs = load_docs(folder)
    chunks, meta = [], []
    stats = {}

    for path, raw in docs.items():
        pieces = split_chunks(raw, cfg.chunk_len, cfg.overlap)
        stats[path] = len(pieces)

        school = "N/A"
        low = os.path.basename(path).lower()
        if "hanafi" in low: school = "Hanafi"
        elif "shafi" in low: school = "Shafi'i"
        elif "maliki" in low: school = "Maliki"
        elif "hanbali" in low: school = "Hanbali"

        for i, c in enumerate(pieces):
            chunks.append(c)
            meta.append({
                "source": os.path.basename(path),
                "doc_id": path,
                "chunk_id": f"{os.path.basename(path)}_{i}",
                "school": school,
                "text": c,
                "citations": extract_citations(c)
            })

    print("\nIndexing summary:")
    for f, n in stats.items():
        print(f"  - {os.path.basename(f)}: {n} chunks")

    v = VectorIndex(cfg)
    if not chunks:
        raise RuntimeError("No text to index.")
    vecs = v.encode(chunks)
    v.build(vecs, meta)
    if save:
        v.save(save)
        print(f"Saved index to {save}")
    return v

if __name__ == "__main__":
    # 1. Build or load the FAISS index from your data folder
    index = build_index("./data", save=cfg.index_file)

    # 2. Create the RAG agent
    agent = RAGAgent(index, cfg)

    question = "What are the conditions of prayer in Shafi'i fiqh?"
    result = agent.ask(question)

    # 4. Print results
    print("\nQ:", question)
    print("Answer:", result["answer"])
    print("Sources:", result["sources"])
    print("Confident:", result["confident"])
