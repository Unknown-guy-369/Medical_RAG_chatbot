"""
Clinical Scenario-Ready Medical RAG
- Supports scenario-style (case-based) questions like RAGAS evals
- Adds entity parsing + medical reasoning expansion
- Multi-hop retrieval and rerank for reasoning chains
- Faithful, citation-based answers
"""

import os
import time
import re
import pickle
import numpy as np
import faiss
from typing import List, Tuple, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from transformers import pipeline

from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware    


# -------------------------
# Config
# -------------------------
load_dotenv()
INDEX_BASE = os.getenv("INDEX_BASE", "medical_faiss_index")
META_PATH = os.getenv("META_PATH", f"{INDEX_BASE}_meta.pkl")
FAISS_PATH = os.getenv("FAISS_PATH", f"{INDEX_BASE}.faiss")

DEFAULT_WIDE_K = int(os.getenv("DEFAULT_WIDE_K", "25"))
DEFAULT_FINAL_K = int(os.getenv("DEFAULT_FINAL_K", "6"))
CONTEXT_TRUNCATE_PER_DOC = int(os.getenv("CONTEXT_TRUNCATE_PER_DOC", "700"))
USE_SUMMARIZER = os.getenv("USE_SUMMARIZER", "false").lower() in ("1", "true", "yes")

# -------------------------
# Utilities
# -------------------------
def clean_text_simple(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"`{1,3}.*?`{1,3}", "", text)
    text = re.sub(r"\[Source:.*?\]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def safe_truncate(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n].rstrip() + "..."

# -------------------------
# Load FAISS + metadata

print("📂 Loading FAISS index...")
if not os.path.exists(FAISS_PATH) or not os.path.exists(META_PATH):
    raise FileNotFoundError("❌ Missing FAISS index or meta file.")

index = faiss.read_index(FAISS_PATH)
with open(META_PATH, "rb") as f:
    texts = pickle.load(f)
print(f"✅ Loaded {len(texts)} chunks")


# Embeddings + Models

embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

llm_primary = Ollama(model="deepseek-v3.1:671b-cloud", temperature=0.0)
llm_reasoning = Ollama(model="deepseek-v3.1:671b-cloud", temperature=0.25)

summarizer = None
# if USE_SUMMARIZER:
#     summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# -------------------------
# Retrieval
# -------------------------
def retrieve_candidates(query: str, k: int = DEFAULT_WIDE_K) -> Tuple[List[Document], np.ndarray]:
    qv = np.array([embedder.embed_query(query)]).astype("float32")
    qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
    D, I = index.search(qv, k)
    docs = []
    for idx in I[0]:
        if idx < len(texts):
            docs.append(Document(page_content=texts[idx], metadata={"source": f"chunk_{idx}"}))
    return docs, qv

def rerank_by_cosine(query_vec: np.ndarray, docs: List[Document], top_n: int = DEFAULT_FINAL_K) -> List[Document]:
    if not docs:
        return []
    doc_texts = [clean_text_simple(d.page_content) for d in docs]
    doc_vecs = np.array(embedder.embed_documents(doc_texts)).astype("float32")
    doc_vecs /= np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    sims = (query_vec @ doc_vecs.T)[0]
    order = np.argsort(sims)[::-1][:top_n]
    return [docs[i] for i in order]

# -------------------------
# Medical entity parsing (for scenario understanding)
# -------------------------
def extract_medical_entities(query: str) -> dict:
    """Lightweight rule-based parser to identify age, gender, symptom terms."""
    entities = {}
    age_match = re.search(r"(\d{1,2})[- ]?year[- ]?old", query.lower())
    if age_match:
        entities["age"] = age_match.group(1)
    if "female" in query.lower() or "woman" in query.lower():
        entities["gender"] = "female"
    elif "male" in query.lower() or "man" in query.lower():
        entities["gender"] = "male"

    # crude symptom extraction
    symptoms = re.findall(r"\b(pain|fever|swelling|cough|fatigue|headache|nausea|vomiting|dizziness)\b", query.lower())
    if symptoms:
        entities["symptoms"] = list(set(symptoms))
    return entities

def expand_query(query: str) -> List[str]:
    """Use reasoning LLM to paraphrase or reformulate for retrieval diversity."""
    entities = extract_medical_entities(query)
    entity_info = ", ".join([f"{k}: {v}" for k, v in entities.items()])
    prompt = f"Paraphrase this medical scenario into 2-3 semantically similar questions for retrieval:\nScenario: {query}\nEntities: {entity_info}\nReturn one per line."
    try:
        res = llm_reasoning.invoke(prompt)
        lines = getattr(res, "content", res).splitlines()
        return [query] + [l.strip() for l in lines if l.strip()]
    except:
        return [query]

# -------------------------
# Context Builder
# -------------------------
def build_context(docs: List[Document]) -> str:
    parts = []
    for d in docs:
        txt = clean_text_simple(d.page_content)
        if summarizer and len(txt) > 800:
            try:
                txt = summarizer(txt, max_length=80, min_length=30, do_sample=False)[0]["summary_text"]
            except:
                pass
        parts.append(f"[{d.metadata.get('source','unknown')}]: {safe_truncate(txt, CONTEXT_TRUNCATE_PER_DOC)}")
    return "\n\n".join(parts)

# -------------------------
# Prompt setup
# -------------------------
PRIMER_PROMPT = (
    "You are a clinical reasoning assistant specialized in interpreting medical scenarios.\n"
    "Use only the provided context to infer the most likely explanation or answer.\n"
    "Tie each factual statement to its evidence with [Source: chunk_#].\n"
    "If the context lacks enough information, answer exactly: 'Insufficient evidence in the provided context.'\n"
)

REASONING_PROMPT_TEMPLATE = (
    "Context:\n{context}\n\n"
    "Scenario:\n{query}\n\n"
    "Answer step-by-step reasoning (pathophysiology, mechanisms, or clinical correlation), "
    "then summarize concisely with sources.\n\nAnswer:"
)

# -------------------------
# Generation + compression
# -------------------------
def generate_reasoned_answer(query: str, context: str) -> str:
    prompt = PRIMER_PROMPT .format(context=context, query=query)
    res = llm_primary.invoke(prompt)
    return getattr(res, "content", res).strip()

# -------------------------
# FastAPI App
# -------------------------
app = FastAPI(title="Clinical Scenario Medical RAG API")

class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 6
    use_query_expansion: Optional[bool] = True
    wide_k: Optional[int] = 25


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Configure trusted hosts
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", ".ngrok-free.dev", ".ngrok.io"]
)


@app.post("/query")
async def query_endpoint(req: QueryRequest):
    start = time.time()
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")

    # 1️⃣ Expand query (for better recall)
    queries = expand_query(req.query) if req.use_query_expansion else [req.query]

    # 2️⃣ Retrieve + dedup
    candidate_docs, seen = [], set()
    for q in queries:
        docs, _ = retrieve_candidates(q, req.wide_k)
        for d in docs:
            src = d.metadata.get("source")
            if src not in seen:
                candidate_docs.append(d)
                seen.add(src)

    if not candidate_docs:
        return {"answer": "Insufficient evidence in the provided context.", "contexts": []}

    # 3️⃣ Re-rank final set
    _, qv = retrieve_candidates(req.query, 1)
    final_docs = rerank_by_cosine(qv, candidate_docs, req.top_k)

    # 4️⃣ Build context
    context_text = build_context(final_docs)

    # 5️⃣ Generate reasoning answer
    raw_answer = generate_reasoned_answer(req.query, context_text)
    final_answer = clean_text_simple(raw_answer)

    elapsed = time.time() - start
    print(f"[RAG-SCENARIO] Query='{req.query[:60]}...' ctx={len(final_docs)} time={elapsed:.2f}s")

    return {
        "answer": final_answer,
        "contexts": [safe_truncate(d.page_content, 300) for d in final_docs],
    }

@app.get("/health")
async def health():
    return {"status": "ok", "message": "Clinical scenario RAG API running"}


