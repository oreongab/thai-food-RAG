import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pythainlp.tokenize import word_tokenize
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder

# ตั้งค่า Path
BASE_DIR = Path(__file__).resolve().parents[4]
os.environ["PYTHAINLP_DATA_DIR"] = str(BASE_DIR / "data" / "pythainlp-data")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

INDEX_DIR = BASE_DIR / "data" / "indexes"
BM25_PATH = INDEX_DIR / "bm25_index.pkl"
CHROMA_PATH = INDEX_DIR / "chroma_db"
FRONTEND_DIR = BASE_DIR / "frontend" / "src"

app = FastAPI(title="Thai Food Recipe Search API with BGE-M3 and Reranker")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. โหลด BM25 Index
print("Loading BM25 Index...")
with open(BM25_PATH, "rb") as f:
    bundle = pickle.load(f)
bm25 = bundle["bm25"]
documents = bundle["documents"]
doc_map = {doc["id"]: doc for doc in documents}

# 2. โหลด ChromaDB Collection (BAAI/bge-m3)
print("Loading ChromaDB Collection (BAAI/bge-m3)...")
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-m3"
)
# รองรับ fallback ถ้ายังไม่มี thai_recipes_bge ให้ใช้ thai_recipes
try:
    collection = chroma_client.get_collection(name="thai_recipes_bge", embedding_function=embedding_fn)
    print("Using ChromaDB Collection: thai_recipes_bge")
except Exception:
    collection = chroma_client.get_collection(name="thai_recipes", embedding_function=embedding_fn)
    print("Fallback to ChromaDB Collection: thai_recipes")

# 3. โหลด Cross-Encoder Reranker
print("Loading Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)...")
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

print(f"Backend ready with {len(documents)} recipes, BGE-M3 and Reranker!")

def search_bm25(query: str, top_k: int = 40):
    tokens = [t.strip().lower() for t in word_tokenize(query, engine="newmm") if t.strip()]
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for rank, idx in enumerate(top_indices, 1):
        if scores[idx] > 0:
            results.append({
                "id": documents[idx]["id"],
                "rank": rank,
                "score": float(scores[idx]),
                "doc": documents[idx]
            })
    return results

def search_vector(query: str, top_k: int = 40, category: Optional[str] = None):
    where_filter = {"category": category} if category else None
    chroma_res = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where_filter
    )
    results = []
    if chroma_res["ids"] and chroma_res["ids"][0]:
        for rank, (doc_id, dist) in enumerate(zip(chroma_res["ids"][0], chroma_res["distances"][0]), 1):
            if doc_id in doc_map:
                results.append({
                    "id": doc_id,
                    "rank": rank,
                    "distance": float(dist),
                    "doc": doc_map[doc_id]
                })
    return results

@app.get("/api/search")
def search_recipes(
    q: str = Query(..., description="คำค้นหา เช่น ชื่อเมนู วัตถุดิบ หรือรสชาติ"),
    category: Optional[str] = Query(None, description="กรองหมวดหมู่ เช่น สูตรอาหารไทย"),
    meal_type: Optional[str] = Query(None, description="กรองประเภท เช่น อาหารคาว, ของหวาน"),
    top_k: int = Query(9, ge=1, le=50)
):
    bm25_res = search_bm25(q, top_k=40)
    vector_res = search_vector(q, top_k=40, category=category)
    
    # 1. Candidate Selection ผ่าน RRF (k=20)
    rrf_k = 20
    rrf_scores = {}
    details = {}
    
    for item in bm25_res:
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + item["rank"]))
        details[doc_id] = {
            "doc": item["doc"],
            "bm25_rank": item["rank"],
            "vector_rank": None
        }
        
    for item in vector_res:
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + item["rank"]))
        if doc_id not in details:
            details[doc_id] = {
                "doc": item["doc"],
                "bm25_rank": None,
                "vector_rank": item["rank"]
            }
        else:
            details[doc_id]["vector_rank"] = item["rank"]
            
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    
    # กรองหมวดหมู่และประเภท
    candidates = []
    for doc_id in sorted_ids:
        info = details[doc_id]
        doc = info["doc"]
        
        if category and doc["category"] != category:
            continue
        if meal_type and doc["meal_type"] != meal_type:
            continue
            
        candidates.append((doc_id, info))
        if len(candidates) >= 25:
            break
            
    # 2. ขั้นตอน Re-ranking ด้วย BAAI/bge-reranker-v2-m3
    if candidates:
        pairs = []
        for doc_id, info in candidates:
            doc = info["doc"]
            doc_context = (
                f"เมนู: {doc['recipe_name']}\n"
                f"หมวดหมู่: {doc.get('category', '')} - {doc.get('meal_type', '')}\n"
                f"วัตถุดิบ: {doc.get('ingredients', '')}\n"
                f"วิธีทำ: {doc.get('instructions', '')}"
            )
            pairs.append([q, doc_context])
            
        rerank_scores = reranker.predict(pairs)
        
        ranked_candidates = sorted(
            zip(candidates, rerank_scores),
            key=lambda x: x[1],
            reverse=True
        )
    else:
        ranked_candidates = []
        
    results = []
    for (doc_id, info), r_score in ranked_candidates[:top_k]:
        doc = info["doc"]
        results.append({
            "id": doc["id"],
            "recipe_name": doc["recipe_name"],
            "category": doc["category"],
            "meal_type": doc["meal_type"],
            "intro": doc.get("intro", ""),
            "ingredients": doc.get("ingredients", ""),
            "prep": doc.get("prep", ""),
            "instructions": doc.get("instructions", ""),
            "rerank_score": round(float(r_score), 4),
            "rrf_score": round(rrf_scores[doc_id], 5),
            "bm25_rank": info["bm25_rank"],
            "vector_rank": info["vector_rank"],
            "source": doc.get("metadata", {}).get("source", "")
        })
        
    return {
        "query": q,
        "count": len(results),
        "results": results
    }

# เสิร์ฟหน้าเว็บ Frontend
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(FRONTEND_DIR / "index.html")
