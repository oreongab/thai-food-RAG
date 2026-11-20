import os
import json
import math
import pickle
from pathlib import Path
from typing import List, Dict, Any

PROJECT_ROOT = Path.cwd()
os.environ["PYTHAINLP_DATA_DIR"] = str(PROJECT_ROOT / "data" / "pythainlp-data")

from pythainlp.tokenize import word_tokenize
import chromadb
from chromadb.utils import embedding_functions

INDEX_DIR = PROJECT_ROOT / "data" / "indexes"
BM25_PATH = INDEX_DIR / "bm25_index.pkl"
CHROMA_PATH = INDEX_DIR / "chroma_db"

with open(BM25_PATH, "rb") as f:
    bm25_bundle = pickle.load(f)
bm25 = bm25_bundle["bm25"]
documents = bm25_bundle["documents"]

chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="intfloat/multilingual-e5-base"
)
collection = chroma_client.get_collection(
    name="thai_recipes",
    embedding_function=embedding_fn
)

test_cases = [
    {"query": "กงเชียงสด", "expected_names": ["กงเชียงสด"], "type": "exact_name"},
    {"query": "กงเชียงไก่นา", "expected_names": ["กงเชียงไก่นา"], "type": "exact_name"},
    {"query": "ขนมเปียกปูน", "expected_names": ["ขนมเปียกปูน"], "type": "exact_name"},
    {"query": "ทาโก้ลุยสวน", "expected_names": ["ทาโก้ลุยสวน"], "type": "exact_name"},
    {"query": "ปลาแห้งแตงโม", "expected_names": ["ปลาแห้งแตงโม"], "type": "exact_name"},
    {"query": "หมูปนมัน น้ำผึ้ง เหล้าจีน ไส้หมู", "expected_names": ["กงเชียงสด", "กงเชียงไก่นา"], "type": "ingredients"},
    {"query": "แตงโมเนื้อแดง ปลาช่อนแห้ง หอมแดงซอย", "expected_names": ["ปลาแห้งแตงโม"], "type": "ingredients"},
    {"query": "เส้นมาม่า กุ้งสด หมึกสด ข่า ตะไคร้ ใบมะกรูด", "expected_names": ["มาม่าผัดต้มยำแห้ง", "มาม่าผัดต้มยำ"], "type": "ingredients"},
    {"query": "แผ่นทาโก้กรอบ หมูสับ เห็ดหอม", "expected_names": ["ทาโก้ลุยสวน"], "type": "ingredients"},
    {"query": "เฮฟวี่ครีม ไข่แดง น้ำตาลทราย", "expected_names": ["เครมบรูว์เล (สูตรที่ 3)", "เครมบรูว์เล (สูตรที่ 1)", "เครมบรูว์เล (สูตรที่ 2)"], "type": "ingredients"},
    {"query": "ของหวานเย็นสดชื่นคลายร้อน", "expected_names": ["ปลาแห้งแตงโม", "ขนมเปียกปูน", "เครมบรูว์เล (สูตรที่ 3)"], "type": "semantic"},
    {"query": "เมนูเส้นผัดรสแซ่บจัดจ้าน", "expected_names": ["มาม่าผัดต้มยำแห้ง", "มาม่าผัดต้มยำ", "ข้าวผัดต้มยำ"], "type": "semantic"},
    {"query": "อาหารทานเล่นกรุบกรอบไส้หมูสับ", "expected_names": ["ทาโก้ลุยสวน"], "type": "semantic"},
    {"query": "ข้าวผัดต้มยำ อาหารไทย", "expected_names": ["ข้าวผัดต้มยำ"], "type": "category_constrained"},
    {"query": "หมูหวานเนื้อนุ่ม อาหารคาว", "expected_names": ["หมูหวานเนื้อนุ่ม"], "type": "category_constrained"},
    {"query": "ไก่แช่เหล้า อาหารจีน", "expected_names": ["ไก่แช่เหล้า"], "type": "category_constrained"},
]

def run_bm25(query: str, top_k: int = 20) -> List[str]:
    tokens = [t.strip().lower() for t in word_tokenize(query, engine="newmm") if t.strip()]
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [documents[i]["recipe_name"] for i in top_idx]

def run_vector(query: str, top_k: int = 20) -> List[str]:
    res = collection.query(query_texts=[f"query: {query}"], n_results=top_k)
    if res["metadatas"] and res["metadatas"][0]:
        return [m["recipe_name"] for m in res["metadatas"][0]]
    return []

def run_hybrid(query: str, top_k: int = 20, rrf_k: int = 60) -> List[str]:
    bm25_names = run_bm25(query, top_k=50)
    vec_names = run_vector(query, top_k=50)
    rrf_scores: Dict[str, float] = {}
    for rank, name in enumerate(bm25_names, 1):
        rrf_scores[name] = rrf_scores.get(name, 0.0) + 1.0 / (rrf_k + rank)
    for rank, name in enumerate(vec_names, 1):
        rrf_scores[name] = rrf_scores.get(name, 0.0) + 1.0 / (rrf_k + rank)
    sorted_names = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    return sorted_names[:top_k]

def compute_ndcg_at_k(retrieved: List[str], expected: set, k: int) -> float:
    top_k = retrieved[:k]
    dcg = sum(1.0 / math.log2(idx + 1) for idx, name in enumerate(top_k, start=1) if name in expected)
    ideal_hits = min(len(expected), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_4_metrics(method_func, cases: List[Dict[str, Any]], k: int = 5) -> Dict[str, float]:
    mrr_list, recall_list, precision_list, ndcg_list = [], [], [], []
    for case in cases:
        expected = set(case["expected_names"])
        retrieved = method_func(case["query"], top_k=max(k, 20))
        top_k_items = retrieved[:k]

        rr = 0.0
        for rank, name in enumerate(retrieved, start=1):
            if name in expected:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)

        hits_in_k = sum(1 for name in top_k_items if name in expected)
        recall_list.append(hits_in_k / len(expected) if len(expected) > 0 else 0.0)
        precision_list.append(hits_in_k / k if k > 0 else 0.0)
        ndcg_list.append(compute_ndcg_at_k(retrieved, expected, k=k))

    n = len(cases)
    return {
        "MRR": sum(mrr_list) / n if n > 0 else 0.0,
        f"Recall@{k}": sum(recall_list) / n if n > 0 else 0.0,
        f"Precision@{k}": sum(precision_list) / n if n > 0 else 0.0,
        f"nDCG@{k}": sum(ndcg_list) / n if n > 0 else 0.0,
    }

K_VAL = 5
print(f"\n=== ผลประเมิน 4 Metrics (K={K_VAL}) ===")
print(f"{'Method':<20} | {'MRR':<8} | {f'Recall@{K_VAL}':<10} | {f'Precision@{K_VAL}':<13} | {f'nDCG@{K_VAL}':<8}")
print("-" * 72)
for label, fn in [("1. BM25 Only", run_bm25), ("2. Vector Only", run_vector), ("3. Hybrid (RRF)", run_hybrid)]:
    res = evaluate_4_metrics(fn, test_cases, k=K_VAL)
    print(f"{label:<20} | {res['MRR']:<8.4f} | {res[f'Recall@{K_VAL}']:<10.4f} | {res[f'Precision@{K_VAL}']:<13.4f} | {res[f'nDCG@{K_VAL}']:<8.4f}")
