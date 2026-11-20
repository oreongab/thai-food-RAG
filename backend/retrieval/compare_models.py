import math
from pathlib import Path
from typing import List, Dict, Callable
import chromadb
from chromadb.utils import embedding_functions

from backend.retrieval.run_4_metrics import test_cases

PROJECT_ROOT = Path.cwd()
PUNCH_CHROMA_PATH = PROJECT_ROOT / "backend" / "retrieval" / "punch_vector_db"
ORIG_CHROMA_PATH = PROJECT_ROOT / "data" / "indexes" / "chroma_db"


def calc_mrr(retrieved: List[str], expected: List[str]) -> float:
    expected_set = set(expected)
    for rank, name in enumerate(retrieved, start=1):
        if name in expected_set:
            return 1.0 / rank
    return 0.0


def calc_recall_at_k(retrieved: List[str], expected: List[str], k: int = 5) -> float:
    if not expected:
        return 0.0
    hits = len(set(retrieved[:k]) & set(expected))
    return hits / len(expected)


def calc_precision_at_k(retrieved: List[str], expected: List[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    hits = len(set(retrieved[:k]) & set(expected))
    return hits / k


def calc_ndcg_at_k(retrieved: List[str], expected: List[str], k: int = 5) -> float:
    expected_set = set(expected)
    dcg = 0.0
    for rank, name in enumerate(retrieved[:k], start=1):
        if name in expected_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_model(label: str, search_fn: Callable[[str, int], List[str]], k: int = 5) -> Dict[str, float]:
    mrr_scores, recall_scores, prec_scores, ndcg_scores = [], [], [], []
    for case in test_cases:
        query = case["query"]
        expected = case["expected_names"]
        retrieved = search_fn(query, k)

        mrr_scores.append(calc_mrr(retrieved, expected))
        recall_scores.append(calc_recall_at_k(retrieved, expected, k))
        prec_scores.append(calc_precision_at_k(retrieved, expected, k))
        ndcg_scores.append(calc_ndcg_at_k(retrieved, expected, k))

    n = len(test_cases)
    return {
        "Model": label,
        "MRR": sum(mrr_scores) / n,
        f"Recall@{k}": sum(recall_scores) / n,
        f"Precision@{k}": sum(prec_scores) / n,
        f"nDCG@{k}": sum(ndcg_scores) / n,
    }


def make_chroma_search(col, prefix: str = "") -> Callable[[str, int], List[str]]:
    def _search(query: str, top_k: int = 5) -> List[str]:
        q = f"{prefix}{query}" if prefix else query
        res = col.query(query_texts=[q], n_results=top_k)
        
        if not res or not res.get("metadatas") or len(res["metadatas"]) == 0:
            return []
        
        # ดึง metadatas ของ query แรก
        first_result_metas = res["metadatas"][0]
        names = []
        for m in first_result_metas:
            if m and "recipe_name" in m:
                names.append(m["recipe_name"].strip())
            elif m and "title" in m:
                names.append(m["title"].strip())
        return names
    return _search


def main() -> None:
    punch_client = chromadb.PersistentClient(path=str(PUNCH_CHROMA_PATH))
    orig_client = chromadb.PersistentClient(path=str(ORIG_CHROMA_PATH))

    # 1. BAAI/bge-m3 (ตัวหลัก Benchmark)
    bge_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3")
    col_bge = punch_client.get_collection(name="thai_recipes_bge_m3", embedding_function=bge_fn)

    # 2. Paraphrase Multilingual MPNet
    mpnet_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    )
    col_mpnet = punch_client.get_collection(name="thai_recipes_mpnet", embedding_function=mpnet_fn)

    # 3. Multilingual E5 Base (Baseline เดิม)
    e5_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="intfloat/multilingual-e5-base")
    col_e5 = orig_client.get_collection(name="thai_recipes", embedding_function=e5_fn)

    results = [
        evaluate_model("BAAI/bge-m3 (Benchmark)", make_chroma_search(col_bge)),
        evaluate_model("paraphrase-multilingual-mpnet-base-v2", make_chroma_search(col_mpnet)),
        evaluate_model("intfloat/multilingual-e5-base (Baseline)", make_chroma_search(col_e5, prefix="query: ")),
    ]

    print("\n=== ตารางเปรียบเทียบ Embedding Models (K=5) ===")
    print(f"{'Model':<42} | {'MRR':>7} | {'Recall@5':>8} | {'Prec@5':>7} | {'nDCG@5':>7}")
    print("-" * 81)
    for r in results:
        print(
            f"{r['Model']:<42} | "
            f"{r['MRR']:>7.4f} | "
            f"{r['Recall@5']:>8.4f} | "
            f"{r['Precision@5']:>7.4f} | "
            f"{r['nDCG@5']:>7.4f}"
        )


if __name__ == "__main__":
    main()
