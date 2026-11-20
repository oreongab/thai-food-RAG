import csv
import json
import math
from pathlib import Path
from typing import Callable, Dict, List
import chromadb
from chromadb.utils import embedding_functions

from backend.retrieval.run_4_metrics import test_cases

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent

DOC_PATH = PROJECT_ROOT / "data" / "processed" / "recipes_documents.jsonl"
if not DOC_PATH.exists():
    DOC_PATH = CURRENT_DIR / "chunks.jsonl"

CHROMA_PATH = CURRENT_DIR / "punch_vector_db"
ORIG_CHROMA_PATH = PROJECT_ROOT / "data" / "indexes" / "chroma_db"
REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"


def extract_doc_text(doc: dict) -> str:
    page_content = (doc.get("page_content") or "").strip()
    if page_content:
        return page_content
    parts = []
    for key in ["recipe_name", "category", "meal_type", "intro", "ingredients", "prep", "instructions"]:
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n".join(parts)


def calc_mrr(retrieved: List[str], expected: List[str]) -> float:
    expected_set = set(expected)
    for rank, name in enumerate(retrieved, start=1):
        if name in expected_set:
            return 1.0 / rank
    return 0.0


def calc_recall_at_k(retrieved: List[str], expected: List[str], k: int = 5) -> float:
    if not expected:
        return 0.0
    return len(set(retrieved[:k]) & set(expected)) / len(expected)


def calc_precision_at_k(retrieved: List[str], expected: List[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & set(expected)) / k


def calc_ndcg_at_k(retrieved: List[str], expected: List[str], k: int = 5) -> float:
    expected_set = set(expected)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, name in enumerate(retrieved[:k], start=1) if name in expected_set)
    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_model(label: str, search_fn: Callable[[str, int], List[str]], k: int = 5) -> Dict[str, float]:
    mrr_s, recall_s, prec_s, ndcg_s = [], [], [], []
    for case in test_cases:
        query = case["query"]
        expected = case["expected_names"]
        retrieved = search_fn(query, k)

        mrr_s.append(calc_mrr(retrieved, expected))
        recall_s.append(calc_recall_at_k(retrieved, expected, k))
        prec_s.append(calc_precision_at_k(retrieved, expected, k))
        ndcg_s.append(calc_ndcg_at_k(retrieved, expected, k))

    n = len(test_cases)
    return {
        "Model": label,
        "MRR": round(sum(mrr_s) / n, 4),
        f"Recall@{k}": round(sum(recall_s) / n, 4),
        f"Precision@{k}": round(sum(prec_s) / n, 4),
        f"nDCG@{k}": round(sum(ndcg_s) / n, 4),
    }


def make_search_fn(col, query_prefix: str = "") -> Callable[[str, int], List[str]]:
    def _search(query: str, top_k: int = 5) -> List[str]:
        q = f"{query_prefix}{query}" if query_prefix else query
        res = col.query(query_texts=[q], n_results=top_k)
        if not res or not res.get("metadatas") or len(res["metadatas"]) == 0:
            return []
        names = []
        for m in res["metadatas"][0]:
            if m and "recipe_name" in m:
                names.append(m["recipe_name"].strip())
            elif m and "title" in m:
                names.append(m["title"].strip())
        return names
    return _search


def load_st_fn(model_id: str):
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_id,
            trust_remote_code=True,
        )
    except TypeError:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_id,
        )


def save_results(results: List[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / "punch_small_models_leaderboard.csv"
    md_path = REPORT_DIR / "punch_small_models_leaderboard.md"

    fieldnames = ["Rank", "Model", "MRR", "Recall@5", "Precision@5", "nDCG@5"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, r in enumerate(results, start=1):
            writer.writerow({"Rank": rank, **r})

    lines = [
        "# ตารางเปรียบเทียบโมเดลขนาดเล็กกว่า BGE-M3 + โมเดลที่ทำไว้แล้ว",
        "",
        "| Rank | Model | MRR | Recall@5 | Precision@5 | nDCG@5 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for rank, r in enumerate(results, start=1):
        lines.append(
            f"| {rank} | {r['Model']} | {r['MRR']:.4f} | {r['Recall@5']:.4f} | {r['Precision@5']:.4f} | {r['nDCG@5']:.4f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nบันทึกไฟล์ผลลัพธ์ลง VS Code เรียบร้อยแล้วที่:\n- {csv_path}\n- {md_path}")


def main() -> None:
    print(f"กำลังโหลดข้อมูลจาก: {DOC_PATH}")
    documents = []
    with open(DOC_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                documents.append(json.loads(line))

    ids = [str(doc.get("id") or doc.get("doc_id") or i) for i, doc in enumerate(documents)]
    texts_raw = [extract_doc_text(doc) for doc in documents]
    metadatas = [{
        "recipe_name": str(doc.get("recipe_name") or doc.get("title") or "").strip(),
        "category": str(doc.get("category") or "").strip(),
        "meal_type": str(doc.get("meal_type") or "").strip(),
    } for doc in documents]
    total = len(ids)

    punch_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    orig_client = chromadb.PersistentClient(path=str(ORIG_CHROMA_PATH))

    SMALL_CANDIDATES = [
        {
            "label": "google/embeddinggemma-300m",
            "model_id": "google/embeddinggemma-300m",
            "col_name": "thai_recipes_emb_gemma_300m",
            "doc_prefix": "",
            "query_prefix": "",
            "batch_size": 32,
        },
        {
            "label": "ibm-granite/granite-embedding-278m-multilingual",
            "model_id": "ibm-granite/granite-embedding-278m-multilingual",
            "col_name": "thai_recipes_granite_278m",
            "doc_prefix": "",
            "query_prefix": "",
            "batch_size": 32,
        },
        {
            "label": "ibm-granite/granite-embedding-107m-multilingual",
            "model_id": "ibm-granite/granite-embedding-107m-multilingual",
            "col_name": "thai_recipes_granite_107m",
            "doc_prefix": "",
            "query_prefix": "",
            "batch_size": 64,
        },
        {
            "label": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "model_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "col_name": "thai_recipes_minilm",
            "doc_prefix": "",
            "query_prefix": "",
            "batch_size": 64,
        },
    ]

    all_results = []

    for item in SMALL_CANDIDATES:
        col_name = item["col_name"]
        model_id = item["model_id"]
        print(f"\n==========================================")
        print(f"กำลังประมวลผล: {item['label']} -> Collection: {col_name}")

        try:
            existing_col = punch_client.get_collection(name=col_name)
            if existing_col.count() == total:
                print(f"มีข้อมูลครบ {total} รายการใน {col_name} อยู่แล้ว ข้ามการสร้างซ้ำและประเมินผลทันที")
                emb_fn = load_st_fn(model_id)
                col = punch_client.get_collection(name=col_name, embedding_function=emb_fn)
                all_results.append(evaluate_model(item["label"], make_search_fn(col, item["query_prefix"])))
                continue
        except Exception:
            pass

        try:
            emb_fn = load_st_fn(model_id)
            col = punch_client.get_or_create_collection(
                name=col_name,
                embedding_function=emb_fn,
                metadata={"hnsw:space": "cosine"},
            )
            docs = [f"{item['doc_prefix']}{t}" for t in texts_raw] if item["doc_prefix"] else texts_raw
            bs = item["batch_size"]
            for i in range(0, total, bs):
                end_idx = min(i + bs, total)
                col.upsert(
                    ids=ids[i:end_idx],
                    documents=docs[i:end_idx],
                    metadatas=metadatas[i:end_idx],
                )
                print(f"ฝังเวกเตอร์ {col_name}: {end_idx}/{total}", end="\r")
            print(f"\nสร้าง {col_name} เสร็จสมบูรณ์ กำลังวัดผล...")
            all_results.append(evaluate_model(item["label"], make_search_fn(col, item["query_prefix"])))
        except Exception as exc:
            print(f"\nข้าม {item['label']} เนื่องจากติดปัญหาตอนโหลด/รัน: {exc}")

    # ดึงโมเดลที่ทำไว้ก่อนหน้านี้และมีข้อมูลครบทั้งหมดขึ้นมาร่วมเปรียบเทียบโดยไม่แตะต้องข้อมูลเดิม
    EXISTING_COMPARISONS = [
        {
            "label": "intfloat/multilingual-e5-large (Existing)",
            "model_id": "intfloat/multilingual-e5-large",
            "col_name": "thai_recipes_e5_large",
            "client": punch_client,
            "query_prefix": "query: ",
        },
        {
            "label": "BAAI/bge-m3 (Benchmark)",
            "model_id": "BAAI/bge-m3",
            "col_name": "thai_recipes_bge_m3",
            "client": punch_client,
            "query_prefix": "",
        },
        {
            "label": "intfloat/multilingual-e5-base (Baseline)",
            "model_id": "intfloat/multilingual-e5-base",
            "col_name": "thai_recipes",
            "client": orig_client,
            "query_prefix": "query: ",
        },
    ]

    for comp in EXISTING_COMPARISONS:
        try:
            col_check = comp["client"].get_collection(name=comp["col_name"])
            if col_check.count() == total:
                emb_fn = load_st_fn(comp["model_id"])
                col_ready = comp["client"].get_collection(name=comp["col_name"], embedding_function=emb_fn)
                all_results.append(evaluate_model(comp["label"], make_search_fn(col_ready, comp["query_prefix"])))
            else:
                print(f"หมายเหตุ: ข้าม {comp['label']} เพราะจำนวนข้อมูลใน {comp['col_name']} ยังไม่ครบ ({col_check.count()}/{total})")
        except Exception as exc:
            print(f"หมายเหตุ: ไม่พบ Collection {comp['col_name']} สำหรับ {comp['label']} ({exc})")

    all_results.sort(key=lambda x: x["MRR"], reverse=True)

    print("\n" + "=" * 96)
    print("LEADERBOARD เปรียบเทียบโมเดลขนาดเล็กกว่า BGE + โมเดลที่ทำไว้แล้ว (เรียงตาม MRR)")
    print("=" * 96)
    print(f"{'Rank':<4} | {'Model':<50} | {'MRR':>6} | {'Rec@5':>6} | {'Pre@5':>6} | {'nDCG@5':>6}")
    print("-" * 96)
    for rank, r in enumerate(all_results, start=1):
        print(
            f"{rank:<4} | "
            f"{r['Model']:<50} | "
            f"{r['MRR']:>6.4f} | "
            f"{r['Recall@5']:>6.4f} | "
            f"{r['Precision@5']:>6.4f} | "
            f"{r['nDCG@5']:>6.4f}"
        )
    print("=" * 96)

    if all_results:
        save_results(all_results)


if __name__ == "__main__":
    main()
