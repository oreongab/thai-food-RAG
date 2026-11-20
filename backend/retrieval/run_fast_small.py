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
MASTER_CSV = REPORT_DIR / "punch_all_models_leaderboard.csv"
MASTER_MD = REPORT_DIR / "punch_all_models_leaderboard.md"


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


def evaluate_model(label: str, search_fn: Callable[[str, int], List[str]], k: int = 5) -> Dict[str, object]:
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


def load_previous_results() -> Dict[str, Dict[str, object]]:
    merged: Dict[str, Dict[str, object]] = {}
    if not REPORT_DIR.exists():
        return merged

    for csv_file in sorted(REPORT_DIR.glob("*.csv")):
        try:
            with open(csv_file, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    model_name = (row.get("Model") or "").strip()
                    if not model_name:
                        continue
                    merged[model_name] = {
                        "Model": model_name,
                        "MRR": float(row.get("MRR", 0.0)),
                        "Recall@5": float(row.get("Recall@5", 0.0)),
                        "Precision@5": float(row.get("Precision@5", 0.0)),
                        "nDCG@5": float(row.get("nDCG@5", 0.0)),
                    }
        except Exception:
            continue
    return merged


def save_master_results(new_results: List[Dict[str, object]]) -> List[Dict[str, object]]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    by_model = load_previous_results()
    for item in new_results:
        by_model[str(item["Model"])] = item

    combined = sorted(by_model.values(), key=lambda x: float(x["MRR"]), reverse=True)

    fieldnames = ["Rank", "Model", "MRR", "Recall@5", "Precision@5", "nDCG@5"]
    with open(MASTER_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, r in enumerate(combined, start=1):
            writer.writerow({
                "Rank": rank,
                "Model": r["Model"],
                "MRR": f"{float(r['MRR']):.4f}",
                "Recall@5": f"{float(r['Recall@5']):.4f}",
                "Precision@5": f"{float(r['Precision@5']):.4f}",
                "nDCG@5": f"{float(r['nDCG@5']):.4f}",
            })

    lines = [
        "# ตารางรวมผลเปรียบเทียบ Embedding Models ทั้งหมด",
        "",
        "| Rank | Model | MRR | Recall@5 | Precision@5 | nDCG@5 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for rank, r in enumerate(combined, start=1):
        lines.append(
            f"| {rank} | {r['Model']} | {float(r['MRR']):.4f} | {float(r['Recall@5']):.4f} | {float(r['Precision@5']):.4f} | {float(r['nDCG@5']):.4f} |"
        )
    MASTER_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nบันทึกรีพอร์ตกลางเรียบร้อยที่:\n- {MASTER_CSV}\n- {MASTER_MD}")
    return combined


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

    TARGETS = [
        {
            "label": "ibm-granite/granite-embedding-107m-multilingual",
            "model_id": "ibm-granite/granite-embedding-107m-multilingual",
            "col_name": "thai_recipes_granite_107m",
            "query_prefix": "",
            "batch_size": 64,
        },
        {
            "label": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "model_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "col_name": "thai_recipes_minilm",
            "query_prefix": "",
            "batch_size": 64,
        },
    ]

    run_results: List[Dict[str, object]] = []

    for item in TARGETS:
        col_name = item["col_name"]
        model_id = item["model_id"]
        print(f"\n==========================================")
        print(f"กำลังประมวลผล: {item['label']} -> Collection: {col_name}")

        try:
            existing = punch_client.get_collection(name=col_name)
            if existing.count() == total:
                print(f"มีข้อมูลครบ {total} รายการใน {col_name} อยู่แล้ว ข้ามการสร้างซ้ำและวัดผลทันที")
                emb_fn = load_st_fn(model_id)
                col = punch_client.get_collection(name=col_name, embedding_function=emb_fn)
                run_results.append(evaluate_model(item["label"], make_search_fn(col, item["query_prefix"])))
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
            bs = item["batch_size"]
            for i in range(0, total, bs):
                end_idx = min(i + bs, total)
                col.upsert(
                    ids=ids[i:end_idx],
                    documents=texts_raw[i:end_idx],
                    metadatas=metadatas[i:end_idx],
                )
                print(f"ฝังเวกเตอร์ {col_name}: {end_idx}/{total}", end="\r")
            print(f"\nสร้าง {col_name} เสร็จสมบูรณ์ กำลังวัดผล...")
            run_results.append(evaluate_model(item["label"], make_search_fn(col, item["query_prefix"])))
        except Exception as exc:
            print(f"\nข้าม {item['label']} เนื่องจากติดปัญหา: {exc}")

    # รวมผลของตัวเทียบหลักที่มีอยู่ครบด้วย
    for comp in [
        ("intfloat/multilingual-e5-large", "intfloat/multilingual-e5-large", "thai_recipes_e5_large", punch_client, "query: "),
        ("BAAI/bge-m3", "BAAI/bge-m3", "thai_recipes_bge_m3", punch_client, ""),
        ("intfloat/multilingual-e5-base", "intfloat/multilingual-e5-base", "thai_recipes", orig_client, "query: "),
    ]:
        label, mid, cname, cli, qpref = comp
        try:
            c = cli.get_collection(name=cname)
            if c.count() == total:
                fn = load_st_fn(mid)
                c_ready = cli.get_collection(name=cname, embedding_function=fn)
                run_results.append(evaluate_model(label, make_search_fn(c_ready, qpref)))
        except Exception:
            pass

    combined = save_master_results(run_results)

    print("\n" + "=" * 96)
    print("LEADERBOARD รวมทุกโมเดล (เรียงตาม MRR)")
    print("=" * 96)
    print(f"{'Rank':<4} | {'Model':<50} | {'MRR':>6} | {'Rec@5':>6} | {'Pre@5':>6} | {'nDCG@5':>6}")
    print("-" * 96)
    for rank, r in enumerate(combined, start=1):
        print(
            f"{rank:<4} | "
            f"{r['Model']:<50} | "
            f"{float(r['MRR']):>6.4f} | "
            f"{float(r['Recall@5']):>6.4f} | "
            f"{float(r['Precision@5']):>6.4f} | "
            f"{float(r['nDCG@5']):>6.4f}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
