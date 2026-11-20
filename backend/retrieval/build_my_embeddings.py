import json
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent

DOC_PATH = PROJECT_ROOT / "data" / "processed" / "recipes_documents.jsonl"
if not DOC_PATH.exists():
    DOC_PATH = CURRENT_DIR / "chunks.jsonl"

CHROMA_PATH = CURRENT_DIR / "punch_vector_db"


def extract_doc_text(doc: dict) -> str:
    page_content = (doc.get("page_content") or "").strip()
    if page_content:
        return page_content

    # Fallback กรณี page_content ว่าง ให้ประกอบจากฟิลด์ย่อย
    parts = []
    for key in ["recipe_name", "category", "meal_type", "intro", "ingredients", "prep", "instructions"]:
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n".join(parts)


print(f"กำลังโหลดข้อมูลจาก: {DOC_PATH}")
documents = []
with open(DOC_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            documents.append(json.loads(line))

ids = [str(doc.get("id") or doc.get("doc_id") or i) for i, doc in enumerate(documents)]
texts = [extract_doc_text(doc) for doc in documents]
metadatas = [{
    "recipe_name": str(doc.get("recipe_name") or doc.get("title") or "").strip(),
    "category": str(doc.get("category") or "").strip(),
    "meal_type": str(doc.get("meal_type") or "").strip(),
} for doc in documents]

non_empty = sum(1 for t in texts if t.strip())
total = len(ids)
print(f"โหลดข้อมูลทั้งหมด: {total} รายการ (มีข้อความพร้อมฝัง: {non_empty} รายการ)")

MODELS_TO_BUILD = [
    {
        "name": "BAAI/bge-m3",
        "collection_name": "thai_recipes_bge_m3"
    },
    {
        "name": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "collection_name": "thai_recipes_mpnet"
    }
]

chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))

for item in MODELS_TO_BUILD:
    model_name = item["name"]
    col_name = item["collection_name"]
    print(f"\n==========================================")
    print(f"กำลังสร้าง Collection ใหม่: {col_name}")
    print(f"กำลังโหลดโมเดล: {model_name}...")

    try:
        chroma_client.delete_collection(name=col_name)
    except Exception:
        pass

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model_name
    )

    collection = chroma_client.get_or_create_collection(
        name=col_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    batch_size = 32
    for i in range(0, total, batch_size):
        end_idx = min(i + batch_size, total)
        collection.upsert(
            ids=ids[i:end_idx],
            documents=texts[i:end_idx],
            metadatas=metadatas[i:end_idx]
        )
        print(f"กำลังบันทึก {col_name}: {end_idx}/{total} รายการ", end="\r")
    print(f"\nสร้าง {col_name} เสร็จสมบูรณ์!")
