"""
สร้างดัชนีเวกเตอร์ ChromaDB ใหม่ด้วยโมเดล BAAI/bge-m3 (Collection: thai_recipes_bge)
"""
import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "recipes_documents.jsonl"
CHROMA_DIR = PROJECT_ROOT / "data" / "indexes" / "chroma_db"

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

print(f"กำลังโหลดข้อมูลจาก: {DATA_FILE}")
documents: List[Dict[str, Any]] = []
with open(DATA_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            documents.append(json.loads(line))
print(f"โหลดข้อมูลเรียบร้อย ทั้งหมด {len(documents)} สูตร")

print("\nกำลังโหลดโมเดล BAAI/bge-m3...")
embed_model = SentenceTransformer("BAAI/bge-m3")

client = chromadb.PersistentClient(path=str(CHROMA_DIR))

# ตั้งค่า Embedding Function สำหรับ Collection
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-m3"
)

# ลบ Collection เก่าถ้ามีเพื่อสร้างใหม่แบบสะอาด
try:
    client.delete_collection(name="thai_recipes_bge")
    print("ลบ Collection thai_recipes_bge เดิมเรียบร้อย")
except Exception:
    pass

collection = client.create_collection(
    name="thai_recipes_bge",
    embedding_function=embedding_fn,
    metadata={"hnsw:space": "cosine"}
)

ids = []
texts = []
metadatas = []

for doc in documents:
    ids.append(doc["id"])
    embed_text = (
        f"เมนู: {doc['recipe_name']} | หมวด: {doc['category']} | ประเภท: {doc['meal_type']}\n"
        f"วัตถุดิบ: {doc.get('ingredients', '')}\n"
        f"วิธีทำ: {doc.get('instructions', '')}"
    )
    texts.append(embed_text)
    metadatas.append({
        "recipe_name": doc["recipe_name"],
        "category": doc["category"],
        "meal_type": doc["meal_type"],
        "source": doc.get("metadata", {}).get("source", "")
    })

print(f"\nกำลังคำนวณ Embedding สำหรับ {len(texts)} สูตรด้วย BAAI/bge-m3...")
start_time = time.time()
embeddings = embed_model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)
print(f"คำนวณ Embedding เสร็จสิ้นในเวลา {time.time() - start_time:.2f} วินาที!")

print("\nกำลังบันทึกลง ChromaDB (thai_recipes_bge)...")
batch_size = 100
for i in range(0, len(ids), batch_size):
    end_i = min(i + batch_size, len(ids))
    collection.add(
        ids=ids[i:end_i],
        embeddings=embeddings[i:end_i].tolist(),
        documents=texts[i:end_i],
        metadatas=metadatas[i:end_i]
    )

print(f"🎉 สร้างดัชนี BGE-M3 สำเร็จเรียบร้อย! จำนวนข้อมูลใน Collection: {collection.count()}")
