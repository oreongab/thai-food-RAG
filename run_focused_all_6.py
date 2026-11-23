import os
import csv
import json
import subprocess
import sys
from pathlib import Path

# ปิดการต่อเน็ตไป HuggingFace เพื่อโหลดจาก local cache ได้ทันทีไม่ต้องรอ timeout
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer
import chromadb

# โหลด Mapping ชื่อเมนู -> recipe_key มาตรฐานของ Benchmark
title_to_key = {}
with open("backend/retrieval/documents.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            doc = json.loads(line)
            title_to_key[doc["title"].strip()] = doc["recipe_key"]

MODEL_CONFIGS = [
    ("intfloat/multilingual-e5-base", "data/indexes/chroma_db", "thai_recipes"),
    ("intfloat/multilingual-e5-large", "backend/retrieval/punch_vector_db", "thai_recipes_e5_large"),
    ("BAAI/bge-m3", "backend/retrieval/punch_vector_db", "thai_recipes_bge_m3"),
    ("ibm-granite/granite-embedding-107m-multilingual", "backend/retrieval/punch_vector_db", "thai_recipes_granite_107m"),
    ("sentence-transformers/LaBSE", "backend/retrieval/punch_vector_db", "thai_recipes_labse"),
    ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "backend/retrieval/punch_vector_db", "thai_recipes_minilm"),
]

questions_path = Path("evaluation/focused/questions.csv")
with questions_path.open(encoding="utf-8-sig") as f:
    questions = list(csv.DictReader(f))

output_dir = Path("reports/evaluation/focused_results")
output_dir.mkdir(parents=True, exist_ok=True)

ranking_files = []

for model_name, db_path, col_name in MODEL_CONFIGS:
    safe_name = model_name.replace("/", "_")
    output_csv = output_dir / f"ranking_{safe_name}.csv"
    ranking_files.append(str(output_csv))

    print(f"\n==================================================")
    print(f"กำลังรันโมเดล: {model_name}")
    print(f"DB: {db_path} | Collection: {col_name}")
    print(f"==================================================")

    model = SentenceTransformer(model_name)
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(name=col_name)

    output_rows = [["query_id", "rank", "recipe_key"]]

    for q in questions:
        qid = q["query_id"]
        q_text = q["question"]

        search_query = f"query: {q_text}" if "e5" in model_name else q_text
        query_emb = model.encode([search_query])[0].tolist()

        res = collection.query(
            query_embeddings=[query_emb],
            n_results=5,
            include=["metadatas"]
        )

        ids = res["ids"][0] if res and res.get("ids") else []
        metas = res["metadatas"][0] if res and res.get("metadatas") else []

        keys = []
        for idx, doc_id in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
            # ดึงชื่อเมนูจาก metadata หรือหลังเครื่องหมาย # ของ ID
            title = meta.get("recipe_name") or meta.get("title") or (doc_id.split("#")[-1] if "#" in doc_id else doc_id)
            key = title_to_key.get(title.strip(), doc_id)
            if key not in keys:
                keys.append(key)

        if not keys:
            output_rows.append([qid, 0, ""])
        else:
            for rank, key in enumerate(keys[:5], start=1):
                output_rows.append([qid, rank, key])

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(output_rows)

    print(f"บันทึกไฟล์ผลการค้นหาแล้วที่: {output_csv}")

print("\nกำลังคำนวณคะแนนด้วย evaluation/focused/evaluate.py ...\n")
cmd = [sys.executable, "evaluation/focused/evaluate.py"] + ranking_files
subprocess.run(cmd)
