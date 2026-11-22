"""
สคริปต์สำหรับดาวน์โหลดโมเดล BAAI/bge-m3 และ BAAI/bge-reranker-v2-m3 ลง Hugging Face cache
"""
import sys
import time

print("=" * 60)
print("1. กำลังดาวน์โหลดและเตรียมโมเดล BAAI/bge-m3...")
print("=" * 60)
start = time.time()
from sentence_transformers import SentenceTransformer, CrossEncoder

embed_model = SentenceTransformer("BAAI/bge-m3")
print(f"✅ BAAI/bge-m3 พร้อมใช้งานแล้ว! (ใช้เวลา {time.time() - start:.2f} วินาที)")

print("\n" + "=" * 60)
print("2. กำลังดาวน์โหลดและเตรียมโมเดล BAAI/bge-reranker-v2-m3...")
print("=" * 60)
start = time.time()
reranker_model = CrossEncoder("BAAI/bge-reranker-v2-m3")
print(f"✅ BAAI/bge-reranker-v2-m3 พร้อมใช้งานแล้ว! (ใช้เวลา {time.time() - start:.2f} วินาที)")

print("\n🎉 ดาวน์โหลดโมเดลทั้งสองสำเร็จเรียบร้อย พร้อมสำหรับ Phase 2!")
