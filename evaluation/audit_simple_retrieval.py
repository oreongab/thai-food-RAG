"""ตรวจอันดับสูตรด้วยเวกเตอร์ BGE-M3 ในเครื่อง ไม่เรียกบริการภายนอก.

รันจากราก repository: HF_HUB_OFFLINE=1 RETRIEVAL_MODE=lexical \
    RETRIEVAL_WEB_MODE=guarded_hybrid python evaluation/audit_simple_retrieval.py

โหมด local ใช้เวกเตอร์เดียวกับ manifest; ผลนี้ไม่วัดความถูกต้องของ Qdrant หรือ LLM.
"""

from unittest.mock import patch

from food_rag.api import app


QUERIES = (
    ("อยากได้เมนูทำง่ายๆใช้วัตถุดิบน้อยๆ", "simple"),
    ("ขออาหารที่ทำง่ายสำหรับมือใหม่", "simple"),
    ("อยากทำเมนูที่มีเครื่องปรุงไม่มาก", "simple"),
    ("อยากทำของหวานที่มีส่วนผสมไม่เยอะ", "simple"),
    ("มีไข่กับข้าวทำอะไรได้บ้าง", "standard"),
    ("ขอเมนูไข่เจียวหมูสับ", "standard"),
)


def summarize(engine, keys):
    result = []
    for key in keys[:5]:
        document = engine.documents_by_key[key]
        ingredients, _ = engine.recipe_sections(document)
        count = sum(line.strip().startswith(("-", "*", "•")) for line in ingredients.splitlines())
        result.append((document["title"], count))
    return result


def main():
    engine, _ = app.catalog()
    original = engine.search_dense
    with patch.object(engine, "search_dense",
                      side_effect=lambda vector, local, limit: original(vector, local=True, limit=limit)):
        for question, search_type in QUERIES:
            baseline = app.guarded_hybrid(engine, question, local=True)
            current = [key for key, _ in app.find_documents(engine, question, top_k=100, search_type=search_type)]
            print(f"\nคำถาม: {question}\nเดิม: {summarize(engine, baseline)}\nปัจจุบัน: {summarize(engine, current)}")


if __name__ == "__main__":
    main()
