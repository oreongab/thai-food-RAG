# ผลการประเมิน RAG

โฟลเดอร์นี้เก็บผลหลังรันระบบจริง เช่นอันดับสูตร รายงาน nDCG@5, Pooled Recall@20 และ MRR@10 พร้อมเวอร์ชัน corpus และ configuration ที่ใช้

ชุดคำถามและข้อมูลสำหรับผู้ตรวจอยู่ที่ [evaluation/](../../evaluation/README.md) แยกจากรายงานผล:

- [คำถาม dev](../../evaluation/questions/dev.csv) และ [คำถาม test](../../evaluation/questions/test.csv) มีเพียง `ข้อ,คำถาม`
- ระดับความยากและ qrels อยู่ใน `evaluation/annotations/` และไม่ป้อนเข้าโมเดล
- ใช้ `backend/retrieval/04_evaluate_retrieval.ipynb` คำนวณจากผลค้นจริง โดยบันทึกผลแต่ละ run ที่นี่

03 จะสร้าง `runs/{dev,test}/{run_id}/` เมื่อเปิด `RUN_BATCH=True` ภายในมี `rankings_{bm25,dense,hybrid}.csv` และ `run_manifest.json` จากการค้นจริง 04 จะเพิ่ม `metrics.csv`, `per_query.csv` และ `evaluation.json` ใน run เดียวกัน ส่วนไฟล์สำหรับผู้ตรวจอยู่ที่ `evaluation/annotations/review_pool_{session}_{run_id}.csv` แยกจากรายงาน

review pool มีคำถามสำหรับให้คนอ่านประกอบการตรวจเท่านั้น ไม่ถูกป้อนกลับเข้า retriever หรือ LLM ผู้ตรวจกรอกคะแนน 0–3 และสถานะ approved; ค่าไม่ทราบคงว่าง/N/A ผลที่ใช้ร่างต้องมี label_mode=provisional_draft

ปัจจุบันยังไม่มีผล benchmark ของระบบจริง โค้ด notebook รอบ baseline ยังไม่ถูกรัน
