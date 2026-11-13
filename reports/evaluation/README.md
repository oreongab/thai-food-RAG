# ผลการประเมิน RAG

โฟลเดอร์นี้เก็บผลหลังรันระบบจริง เช่นอันดับสูตร รายงาน nDCG@5, Pooled Recall@20 และ MRR@10 พร้อมเวอร์ชัน corpus และ configuration ที่ใช้

ชุดคำถามและข้อมูลสำหรับผู้ตรวจอยู่ที่ [evaluation/](../../evaluation/README.md) แยกจากรายงานผล:

- [คำถาม dev](../../evaluation/questions/dev.csv) และ [คำถาม test](../../evaluation/questions/test.csv) มีเพียง `ข้อ,คำถาม`
- ระดับความยากและ qrels อยู่ใน `evaluation/annotations/` และไม่ป้อนเข้าโมเดล
- ใช้ `backend/retrieval/04_evaluate_retrieval.ipynb` คำนวณจากผลค้นจริง โดยบันทึกผลแต่ละ run ที่นี่

ปัจจุบันยังไม่มีผล benchmark ของระบบจริง ตัวอย่างคำนวณในโน้ตบุ๊กเป็นการตรวจสูตร metric เท่านั้น
