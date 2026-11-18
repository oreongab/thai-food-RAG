# ผลการประเมิน RAG

โฟลเดอร์นี้ใช้เก็บผล retrieval rankings, metrics และ latency หลังมี ground truth ที่ผ่านการตรวจแล้ว

ชุดคำถามและข้อมูลตั้งต้นอยู่ที่ [evaluation/](../../evaluation/README.md):

- [คำถาม dev](../../evaluation/questions/dev.csv) และ [คำถาม test](../../evaluation/questions/test.csv)
- ระดับความยากและ qrels อยู่ใน `evaluation/annotations/`; qrels dev 2,197 คู่และ test 111 คู่ผ่าน AI review หนึ่งรอบ (`Codex (AI)`) แล้ว แต่ยังไม่ใช่ฉันทามติผู้ตรวจมนุษย์และยังเป็น seed pool ที่ไม่ครอบคลุมทั้ง corpus
- ใช้ `backend/retrieval/04_evaluate_retrieval.ipynb` คำนวณจาก rankings ที่ได้จาก notebook 03

## สถานะปัจจุบัน

ยังไม่มีผล benchmark ที่ถือเป็น ground truth evaluation ได้ ผล dev, rankings, metrics, latency และกราฟจาก run ก่อนจัดทำ ground truth ถูกถอนและลบแล้ว จากนั้นสร้าง local dev review pool คืนจาก cached retrieval artifacts เพื่อทำ annotation: ครบ 2,195 คู่แล้ว แต่ `review_status=pending` และยังต้องตรวจ pool นี้ก่อนใช้เป็น benchmark ส่วน seed qrels dev 2,197 คู่และ test 111 คู่ผ่าน AI review หนึ่งรอบ (`Codex (AI)`) แล้ว แต่ไม่ใช่ฉันทามติจากผู้ตรวจมนุษย์ test split ยังไม่มี retrieval run และ qrels test ยังต้องขยายด้วย candidate ที่ได้จาก run ก่อนสรุป metric ไฟล์ review pool ถูกละเว้นจาก Git

หลัง human review ให้ตรวจว่ารายการ candidate ตรงกับ dev run ที่จะใช้ (pool ที่สร้างคืนอาจต่างจาก Qdrant approximate ranking) แล้วค่อยรัน retrieval batch บน dev และ evaluator 04 ใหม่
