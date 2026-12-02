# Evaluation review tools

เครื่องมือสร้างคิวทบทวนและเปรียบเทียบป้ายกำกับอยู่ในโฟลเดอร์นี้ แยกจาก retrieval runners เพื่อไม่ให้ qrels หรือคะแนนจากผู้ตรวจไหลเข้า search ระหว่างรัน

- `blind_review_queue.py`, `deep_review_queue.py`: สร้างคิวที่ซ่อนอันดับ/วิธีค้นตาม workflow ที่ระบุ
- `reviewed_pool_comparison.py`: โหลด review snapshot และตรวจหลักฐาน/คะแนน

Notebook 04 อ่าน annotations หลังได้ rankings แล้วเท่านั้น ไฟล์คำถามที่ส่งเข้า retriever มีเพียง `ข้อ,คำถาม`
