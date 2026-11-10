# Roadmap

ลำดับงานออกแบบสำหรับพัฒนา Thai Food RAG ตั้งแต่ข้อมูลไปจนถึงการประเมิน โดยแต่ละระยะต้องเพิ่มหลักฐานและผลวัดก่อนขยายความสามารถ

## ระยะข้อมูล (Phase 0–1)

- จัดโครง repo, notebooks, schema ภาษาไทย, taxonomy และ manifest
- เก็บ source revisions พร้อม checksum; แปลง PyThaiNLP, ChokF และ Wikibooks ไทย/อังกฤษ
- แปลคู่ภาษาอังกฤษเป็นไทยแบบตรวจย้อนกลับได้; แยก structural check ออกจาก human review
- ตรวจฟิลด์ว่าง, ชื่อซ้ำ, รายการไม่ครบ, provenance และความทำซ้ำได้
- ส่งออก CSV 3 หมวด + metadata 5 ชุด + quality reports

คลังจากแหล่งข้อมูลและคำแปลมี 1,254 สูตร และผู้ใช้อนุญาตให้เพิ่มสูตร mockup ภาษาไทย 50 รายการในหมวดอาหารทั่วไปเพื่อทำต้นแบบ รวม 1,304 แถวปัจจุบัน โดย mockup ทุกแถวระบุว่ายังไม่ได้ตรวจโดยมนุษย์หรือทดลองทำและต้องคงป้ายนี้เมื่อทดลอง retrieval ส่วน Wikibooks อังกฤษเป็นเพียงตัวอย่าง ไม่ครอบคลุมทั้งหมวด เป้าหมาย 3,000–5,000 เป็นเป้าหมาย coverage ระยะยาว; การเพิ่มแหล่งจริงต้องยืนยันสิทธิ์และแปล/ตรวจได้ ไม่ใช้ mockup แทนข้อมูลที่ผ่านการยืนยัน

## Phase 2 — NLP retrieval baseline

- สร้าง query–recipe relevance set: ภาษาไทย 300 ข้อ (dev 200 / held-out test 100)
- ทดลอง Thai tokenization, BM25, dense embeddings และ hybrid rank fusion
- ทดลองพจนานุกรมวัตถุดิบ, structured filtering และ ingredient matching
- เปรียบเทียบระดับสูตรกับ chunks ตาม field/ขั้นตอน; เลือกจาก Recall@k, nDCG/MRR, ingredient F1 และ citation correctness
- ตรึง model revision, preprocessing, tokenizer และ index manifest; ยังไม่เลือก vector database หาก flat index เพียงพอ

## Phase 3 — LLM และ API

- ระบุ request/response contract และ provider interface
- เลือก text generation provider หลังตรวจราคา, privacy, terms และ rate limits
- สร้าง API สำหรับค้นสูตร/ดูรายละเอียด/chat; ตรวจ input และรักษา source IDs
- ตรวจ groundedness: ไม่แต่งเวลา ปริมาณ ขั้นตอน หรือข้อมูลสุขภาพ

## Phase 4 — Web UI

- พัฒนา UI ภาษาไทย รองรับวัตถุดิบที่มี/ข้อห้าม/ความชอบ และการเปิดดูสูตรเต็ม
- แสดงของที่ตรง/ขาด, ข้อมูลที่ไม่ทราบ, วิธีทำและ source links
- รองรับผลไม่พบ ข้อมูลไม่พอ และคำถามต่อเนื่อง โดยไม่ล้างข้อห้ามของผู้ใช้

## Phase 5 — Evaluation และ iteration

- ประเมิน retrieval, ingredient precision/recall/F1, violation rate, citation correctness และ unsupported claims
- ทดลอง UX/latency/ค่าใช้จ่ายจากการวัดจริง
- ปรับ dataset, synonym dictionary, ranking และ answer contract จากข้อผิดพลาดที่พบ
- บันทึกผลใน `reports/evaluation/`; แยก dev tuning จาก held-out test

## Phase 6 — การเตรียมใช้งาน

- ตรวจสิทธิ์แหล่งสูตรและ attribution อีกครั้งก่อนเผยแพร่/ให้บริการ
- จัดการ secret และข้อมูลผู้ใช้ฝั่ง backend; ไม่บันทึก key หรือข้อมูลละเอียดอ่อนใน logs
- ทำ deployment, monitoring, error handling และคู่มือเดโมหลัง end-to-end flow ผ่านการตรวจรับ
