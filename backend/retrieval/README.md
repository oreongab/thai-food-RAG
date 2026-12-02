# Retrieval notebooks

Notebook ชุดนี้อธิบายเส้นทาง retrieval ที่ backend ใช้จริง เริ่มจากสูตรในคลัง แล้วค้นแบบ lexical ร่วมกับ Qdrant Cloud เพื่อส่งสูตรพร้อมที่มาให้ส่วนแชต ส่วน system prompt สำหรับ LLM อยู่ใน `backend/llm/grounded_answers.ipynb` และ `backend/src/food_rag/llm/`.

| ไฟล์ | หน้าที่ | สิ่งที่แสดง |
|---|---|---|
| `01_prepare_documents.ipynb` | อ่านสูตรและแบ่ง chunk ตามโครงสร้าง | จำนวนสูตร ขนาด chunk ตัวอย่างเอกสารและ manifest |
| `02_build_indexes.ipynb` | สร้าง BM25F และตรวจ dense index | คำที่ทำดัชนี embedding BGE-M3 ตัวอย่างและ Qdrant collection |
| `03_search_recipes.ipynb` | ค้นด้วยวิธี `guarded_qdrant_hybrid` ของ backend | คำตัดไทย ผล lexical, vector, คะแนน Qdrant และอันดับหลังรวม |
| `04_evaluate_retrieval.ipynb` | วัดอันดับที่ 03 บันทึก | Precision, Recall, nDCG และ MRR @1/@3/@5/@10/@20/@100 แยก dev/test และประเภทคำถาม |
| `05_compare_retrieval.ipynb` | เปรียบเทียบผลที่บันทึกไว้ | ตารางและกราฟ lexical เดิมกับ hybrid ล่าสุดบน corpus คำถาม และป้ายเดียวกัน |

## วิธีรัน

ติดตั้ง dependencies ตาม README หลัก เปิด Jupyter ด้วย kernel `.venv` แล้วรัน 01 → 02 → 03 → 04 → 05 ตามลำดับ จากภายใน repository โดยตั้ง Qdrant URL, API key และสถานะ Free Tier ใน `.env` ก่อน 02 และ 03. Notebook 02/03 ต้องเข้าถึง Qdrant Cloud และ BGE-M3 ONNX 8-bit ที่มีอยู่ใน cache; ไฟล์ weights ขนาด 569,694,530 bytes เคยได้รับอนุญาตให้ดาวน์โหลดแล้วและไม่ได้ถูกดาวน์โหลดใหม่อัตโนมัติ.

01 ใช้ tokenizer `intfloat/multilingual-e5-small` เฉพาะนับความยาวและแบ่ง chunk ให้ตรงกับ collection เดิม: ไม่เกิน 384 tokens และ overlap 64 tokens เฉพาะย่อหน้ายาว ส่วน embedding ทั้งคำถามและเอกสารของ index ใช้ `BAAI/bge-m3` ขนาด 1,024 มิติ. การสร้าง query vector ทำทีละคำถามเพื่อให้ตรงกับผลทดสอบ quantized ONNX.

02 สร้างไฟล์ `data/indexes/recipe_bm25f.json.gz` ใหม่ ส่วน BM25 ที่เว็บใช้ทำงานในหน่วยความจำ ไม่ใช้ SQLite. 02 ตรวจ collection ที่มีอยู่แบบอ่านอย่างเดียว **ไม่ได้สร้างหรืออัปโหลด dense collection ใหม่**; หาก corpus เปลี่ยนต้องเตรียม embeddings และสร้าง collection รุ่นใหม่ก่อนเปลี่ยน manifest อย่าเขียนทับ collection ที่ใช้งานอยู่.

03 เรียก `guarded_hybrid` ของ backend โดยตรง เก็บ 10 อันดับแรกของ lexical แล้วผสาน dense 20 อันดับด้วย RRF k=60 หลังตรวจข้อจำกัด ส่วนกรณีชื่อสูตรตรงหรือ pair-with บางกรณีใช้ lexical ตาม implementation. บันทึกอันดับและ fingerprint ใน `reports/evaluation/search_runs/` ก่อนเปิดป้าย; 04 ตรวจ fingerprint แล้วบันทึกผลใน `reports/evaluation/notebook_runs/`. ผล @100 เป็นอันดับ retrieval ก่อนตัวกรองเพิ่มเติมของ `/api/chat`.

05 ตรวจ checksum ของคำถาม ป้าย วิธีให้คะแนนและ corpus ก่อนเปรียบเทียบเมื่อมีผลเก่า ข้อมูลสูตรที่ยังไม่มีป้ายเป็น unknown: precision เป็น lower bound, recall นับ positive ที่รู้จัก และ nDCG ให้ unknown เป็น gain 0. ชุด test เคยถูกใช้ระหว่างพัฒนา จึงยังไม่ใช่ holdout ที่เป็นอิสระ. ผลการทดลองอยู่ใน `reports/evaluation/` ของเครื่องที่รัน และไม่ได้เผยแพร่พร้อม repository หากไม่มีผลเก่า Notebook 05 จะแสดงผล hybrid ล่าสุดอย่างเดียว.
