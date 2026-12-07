# รันแอปด้วย Docker

Docker Compose เปิด FastAPI และหน้าเว็บที่ `http://127.0.0.1:8000` ใน container เดียวกัน ตัว API เสิร์ฟไฟล์หน้าเว็บให้โดยตรง จึงไม่ต้องเปิด frontend server แยก Image ใช้ PyTorch CPU wheel และ ONNX CPU runtime ให้ตรงกับเครื่อง Apple Silicon; ขั้น build ปรับเฉพาะสำเนา manifest ใน image ให้บันทึก suffix ของ wheel ที่ติดตั้งจริง

## สิ่งที่ต้องมี

- Docker Desktop หรือ Docker Engine ที่เปิดใช้งานอยู่
- ไฟล์ `.env` ที่ root ซึ่งตั้งค่า `QDRANT_URL`, `QDRANT_API_KEY` และ `QDRANT_CLOUD_FREE_CONFIRMED=true` ให้ตรงกับ collection ใน `backend/retrieval/index_manifest.json`; `OPENTYPHOON_API_KEY` เป็นตัวเลือกสำหรับคำตอบจาก LLM
- artifacts ที่เตรียมไว้ตาม README ได้แก่ `backend/retrieval/documents.jsonl`, `chunks.jsonl`, `lexical_bge_m3_*.json`, `data/indexes/recipe_bm25f.json.gz` และ cache ของ BGE-M3 ใน `backend/retrieval/model_cache/`

ถ้า checkout ใหม่ยังไม่มี artifacts ให้ทำขั้นเตรียมคลังและสร้างดัชนีใน README ก่อน Compose จะตรวจข้อมูลจาก manifest และหยุด startup เมื่อไฟล์หรือ Qdrant collection ไม่ตรงกัน

## เริ่มใช้งาน

```sh
docker compose up --build -d
docker compose ps
docker compose logs -f app
```

เมื่อ container แสดงสถานะ `healthy` ให้เปิดหน้าเว็บที่ `http://127.0.0.1:8000` และตรวจ `http://127.0.0.1:8000/api/health` การเริ่มครั้งแรกอาจใช้เวลาสักครู่ระหว่างโหลด runtime และตรวจ collection; log ของแอประบุสาเหตุหาก startup ไม่ผ่าน

หยุดแอปโดยเก็บข้อมูลเดิมไว้:

```sh
docker compose down
```

## ต้องรัน database เพิ่มหรือไม่

ไม่ต้องเพิ่ม database container สำหรับค่าปัจจุบัน สูตรต้นทางอ่านจาก Markdown ใน image, BM25F อ่านจากไฟล์ index ในเครื่อง และ dense vectors อยู่ใน Qdrant Cloud ที่ตั้งค่าไว้ใน `.env` ส่วน `data/indexes/recipe_bm25f.json.gz` เป็นไฟล์ index ที่สร้างซ้ำได้ ไม่ใช่ฐานข้อมูลบริการที่ต้องเปิดค้าง

Compose ส่ง `.env` เข้า container ตอนรัน แต่ `.dockerignore` กัน `.env` ออกจาก image และไม่เพิ่มบริการ Qdrant ภายในเครื่อง ตัวแปร `PYTHAINLP_DATA` ถูกชี้ไปยัง named volume ของ container แทน host path ที่อยู่ใน `.env` หากภายหลังเปลี่ยน `QDRANT_URL` เป็น Qdrant ในเครื่อง จะต้องเพิ่มบริการ Qdrant เองหรือแก้ Compose และเปลี่ยน URL ให้ container เข้าถึง host ได้

`GET /api/health` แสดงสถานะ API และโหมดที่ตั้งไว้ แต่ไม่ probe Qdrant ซ้ำทุก request; การเชื่อมต่อและตรวจ collection ทำระหว่าง startup ของแอป
