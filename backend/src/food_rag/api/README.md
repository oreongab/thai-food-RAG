# Backend API

API นี้ให้บริการ retrieval เท่านั้น ยังไม่ต่อ LLM และอ่านเฉพาะ index ที่สร้างจาก `dataset/` ไม่เปิด `docs/` หรือ `reports/` เป็นข้อมูลค้นคืน

รันจาก root หลังสร้าง index แล้ว:

```sh
QDRANT_PATH=backend/retrieval/qdrant_storage_local \
  uvicorn food_rag.api.app:app --app-dir backend/src --reload
```

Endpoints:

- `GET /health` ตรวจความพร้อมของ index
- `GET /search?q=ไข่กับข้าว&mode=hybrid&limit=5` ค้นสูตรและคืนเนื้อหาเต็มพร้อม citation

`mode` รองรับ `bm25`, `dense` และ `hybrid` ค่าเริ่มต้นคือ `hybrid`

API ที่วางแผนไว้ ได้แก่ ค้นสูตรจากวัตถุดิบหรือชื่อเมนู รายละเอียดสูตร และคำตอบที่ยึดสูตรซึ่งค้นได้ เก็บ LLM key ไว้ฝั่ง backend เท่านั้น
