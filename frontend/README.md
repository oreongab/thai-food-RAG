# 🍲 Thai Food Recipe Search — Frontend & Web App Documentation

เอกสารแนะนำการใช้งานระบบหน้าเว็บสืบค้นสูตรอาหาร (Retrieval Web Interface) สำหรับโปรเจกต์ **thai-food-RAG**

---

## 🚀 วิธีเปิดใช้งานหน้าเว็บ (How to Run)

1. **เปิด Terminal แล้วเข้าไปที่โฟลเดอร์โปรเจกต์:**
   ```bash
   cd /Users/pathcharapisit/Desktop/nlp/thai-food-RAG
   ```

2. **สั่งรันเซิร์ฟเวอร์ด้วยคำสั่ง:**
   ```bash
   .venv/bin/python3 -m uvicorn backend.src.food_rag.api.app:app --host 127.0.0.1 --port 8000
   ```

3. **เปิดเว็บเบราว์เซอร์ (Chrome / Safari):**
   - เข้าไปที่ URL: 👉 **[http://localhost:8000](http://localhost:8000)**

---

## 📋 สิ่งที่ทำไปแล้วในปัจจุบัน (What Has Been Done)

ปัจจุบันระบบหน้าเว็บทำงานเป็น **Retrieval Web Application (Search Engine เพียวๆ 100% ยังไม่มีการต่อเข้ากับ LLM)**:

1. **การเชื่อมต่อ Backend & API (`backend/src/food_rag/api/app.py`):**
   - ใช้ FastAPI โหลด BM25 Index และ ChromaDB (Vector Store) เตรียมพร้อมในหน่วยความจำ
   - มี Endpoint ค้นหา `GET /api/search` ทำงานร่วมกับอัลกอริทึม **Hybrid Search (BM25 + Semantic Vector ด้วย Reciprocal Rank Fusion: RRF)**
   - ความเร็วในการค้นหาระดับเสี้ยววินาที (~20 มิลลิวินาทีต่อคำถาม)

2. **หน้าตาอินเทอร์เฟซผู้ใช้ (`frontend/src/index.html` & `app.js`):**
   - **Clean & Minimal Design:** ออกแบบสไตล์โมเดิร์น สบายตา ไม่รก ด้วย Tailwind CSS
   - **Search Bar:** ค้นหาได้ทั้งชื่อเมนูตรงตัว, รายการวัตถุดิบ (เช่น *"หมู น้ำผึ้ง เหล้าจีน"*), หรือความรู้สึก/รสชาติ (เช่น *"ของหวานเย็นสดชื่น"*)
   - **Category Filters:** ตัวกรอง 4 หมวดหมู่หลัก (`อาหารไทย`, `อาหารนานาชาติ`, `อาหารฟิวชั่น`, `อาหารทั่วไป`) จากคลังข้อมูลจริง 1,329 สูตร
   - **Recipe Cards:** แสดงชื่อเมนู, หมวดหมู่, วัตถุดิบหลัก, และมีปุ่มกดพับ/เปิดดูวิธีปรุงและขั้นตอนฉบับเต็ม พร้อม Citation อ้างอิงแหล่งที่มา
   - **LLM Standby Placeholder:** จัดวางแถบเมนูสำหรับผู้ช่วย AI ในอนาคตไว้เรียบร้อย โดยขึ้นสถานะชัดเจนว่า `[ยังไม่ได้เชื่อมต่อ]` และยังไม่มีการเรียกใช้งาน API ใดๆ

---

## 🔮 สิ่งที่ต้องทำต่อในอนาคต (Roadmap & Next Steps)

เมื่อต้องการพัฒนาเข้าสู่ **Phase 3 (Generation & Grounded LLM)**:

1. **เชื่อมต่อโมเดลภาษา (LLM Integration):**
   - นำเข้า LLM API (เช่น Typhoon, Gemini, หรือ OpenAI) ใน `backend/llm/grounded_answers.ipynb`
   - สร้าง Endpoint ใหม่ที่ Backend เช่น `POST /api/chat` หรือ `POST /api/summarize`

2. **Prompt Grounding & Guardrails:**
   - ส่งผลลัพธ์สูตรอาหารที่ค้นได้ (Context) ป้อนให้ LLM สรุปคำแนะนำ เปรียบเทียบวัตถุดิบที่มี/ขาด
   - ตั้ง System Prompt ควบคุมไม่ให้ AI มโนข้อมูล (No Hallucination) ห้ามประดิษฐ์เวลาหรือขั้นตอนที่ไม่มีในคลังสูตร

3. **เปิดใช้งานปุ่มผู้ช่วย AI บนหน้าเว็บ:**
   - เชื่อมปุ่ม *"ผู้ช่วยสรุปสูตรอาหาร (LLM)"* ใน `app.js` ให้ยิงเรียก Endpoint ของ LLM และแสดงผลข้อความสรุปแบบ Real-time / Streaming
