# Python runtime packages

แพ็กเกจนี้คือโค้ดที่ FastAPI และ Notebook นำเข้าใช้ร่วมกัน ไม่ใช่ที่เก็บการทดลอง retrieval แต่ละวิธี

| Package | หน้าที่ |
|---|---|
| `search/` | โหลดคลังและ index, ค้น lexical/dense/hybrid, แปลข้อจำกัด และตรวจหลักฐานของสูตร |
| `chat/` | เก็บบริบทการสนทนาและความต้องการที่ผู้ใช้บอกไว้ |
| `llm/` | เรียก LLM และตรวจคำตอบที่ยึดตามสูตรอ้างอิง; ข้อความ prompt และตัวช่วยอยู่รวมใน `llm/prompts.py` |
| `storage/` | เชื่อม Qdrant dense index และ SQLite BM25 postings |
| `providers/` | adapter ติดต่อผู้ให้บริการ LLM (เช่น Typhoon) |
| `api/` | FastAPI เชื่อม runtime กับหน้าเว็บ; ข้อความตอบกลับอยู่ใน `api/messages.py` |

Notebook ใน `backend/retrieval/` เป็นที่แก้และรัน workflow ทดลอง `prepare → build → search → evaluate → compare` ส่วน Python runtime ที่นี่จำเป็นต่อ API และเป็น implementation ร่วมที่ Notebook นำเข้า ไม่ควรคัดลอก logic เดียวกันไปเขียนซ้ำใน notebook

การเปลี่ยนชื่อ package หรือ signature ใน runtime ต้องตรวจจุดเรียกจาก API, Notebook และ tests ก่อน เพราะหน้าเว็บใช้ retrieval runtime นี้โดยตรง
