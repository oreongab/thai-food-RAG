# สถาปัตยกรรมโครงการ

## ภาพรวมระบบเป้าหมาย

```mermaid
flowchart TD
    A[แหล่งข้อมูลและ raw] --> B[Ingest / normalize / translate]
    B --> C[Deduplication + quality review]
    C --> D[CSV สูตรหลัก 3 หมวด]
    C -. ตรวจ provenance/คุณภาพเท่านั้น .-> M[metadata CSV]
    D --> E[Recipe documents / chunks]
    E --> F[Lexical index]
    E --> G[Dense index]
    Q[คำถามภาษาไทย] --> Q1[วิเคราะห์เจตนาและข้อจำกัด]
    Q1 --> F
    Q1 --> G
    Q1 --> H[Structured ingredient filters]
    F --> I[Hybrid ranking]
    G --> I
    H --> I
    I --> J[Recipe IDs + provenance]
    J --> K[LLM provider interface]
    K --> L[Backend API]
    L --> M[Frontend ภาษาไทย]
    D -. source of truth .-> J
```

ระบบแยกความจริงของสูตรออกจากผลค้นและข้อความที่ LLM เรียบเรียง `dataset/` เป็น source of truth สำหรับสูตร; index สร้างซ้ำได้จาก CSV และไม่เป็นแหล่งข้อมูลเพียงแห่งเดียว

## Data pipeline

1. อ่าน source ตาม revision และ license ที่บันทึกใน resources/manifest
2. เก็บ raw แบบไม่แก้ไขไว้ใน `data/raw/` (local, Git ignored)
3. แปลง field รวม/แยกให้เป็น schema ภาษาไทยเดียวกันและคง record IDs/source refs
4. ตรวจ required fields, จำนวน/หน่วยที่มีหลักฐาน, encoding, exact-name duplicates และ candidate ชื่อใกล้เคียง
5. เลือกหนึ่งสูตรตัวแทนต่อชื่อเมนูซ้ำโดยไม่ผสมวิธีทำ; เก็บ source references และ migration map
6. ส่งออก CSV 3 หมวด, metadata 5 ชุด, quality report และ source manifest

เวลา จำนวนเสิร์ฟ อุปกรณ์ และคุณลักษณะเฉพาะมีเฉพาะเมื่อแหล่งระบุ ไม่เติมค่า sparse ด้วยค่าเดาหรือศูนย์ ส่วนกฎแพ้อาหารเป็น candidate matching เท่านั้น ไม่รับรองความปลอดภัย

## Recipe corpus และ metadata

CSV หลักแบ่งเป็นอาหารทั่วไป อาหารไทย และอาหารนานาชาติ ใช้ 6 คอลัมน์เดียวกัน; หนึ่งสูตรอยู่ในหมวดหลักหนึ่งแห่ง `รหัสสูตร` ใช้เชื่อม metadata และผลค้นกลับไปยังสูตรเต็ม Metadata แยกวัตถุดิบรายสูตร คุณลักษณะ แหล่งอ้างอิง พจนานุกรมวัตถุดิบ และกฎข้อจำกัด โดย metadata tables มีไว้ตรวจ provenance/คุณภาพและไม่จำเป็นต้องโหลดเข้า RAG baseline ซึ่งใช้ CSV สูตรหลักและ source URL/ID ที่มีในแต่ละแถว

## Retrieval และ NLP

เริ่ม baseline หนึ่งสูตรต่อ document ก่อน เพราะขอบเขตสูตรใน CSV ชัดและ citation ง่าย หากสูตรยาวหรือการดึงขั้นตอนไม่ดีจึงเปรียบเทียบ chunk ตาม field/ขั้นตอน ทุก chunk เก็บ recipe ID และ source refs

- lexical retrieval: Thai tokenization (PyThaiNLP `newmm`) และ BM25
- dense retrieval: benchmark embedding ที่รองรับภาษาไทย เช่น multilingual E5-small และ BGE-M3
- hybrid retrieval: รวมอันดับ lexically/dense แล้วรวมด้วย recipe ID
- structured filtering: เทียบวัตถุดิบของผู้ใช้กับข้อความในคอลัมน์ `วัตถุดิบ` ของ CSV สูตรหลัก; ดัชนี semantic ไม่ใช่หลักฐานว่าสูตรมี ingredient และ baseline ไม่อ่าน metadata CSV
- evaluation: Recall@k, MRR/nDCG, ingredient F1, citation correctness และ unsupported claims

เริ่มจาก flat similarity/NumPy ได้หากขนาด corpus รองรับ การเลือก embedding, vector store และ framework ต้องอิงผล benchmark ภาษาไทย

## LLM, API และ frontend

หลัง retrieval ส่ง recipe IDs, เนื้อหาสูตร และ provenance ให้ provider interface เรียบเรียงคำตอบ LLM ต้องไม่สร้างปริมาณ เวลา วิธีทำ หรือข้อมูลสุขภาพที่ไม่มีหลักฐาน ตัวเลือก Typhoon 2.5 ต้องทบทวน terms/privacy/rate limits ก่อนเชื่อมต่อ; API key อยู่ฝั่ง backend เท่านั้น

Backend API จะเป็นชั้น validation และประสาน retrieval กับ provider; frontend ภาษาไทยจะแสดงเมนูที่ตรง วัตถุดิบที่มี/ขาด ขั้นตอน ข้อมูล unknown และ source links

## ขอบเขตของ notebooks

`backend/data/` เป็น pipeline ที่ทำงานจริงสำหรับการเตรียมข้อมูล ส่วน `backend/retrieval/`, `backend/llm/`, `backend/src/food_rag/api/` และ `frontend/src/` ระบุ input/output/วิธีที่จะทำใน phase ถัดไป ยังไม่มี vector index, search runtime, LLM calls, API endpoints หรือหน้าเว็บที่ทำงานจริง
