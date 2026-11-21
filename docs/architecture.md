# สถาปัตยกรรมโครงการ

## ภาพรวม

```mermaid
flowchart LR
    RAW[แหล่งข้อมูลและ raw ในเครื่อง] --> PREP[ตรวจแหล่ง / normalize / แปล / deduplicate]
    PREP --> BOOK[คลัง Markdown ใน dataset/]
    BOOK --> DOCS[หนึ่งบทต่อหนึ่ง document]
    DOCS --> LEX[ค้นคำตรง: BM25 หลังตัดคำไทย]
    DOCS --> SEM[สร้าง dense vectors]
    SEM --> QDRANT[Qdrant: vector + payload index]
    QUERY[คำถามภาษาไทย] --> NLP[ปรับรูปคำ / ตัดคำ / แยก intent และข้อจำกัด]
    NLP --> LEX
    NLP --> QDRANT
    LEX --> RANK[รวมผลและจัดอันดับ]
    QDRANT --> RANK
    RANK --> EVIDENCE[สูตรที่พบ + ตำแหน่งบท]
    EVIDENCE --> LLM[LLM เรียบเรียงจากหลักฐาน]
    LLM --> API[Backend API]
    API --> UI[เว็บภาษาไทย]
    BOOK --> EVAL[ชุดประเมินการค้นและ context]
```

คลัง Markdown ใน `dataset/` เป็นแหล่งข้อความสูตรหลัก ผู้ใช้ RAG อ่านเฉพาะไฟล์เหล่านั้น ส่วน source manifest, migration map และรายงานคุณภาพมีไว้ดูแล/ตรวจสอบข้อมูลและไม่ใช่เอกสารค้นคืน Qdrant เป็นดัชนีที่สร้างใหม่จาก Markdown ได้ ไม่ใช่แหล่งข้อมูลต้นฉบับ

## ชั้นข้อมูล

Raw อยู่ใน `data/raw/` ตามสิทธิ์และถูกละเว้นจาก Git เมื่อไม่ควรเผยแพร่ แหล่งที่ผ่านขั้นเตรียมถูกจัดเป็นบท Markdown ภาษาไทย หนึ่งเมนูต่อหนึ่งหัวข้อ `##` และหนึ่งไฟล์ตามประเภทอาหาร รายการแหล่งต้นทาง/ประวัติการ merge อยู่ในเอกสารนอก `dataset/`

การจัดรูปแบบไม่อ้างว่าข้อมูลทุกแหล่งมี provenance ต้นฉบับครบถ้วน ค่า license ใน manifest เป็นค่าที่แหล่งประกาศ พร้อมหมายเหตุเมื่อไม่ยืนยันสิทธิ์รายสูตร

## ชั้น RAG เป้าหมาย

1. **Document reader:** อ่าน Markdown 14 ไฟล์ในสามหมวดหลักและ transcript MenuFusion หนึ่งไฟล์ รวม 1,329 เมนู; ไม่อ่านโฟลเดอร์บทสูตรฟิวชั่นซ้ำ
2. **Boundary parser:** สูตรหลักเริ่มที่ `##`; MenuFusion ใช้ `##` เป็นหมวดและ `###` เป็นชื่อเมนู โดยคงตารางและลำดับตามหนังสือ
3. **Chunking:** โค้ด baseline ใช้บทเต็มเมื่ออยู่ในงบ 384 input tokens; หากยาวให้แบ่งที่หัวข้อ/ย่อหน้าภายในสูตรและใช้ overlap 64 เฉพาะ long windows โดยเก็บ `recipe_key` ของบทแม่และห้ามข้ามสูตร
4. **Query NLP:** normalize Unicode/ช่องว่างและคำสะกดที่รู้จัก แยก intent, ชื่อเมนู, วัตถุดิบ, เวลา และข้อจำกัด
5. **Retrieval:** ใช้ Qdrant เป็น vector-store baseline; dense vectors และ payload ที่สร้างจาก Markdown อยู่ใน `backend/retrieval/qdrant_storage/` ซึ่งเป็นข้อมูล local ที่ Git ละเว้น ส่วน BM25 ภาษาไทยต้องประเมิน tokenizer แยกก่อนรวมผลค้น ตรวจ exact duplicate จากเนื้อหาก่อนสร้างเวกเตอร์ และรวม chunk ที่มี `recipe_key` เดียวกันก่อนแสดงผล; ทดลอง `fetch_k=20`/`top_k=5` แล้วปรับด้วยผลประเมิน ไม่ลบ variant ด้วย vector similarity อย่างเดียว
6. **Ingredient ranking:** เทียบวัตถุดิบจริงจากส่วนผสมในบท; อย่าถือคำคล้ายเป็นวัตถุดิบเดียวกันหากไม่มี mapping
7. **Answer generation:** ส่งเฉพาะสูตรที่ค้นได้ให้ LLM สรุปโดยรักษาปริมาณ ลำดับ และเงื่อนไข พร้อมตำแหน่งบท
8. **Evaluation:** ประเมิน retrieval/context ด้วย nDCG@5, Pooled Recall@20 และ MRR@10 จากคำถาม CSV และ qrels ที่ผ่านการตรวจ

### การจัดเก็บและสร้างดัชนีใหม่

- Markdown ใน `dataset/` เป็น source of truth; Qdrant collection เป็น generated artifact ที่สร้างใหม่ได้
- ระหว่างพัฒนาให้รัน Qdrant ใน Docker และ bind-mount `backend/retrieval/qdrant_storage/` ไปยัง `/qdrant/storage`; เก็บข้อมูลจริงบน persistent disk ไม่เก็บใน container ชั้นชั่วคราว
- path ข้อมูล Qdrant ถูกละเว้นจาก Git ยกเว้น `.gitkeep` ที่ทำให้เห็นโครงสร้าง; ไม่ push vector data หรือ snapshot ลง repository
- บันทึก corpus hash, รุ่น embedding, มิติ vector, กติกา chunk และรุ่น collection ใน manifest ของการสร้างดัชนี พร้อมตรวจจำนวนบทก่อนใช้งาน
- สำหรับการ deploy ให้ใช้ persistent volume ของ backend หรือ Qdrant ที่จัดการให้ และกำหนด snapshot/restore; อย่าผูกชีวิตระบบไว้กับดัชนีที่สร้างใหม่ไม่ได้

## คำถามเรื่องความเผ็ด ความง่าย และข้อจำกัดอาหาร

คลัง Markdown ปัจจุบันไม่มี tag ที่ตรวจสอบครบสำหรับความเผ็ด ความยาก หรือการปรับสูตรสำหรับผู้ป่วย RAG อาจค้นจากคำบรรยายและขั้นตอนที่ระบุ แต่ไม่ควรอนุมานคุณสมบัติเหล่านี้จากชื่ออาหารอย่างเดียว การจัดอันดับตามเวลาใช้ได้เฉพาะสูตรที่มีเวลาในต้นฉบับ

ไม่มีข้อมูลรับรอง allergen-free หรือการปนเปื้อนข้าม การไม่พบวัตถุดิบบางชนิดในรายการไม่เพียงพอที่จะยืนยันความปลอดภัย โมเดลต้องแจ้งข้อจำกัดและไม่ให้คำแนะนำทางการแพทย์แทนผู้เชี่ยวชาญ

## LLM และ API

LLM อยู่หลัง provider interface เพื่อเปลี่ยนผู้ให้บริการได้ Typhoon เป็นตัวเลือกที่สนใจ แต่ก่อนเริ่มใช้ต้องตรวจ endpoint, rate limit, privacy และ terms ปัจจุบันใหม่ Embedding เป็นอีกบริการ/โมเดลหนึ่งและไม่สันนิษฐานว่าผู้ให้บริการ LLM มี embedding ให้

API ในอนาคตจะรับคำถามและคืนสูตรพร้อม path/title citation โดยเก็บ key ฝั่ง backend เท่านั้น Frontend แสดงข้อความจากสูตร แยกจากคำแนะนำที่โมเดลเรียบเรียง

## การประเมินและ operations

เตรียมคำถามไทยที่ครอบคลุมวัตถุดิบ ชื่อเมนู คำพ้อง ความต้องการรสชาติและหลายข้อจำกัด วัด retrieval/context ด้วย nDCG@5, Pooled Recall@20 และ MRR@10 ก่อนเลือกดัชนี พร้อมวิเคราะห์ข้อผิดพลาดด้านวัตถุดิบและตำแหน่งบท

ชุดทดสอบแยกจากรายงาน: `evaluation/questions/` เป็น input สองคอลัมน์, `evaluation/annotations/` เป็นข้อมูลผู้ประเมิน และ `reports/evaluation/` เป็นผลหลังรัน ห้ามใส่ระดับ เฉลย หรือรายการสูตรอ้างอิงลงใน payload ของคำถาม

ระดับง่ายครอบคลุมคำขอทั่วไปทั้งชื่อเมนูและวัตถุดิบ ระดับกลางวัดการเข้าใจความหมายหรือเงื่อนไขเฉพาะ ส่วนระดับยากวัดการรวมหลายเงื่อนไขและการอ่านหลักฐานหลายส่วนของสูตร แสดงผลแยกตามระดับและสถานการณ์โดยใช้เกณฑ์เดียวกับ `evaluation/README.md` ความไม่ครบของข้อมูลเป็นข้อจำกัดที่ต้องวิเคราะห์แยกจากระดับความยาก

## การส่งงานระหว่าง notebook baseline

`01` อ่าน source แล้วเขียน documents/chunks และ manifest; `02` โหลด embedding model ตาม revision ใน manifest แล้วสร้าง Qdrant/BM25; `03` เปิดดัชนีเดิมและคืนสูตรแม่ โดยส่ง `retrieved_context.json` ให้ notebook LLM ส่วนการประเมินเป็นอีกทางหนึ่ง: `03` เก็บ rankings ของ BM25/dense/hybrid → `04` อ่านผลและ labels โดยไม่โหลดโมเดลหรือเรียก LLM

embedding เริ่มที่ `intfloat/multilingual-e5-small` ใช้ prefix ตาม model card และ cosine ส่วน hybrid รวม RRF หลังยุบ chunk เป็นสูตร บันทึก corpus/artifact hashes และ revision เพื่อป้องกันการใช้ผลคนละรุ่น การสลับคำถามทำใน 03; LLM ตรวจสูตรเต็มใน context กับ catalog ก่อนเรียก Typhoon

โค้ด baseline ถูกจัดทำแล้วแต่ยังไม่รันในรอบนี้ การแยก intent/ข้อจำกัดอัตโนมัติ พจนานุกรมวัตถุดิบที่ตรวจแล้ว hard filters ด้านเวลา/การแพ้อาหาร API และ UI ยังคงเป็นงานพัฒนาต่อ ไม่ใช้ semantic similarity แทนการยืนยันเงื่อนไขเหล่านี้
