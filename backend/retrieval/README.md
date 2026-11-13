# Retrieval และพื้นที่จัดเก็บ Qdrant

## สถานะ

Qdrant เป็น vector-store baseline ที่เลือกไว้สำหรับ Phase 2 แต่ยังไม่มี embedding, collection หรือ retrieval runtime ใน repository นี้ ไฟล์ในโฟลเดอร์นี้เป็นแผนและโครงสร้างเตรียมงาน

## แหล่งข้อมูลและตำแหน่งจัดเก็บ

- สร้างดัชนีจาก Markdown ในสามหมวดที่อนุมัติเท่านั้น: `dataset/สูตรอาหารทั่วไป/`, `dataset/สูตรอาหารไทย/` และ `dataset/สูตรอาหารนานาชาติ/`
- `dataset/` ยังคงเป็น source of truth; Qdrant เป็นดัชนีที่สร้างใหม่ได้ ไม่ใช่ชุดข้อมูลหลัก
- ใช้ `qdrant_storage/` เป็น host directory แล้ว bind-mount ไปที่ `/qdrant/storage` ใน container
- ข้อมูลจริงของ Qdrant ถูกละเว้นจาก Git; มีเพียง `.gitkeep` ที่ติดตามไว้เพื่อให้เห็นตำแหน่งและโครงสร้าง
- เมื่อ deploy ให้ย้ายไปใช้ persistent volume ของ backend/บริการ Qdrant พร้อมกำหนด backup และ restore; อย่าเก็บข้อมูลไว้เฉพาะ filesystem ชั้นชั่วคราวของ container

ตัวอย่างเริ่ม Qdrant ในเครื่องจาก root ของ repository:

```sh
docker run --rm \
  -p 127.0.0.1:6333:6333 \
  -v "$(pwd)/backend/retrieval/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

ตัวอย่างนี้ bind API ไว้ที่เครื่อง local และ persist ข้อมูลลง host directory ตามแนวทาง [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/) ควร pin image version เมื่อเริ่มทำงานร่วมกันเป็นทีม

## Payload และการ rebuild

เริ่มจาก payload ขั้นต่ำสำหรับค้นและคืนตำแหน่ง: `category`, `meal_type`, `recipe_title`, `path`, `chunk_index` และ `text` สร้าง point ID ซ้ำได้จาก path + ชื่อเมนู + chunk index โดยไม่เขียน ID ลงในตำราและไม่แสดงต่อผู้ใช้

บันทึก corpus hash, embedding model/version/dimension, chunking config และ collection version ใน `index_manifest.json` ที่ติดตามใน Git เพื่อเทียบผลและสร้างดัชนีซ้ำได้ โดยไม่ใส่ secret หรือ vector data ลงใน manifest เมื่อแก้ Markdown ให้สร้าง index ใหม่จาก allowlist แล้วตรวจจำนวน chunks และผลค้นก่อนสลับ collection

ยังไม่เพิ่ม `ingredient_terms` เป็น filter ที่เชื่อถือได้จนกว่าจะมีขั้น normalize ชื่อวัตถุดิบ/คำพ้องที่ตรวจโดยมนุษย์ เพราะข้อความส่วนผสมใน Markdown ไม่ได้เป็น schema เชิงโครงสร้าง

## การป้องกันผลค้นซ้ำและค่า top-k เริ่มต้น

- ตรวจ exact duplicate จากเนื้อหาที่ normalize แล้วก่อนทำ embeddings; vector store จะไม่รวมระเบียนให้อัตโนมัติแม้ข้อความ/เวกเตอร์จะเหมือนกัน
- หากแบ่งสูตรเป็นหลาย chunk ให้รวมผลตาม `recipe_key` (path + heading) ก่อนแสดงผล เพื่อไม่ให้สูตรยาวกินหลายอันดับ
- ค่าเริ่มทดลองสำหรับ retrieval คือ `fetch_k=20` แล้วจัดอันดับใหม่เป็น `top_k=5`; ค่าจริงต้องเลือกจากชุดประเมินภาษาไทย
- จำกัดหนึ่งรายการต่อกลุ่มสูตรที่ผ่านการยืนยันว่าซ้ำเท่านั้น สูตรใกล้เคียงที่ส่วนผสมหรือวิธีทำต่างกันยังคงอยู่; ใช้การกระจายผลแบบนุ่มนวลและอนุญาตหลาย variant เมื่อผู้ใช้ขอเทียบ
- ประเมิน Recall@k, MRR/nDCG, ความตรงของวัตถุดิบ, อัตราสูตรซ้ำ และความหลากหลายของกลุ่มสูตรร่วมกัน

## งานที่ยังต้องตัดสินก่อนสร้างดัชนีจริง

- รุ่น embedding ภาษาไทย ขนาด vector ต้นทุน และเงื่อนไขการส่งข้อความไปบริการภายนอก
- ขนาด chunk และเกณฑ์แบ่งสูตรยาว
- ตัวตัดคำสำหรับ BM25 ภาษาไทย และวิธีรวมผล lexical/dense
- ชุดคำถามภาษาไทยพร้อม relevance labels และเกณฑ์ผ่านผลค้น
- ขั้นตอน rebuild, snapshot/restore และการเก็บ persistent volume เมื่อนำระบบไป deploy

ปัจจุบัน allowlist ยังอ่านเฉพาะสามหมวดหลัก 1,299 บท MenuFusion 30 เมนูได้รับการยืนยันสิทธิ์จากผู้ใช้และตรวจ exact duplicate แล้วไม่พบรายการซ้ำ แต่ transcript `dataset/MenuFusion.md` กับบทสูตรใน `dataset/สูตรอาหารฟิวชั่น/` เป็นสอง representation ของเมนูชุดเดียวกัน จึงต้องเลือกหนึ่งรูปแบบก่อนเพิ่มเข้า allowlist และห้ามนำเข้าพร้อมกัน
