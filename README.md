# Thai Food RAG

โครงการนี้เตรียมคลังสูตรอาหารภาษาไทยที่มีแหล่งอ้างอิง เพื่อพัฒนาเป็นผู้ช่วยค้นเมนูและอธิบายวิธีทำจากสูตรที่ค้นพบในอนาคต ตัวอย่างคำถามที่ระบบตั้งเป้ารองรับ ได้แก่ “มีไข่ ข้าวสวย และต้นหอม ทำอะไรกินได้บ้าง” และ “เมนูนี้ทำอย่างไร”

**สถานะปัจจุบัน: Phase 0–1 — โครงสร้างโครงการและ pipeline เตรียมข้อมูล** มีสคริปต์ดาวน์โหลด ตรวจข้อมูล และสร้าง CSV พร้อมรายงานคุณภาพ ส่วน retrieval/RAG, LLM, API และหน้าเว็บยังไม่ได้พัฒนาให้ใช้งานจริง

## ภาพรวมการทำงาน

```text
แหล่งข้อมูล
   ↓
raw สำหรับแหล่งที่กำลังตรวจ ── หรือ ── quarantine สำหรับแหล่งที่ยังไม่ยืนยันสิทธิ์
   ↓
normalize โดยเก็บข้อความต้นฉบับและ source reference
   ↓
ตรวจระเบียนไม่สมบูรณ์และชื่อซ้ำ
   ↓
CSV คลังกลาง + รายงานคุณภาพ
   ↓
(phase ถัดไป) structured / lexical / semantic retrieval
   ↓
(อนาคต) LLM provider → API → เว็บภาษาไทย
```

หลักการสำคัญคือสูตร ปริมาณ ขั้นตอน และแหล่งอ้างอิงต้องตรวจย้อนกลับได้ ระบบในอนาคตต้องแยกข้อมูลจากสูตรออกจากข้อความที่ LLM เรียบเรียง และไม่ให้ LLM แต่งข้อมูลที่ต้นทางไม่ได้ระบุ

## ขอบเขตของแต่ละส่วน

- **Data pipeline:** ดาวน์โหลดจาก revision ที่ตรึงไว้ ตรวจ SHA-256, แปลงข้อความเป็นรูปแบบกลาง, เก็บข้อความต้นฉบับ, ตรวจชื่อซ้ำและรายการที่แยกไม่ได้ และสร้าง CSV กับรายงาน
- **Recipe corpus:** CSV เป็นคลังกลางในรอบนี้ แต่ละแถวมีข้อมูลซ้อนรูป JSON ในเซลล์เพื่อเก็บวัตถุดิบ ขั้นตอน และ provenance; ไม่สร้าง SQLite ตามขอบเขตปัจจุบัน
- **Retrieval / RAG — ยังไม่ implement:** แผนคือค้นชื่อและความหมายร่วมกับการกรองวัตถุดิบแบบมีโครงสร้าง โดย vector index ในอนาคตเป็นดัชนีที่สร้างใหม่ได้ ไม่ใช่แหล่งความจริงเพียงแห่งเดียว
- **LLM — ยังไม่ implement:** จะใช้ provider interface ที่สลับบริการได้ Typhoon เป็นตัวเลือกที่ต้องตรวจเงื่อนไข ราคา ความเป็นส่วนตัว และ rate limits ใหม่ก่อนใช้งาน
- **API และเว็บ — ยังไม่ implement:** แผนคือ backend แยกจาก UI ภาษาไทยที่แสดงสูตร วัตถุดิบที่มี/ขาด ขั้นตอน และแหล่งอ้างอิง
- **Evaluation และ deployment — ยังไม่ implement:** จะประเมินการค้นสูตร การจับคู่วัตถุดิบ ความถูกต้องของ citation และคำตอบก่อนเปิดบริการ

รายละเอียดการไหลของข้อมูลและตัวเลือกทางเทคนิคอยู่ใน [สถาปัตยกรรม](docs/architecture.md) และ [แผนงาน](docs/roadmap.md)

## แหล่งข้อมูลและสิทธิ์

| ชุดข้อมูล | แถวที่อ่านได้ | ข้อมูลและสถานะ |
|---|---:|---|
| [PyThaiNLP Thai Food Recipe v1.0](https://huggingface.co/datasets/pythainlp/thai_food_v1.0) | 159 | มีชื่อและข้อความสูตร; dataset card ประกาศ CC0-1.0 แต่บอกว่าเนื้อหารวบรวมจากหนังสือเก่าและ social network จึงยังต้องตรวจสิทธิ์ของต้นทางรายสูตร |
| [ChokF Thai Food](https://huggingface.co/datasets/ChokF/thai_food) | 1,023 | มีชื่อ วัตถุดิบ เครื่องปรุง และวิธีทำแยกคอลัมน์; card ประกาศ CC BY 4.0 แต่ provenance ต้นทางยังไม่ครบ จึง quarantine และไม่นำเข้าคลังกลาง |

จำนวนข้างต้นคือจำนวน raw rows จาก revision ที่ใช้ ไม่ใช่จำนวนสูตรที่ผ่านการตรวจทั้งหมด รายละเอียด URL, revision, checksum, license ที่ประกาศ และข้อจำกัดอยู่ใน [source manifest](data/source_manifest.json) และ [ทะเบียนแหล่งข้อมูล](docs/dataset_sources.md)

ไฟล์ต้นฉบับและผลลัพธ์สูตรอยู่ใน local directories ที่ Git ignore เพื่อไม่เผยแพร่ข้อมูลขณะที่สิทธิ์ต้นทางยังไม่ชัด รายงานและ pipeline ไม่มีข้อความสูตรดิบ หากนำข้อมูลไปเผยแพร่หรือเปิดบริการ ต้องตรวจสิทธิ์และ provenance เพิ่มก่อน

## ผลการเตรียมข้อมูลล่าสุด

ผลจาก pipeline ที่ตรึง revision ไว้:

- PyThaiNLP: raw 159 แถว; master CSV 152 สูตร
- ตัดออก 6 แถวที่ parser ยังระบุชื่อหรือวิธีทำไม่ได้จากรูปแบบที่รองรับ
- ชื่อเมนูซ้ำแต่ข้อความต่างกัน 1 คู่: เก็บหนึ่งสูตรตามเกณฑ์ที่ระบุในรายงาน
- exact duplicate ที่ merge: 0
- ชื่อใกล้เคียงที่ยังต้องตรวจ: 5 คู่
- ChokF: 1,023 แถวอยู่ใน quarantine; นำเข้าคลังกลาง 0

สูตรจำนวนมากยังต้องตรวจด้วยคน: วิธีทำส่วนใหญ่ยังเป็นข้อความยาวที่ไม่แยกเป็นขั้นย่อย วัตถุดิบบางรายการแยกไม่ได้ และมีข้อความต้นฉบับที่อาจสะกดผิดหรืออ้างสูตรอื่น เวลา จำนวนผู้รับประทาน อุปกรณ์ และ tag ไม่ได้ทำเป็นฟิลด์แยก เพราะต้นทางไม่มีข้อมูลที่สม่ำเสมอ ห้ามตีความฟิลด์ที่ขาดเป็นค่า 0 หรือให้ระบบอนุมานเป็นข้อเท็จจริง

ดูรายละเอียดจำนวน flags, แถวที่แยกออก และ duplicate candidates ใน [รายงานคุณภาพ](reports/data_quality/data_quality_report.md) และ [duplicate candidates](reports/data_quality/duplicate_candidates.csv)

## โครงสร้าง repository

```text
.
├── README.md
├── pyproject.toml
├── .env.example
├── docs/                         # architecture, schema, sources, roadmap
├── data/
│   ├── raw/                      # source ที่ดาวน์โหลดไว้ในเครื่อง (ignored)
│   ├── quarantine/               # source ที่ยังไม่อนุมัติใช้ (ignored)
│   ├── interim/                  # พื้นที่ขั้นกลาง (ignored)
│   ├── processed/                # recipes_master.csv ในเครื่อง (ignored)
│   └── source_manifest.json      # revision, checksum, row counts และสถานะตรวจ
├── reports/data_quality/         # รายงาน, duplicate candidates, exclusions
├── backend/src/food_rag/
│   ├── data/                     # fetch และ normalize/export pipeline
│   ├── retrieval/                # placeholder สำหรับ Phase 2
│   ├── llm/                      # placeholder สำหรับ Phase 3
│   └── api/                      # placeholder สำหรับ Phase 3
├── frontend/src/                 # placeholder สำหรับ Phase 4
└── tests/data/                   # การตรวจรูปแบบและความทำซ้ำของ data pipeline
```

`AGENTS.md` เป็นคำแนะนำสำหรับการทำงานใน repository และไม่ได้รวมอยู่ใน Git

## ติดตั้งและสร้างข้อมูล

ต้องใช้ Python 3.10 ขึ้นไป และเชื่อมต่อ Hugging Face ได้ในขั้นดาวน์โหลดครั้งแรก:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m food_rag.data.fetch
python -m food_rag.data.pipeline
```

สคริปต์ fetch ดาวน์โหลดเฉพาะ revision ที่ตรึงไว้และตรวจ checksum ก่อนเก็บไฟล์ต้นฉบับแบบ read-only หากไฟล์มีอยู่แล้วจะตรวจ checksum โดยไม่เขียนทับ หากตรวจไม่ผ่าน pipeline จะหยุดทำงาน

ผลลัพธ์หลักอยู่ที่ `data/processed/recipes_master.csv` แต่ละแถวเป็นสูตรหนึ่งรายการ ฟิลด์ `ingredients`, `instructions`, `source_refs` และ `quality_flags` เก็บเป็น JSON ภายในเซลล์ ให้อ่าน CSV ด้วย CSV parser แล้วจึงถอด JSON; อย่าแยกคอลัมน์เหล่านี้ด้วย comma ธรรมดา นิยามและความหมายของแต่ละฟิลด์อยู่ใน [พจนานุกรมข้อมูล](docs/data_dictionary.md)

รายงานและผลลัพธ์สร้างซ้ำได้ด้วยคำสั่ง pipeline ข้างต้น การรันชุดตรวจที่มีใน repository:

```sh
python -m unittest discover -s tests/data -v
```

## การใช้ข้อมูลในขั้นถัดไป

ก่อนสร้าง retrieval documents ควรตรวจ duplicate candidates และคุณภาพสูตรด้วยคน รวมทั้งแก้ไขหรือเพิ่มสถานะ review ที่ตรวจย้อนกลับได้ เมื่อสร้าง RAG ควรใช้ structured matching เพื่อตรวจวัตถุดิบจริง และใช้ lexical/semantic search เพื่อค้นชื่อหรือความหมาย ไม่ใช้ vector similarity แทนการยืนยันว่ามีวัตถุดิบในสูตร

หากสูตรไม่มีเวลา อย่าแสดงว่าเสร็จภายในเวลาที่ผู้ใช้กำหนด หาก LLM สรุปเนื้อหา ต้องอ้างกลับไปยังสูตรที่ค้นพบและไม่เพิ่มปริมาณ เวลา หรือขั้นตอนที่ไม่มีในแหล่งข้อมูล API key ต้องอยู่ฝั่ง backend เท่านั้น และตรวจเงื่อนไขบริการก่อนส่งข้อมูลผู้ใช้จริง

## เอกสารที่เกี่ยวข้อง

- [สถาปัตยกรรม](docs/architecture.md)
- [พจนานุกรมข้อมูล](docs/data_dictionary.md)
- [ทะเบียนแหล่งข้อมูล](docs/dataset_sources.md)
- [แผนงาน](docs/roadmap.md)
- [Source manifest](data/source_manifest.json)
- [รายงานคุณภาพข้อมูล](reports/data_quality/data_quality_report.md)
- [คู่สูตรที่ต้องตรวจ](reports/data_quality/duplicate_candidates.csv)
