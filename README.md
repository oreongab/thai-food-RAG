# Thai Food RAG

เว็บผู้ช่วยภาษาไทยสำหรับค้นหาเมนูจากวัตถุดิบที่มี และอ่านวิธีทำจากสูตรอาหารที่ตรวจสอบแหล่งที่มาได้ โครงการออกแบบด้วยแนวทาง Retrieval-Augmented Generation (RAG): ค้นสูตรจากคลังข้อมูลก่อน แล้วจึงใช้ Large Language Model (LLM) ช่วยเรียบเรียงคำตอบโดยยึดสูตรที่ค้นพบเป็นหลัก

## หลักการของระบบ

- สูตร วัตถุดิบ ปริมาณ ขั้นตอน และแหล่งอ้างอิงต้องย้อนกลับไปยังข้อมูลต้นทางได้
- การค้นวัตถุดิบต้องตรวจจากรายการวัตถุดิบจริงในสูตร ส่วนการค้นเชิงความหมายใช้ช่วยค้นหาเมนูและคำเรียกที่ใกล้เคียง
- แยกข้อเท็จจริงจากสูตรออกจากข้อความที่โมเดลเรียบเรียง โมเดลห้ามแต่งปริมาณ เวลา ขั้นตอน หรือรายละเอียดที่ไม่มีหลักฐาน
- ข้อมูลที่ไม่มีในแหล่งให้คงเป็น unknown/null ไม่ใช้ศูนย์แทนข้อมูลที่ไม่ทราบ
- เก็บข้อความต้นฉบับและ provenance เพื่อให้ตรวจ แก้ไข และสร้างดัชนีค้นหาใหม่ได้
- ตรวจแหล่งที่มาและสิทธิ์การใช้ข้อมูลก่อนนำเข้า corpus ที่เผยแพร่หรือเปิดบริการ

## ภาพรวมสถาปัตยกรรม

```mermaid
flowchart LR
  A[Dataset และแหล่งสูตร] --> B[Data pipeline]
  B --> C[Recipe corpus: CSV]
  C --> D[Structured ingredient filters]
  C --> E[Lexical / semantic retrieval]
  D --> F[สูตรที่ตรงพร้อม provenance]
  E --> F
  F --> G[LLM provider]
  G --> H[Backend API]
  H --> I[Web UI ภาษาไทย]
  C -. สร้างดัชนีใหม่ได้ .-> J[Search / vector index]
```

### Data pipeline และคลังสูตร

ข้อมูลจาก dataset จะผ่านการเก็บต้นฉบับ, normalize, ตรวจรายการไม่สมบูรณ์และสูตรซ้ำ ก่อนส่งออกเป็น canonical corpus ใน CSV แต่ละแถวเก็บหนึ่งเมนูและใช้ JSON ภายในเซลล์สำหรับวัตถุดิบ ขั้นตอน แหล่งอ้างอิง และ quality flags เพื่อคงโครงสร้างข้อมูลไว้ CSV เป็นแหล่งข้อมูลหลักของสูตร ส่วนดัชนีค้นหาในอนาคตสร้างใหม่จาก corpus ได้

ชุดข้อมูลตั้งต้นที่เลือกศึกษา:

- [PyThaiNLP Thai Food Recipe v1.0](https://huggingface.co/datasets/pythainlp/thai_food_v1.0): ชื่อเมนูและข้อความสูตร โดย dataset card ระบุ CC0-1.0 และอธิบายว่าเนื้อหามาจากหนังสือเก่าและ social network
- [ChokF Thai Food](https://huggingface.co/datasets/ChokF/thai_food): ชื่อเมนู วัตถุดิบ เครื่องปรุง และวิธีทำแยกคอลัมน์ โดย dataset card ระบุ CC BY 4.0

ป้าย license ของ dataset ไม่ได้ยืนยันสิทธิ์ของต้นฉบับทุกสูตรโดยอัตโนมัติ จึงต้องตรวจ provenance และเงื่อนไขของแหล่งเดิมก่อนเผยแพร่ข้อมูล สูตรดิบและผลลัพธ์ที่มีเนื้อหาสูตรเก็บใน local directories ซึ่ง Git ignore; source manifest เก็บ revision, checksum และรายละเอียดแหล่งข้อมูลที่ตรวจย้อนกลับได้

### Retrieval และ RAG

การค้นหาในระบบเป้าหมายประกอบด้วยสองแนวทาง:

1. **Structured filtering** จับคู่วัตถุดิบและข้อจำกัดกับข้อมูลที่ระบุจริงในสูตร แยกวัตถุดิบที่พบกับรายการที่ขาด และไม่ถือว่าความคล้ายของข้อความแปลว่ามีวัตถุดิบนั้น
2. **Lexical และ semantic retrieval** ค้นชื่อเมนู คำใกล้เคียง และคำถามภาษาธรรมชาติ โดยทดสอบกับภาษาไทยก่อนเลือก embedding model, vector store และวิธีแบ่งเอกสาร

เมื่อได้สูตรที่เกี่ยวข้อง ระบบส่งข้อความสูตรพร้อม source references ให้ LLM เรียบเรียง แล้วตอบกลับพร้อมแสดงที่มา หากสูตรไม่มีเวลา ระบบต้องไม่ยืนยันว่าเมนูทำเสร็จภายในเวลาที่ผู้ใช้กำหนด

### LLM, API และเว็บ

LLM ทำหน้าที่เรียบเรียงคำตอบจากบริบทสูตรที่ค้นพบ ไม่ใช่ฐานข้อมูลสูตรหรือผู้ตัดสินข้อเท็จจริง โครงการจึงออกแบบ provider interface ไว้เพื่อให้เปลี่ยนผู้ให้บริการได้ และเก็บ API key ไว้ฝั่ง backend เท่านั้น

**Typhoon 2.5** เป็นตัวเลือกสำหรับทดลองสร้างคำตอบภาษาไทย โดย model ID ที่เอกสารระบุคือ `typhoon-v2.5-30b-a3b-instruct` และมี API แบบ OpenAI-compatible ที่ `https://api.opentyphoon.ai/v1` เอกสารบริการอธิบาย API ว่าเป็น research showcase/beta และระบุการเก็บ usage data เพื่อปรับปรุงบริการ ดังนั้นก่อนเชื่อมต่อจริงให้ตรวจราคา rate limits เงื่อนไข และ privacy notice ล่าสุดอีกครั้ง โมเดลสร้างคำตอบกับ embedding model เป็นคนละหน้าที่ และไม่ควรสมมติว่า API สำหรับข้อความมี embedding ให้ด้วย

Backend จะรับผิดชอบ API, การค้นสูตร, validation และการเรียก LLM ส่วนเว็บภาษาไทยมีเป้าหมายให้ผู้ใช้เพิ่ม/ลบวัตถุดิบ เลือกข้อจำกัด ดูสูตรที่ตรง วัตถุดิบที่ขาด ขั้นตอน และ source references

## แนวทางเลือกเครื่องมือ

| ส่วน | เครื่องมือหรือแนวทาง |
|---|---|
| Data pipeline | Python 3.10+, PyArrow สำหรับอ่าน Parquet, Python CSV/JSON และ Hugging Face Hub สำหรับเข้าถึงชุดข้อมูล |
| Canonical corpus | CSV UTF-8 ที่เก็บ structured fields เป็น JSON; vector index เป็นดัชนีสร้างใหม่ ไม่ใช่ source of truth |
| Ingredient matching | Structured filtering จากรายการวัตถุดิบในสูตร |
| Text retrieval | เปรียบเทียบ lexical search กับ Thai-capable embeddings และ hybrid retrieval ด้วยชุดประเมินภาษาไทยก่อนเลือก vector store |
| LLM | Provider interface; Typhoon 2.5 เป็นผู้สมัครสำหรับสร้างคำตอบภาษาไทย |
| Backend | แยกบริการ Python API จาก frontend; เลือก framework หลังวาง API contract และข้อกำหนด deployment |
| Frontend | แนวทางเริ่มต้น React + TypeScript + Vite สำหรับ UI ภาษาไทย |
| Evaluation | ชุดคำถามภาษาไทยสำหรับวัด retrieval, ingredient matching, citation correctness และ unsupported claims |

การเลือก embedding, vector database และ framework สำหรับ backend ควรอิงผล benchmark, ความเรียบง่ายในการดูแล, ค่าใช้จ่าย และข้อจำกัด deployment ไม่ยึดติดผู้ให้บริการหรือเทคโนโลยีล่วงหน้า

## เครื่องมือสำหรับเตรียมข้อมูล

ต้องใช้ Python 3.10 ขึ้นไป ติดตั้ง dependencies ของ data pipeline และเชื่อมต่อ Hugging Face เพื่อดาวน์โหลดข้อมูลครั้งแรก:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
mkdir -p data/interim/executed
python -m nbconvert --execute --to notebook --output-dir data/interim/executed backend/data/fetch_sources.ipynb
python -m nbconvert --execute --to notebook --output-dir data/interim/executed backend/data/prepare_recipes.ipynb
```

คำสั่ง notebook ต้องรันจาก repository root โดยจะเก็บสำเนา notebook ที่รันแล้วไว้ใน `data/interim/executed/`

ผลลัพธ์ corpus อยู่ใน `data/processed/recipes_master.csv` ซึ่งเป็นไฟล์ local และไม่ถูก track โดย Git คอลัมน์ `ingredients`, `instructions`, `source_refs` และ `quality_flags` เป็น JSON ในแต่ละเซลล์ ให้อ่าน CSV ด้วย CSV parser ก่อนถอด JSON ดูความหมายของฟิลด์ใน [พจนานุกรมข้อมูล](docs/data_dictionary.md) และวิธีได้มาของชุดข้อมูลใน [ทะเบียนแหล่งข้อมูล](docs/dataset_sources.md)

สำหรับตรวจ pipeline ในสภาพแวดล้อมพัฒนา:

```sh
python -m unittest discover -s tests/data -v
```

## โครงสร้างโครงการ

```text
.
├── README.md
├── pyproject.toml
├── .env.example
├── docs/
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── dataset_sources.md
│   └── roadmap.md
├── data/
│   ├── raw/                  # ต้นฉบับในเครื่อง (Git ignored)
│   ├── quarantine/           # ข้อมูลรอตรวจสิทธิ์ (Git ignored)
│   ├── interim/              # ข้อมูลระหว่าง pipeline (Git ignored)
│   ├── processed/            # canonical CSV ในเครื่อง (Git ignored)
│   └── source_manifest.json
├── reports/data_quality/
├── backend/
│   ├── data/                 # notebooks สำหรับดาวน์โหลดและเตรียมข้อมูล
│   ├── retrieval/            # notebook สำหรับออกแบบระบบค้นคืน
│   ├── llm/                  # notebook สำหรับออกแบบ LLM provider
│   └── src/food_rag/api/     # backend API
├── frontend/src/             # เว็บภาษาไทย
└── tests/data/
```

## เอกสารอ้างอิง

- [Architecture](docs/architecture.md)
- [Data dictionary](docs/data_dictionary.md)
- [Dataset sources](docs/dataset_sources.md)
- [Roadmap](docs/roadmap.md)
- [Source manifest](data/source_manifest.json)
- [Quality report](reports/data_quality/data_quality_report.md)

## เอกสารโมเดลและ API

- [Typhoon 2.5 model](https://opentyphoon.ai/model/typhoon2-5)
- [Typhoon API quickstart](https://docs.opentyphoon.ai/en/quickstart/)
- [Typhoon model IDs](https://docs.opentyphoon.ai/en/models/)
- [Typhoon FAQ: API, usage data และ privacy](https://docs.opentyphoon.ai/en/faq/)
