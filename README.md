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

### กระบวนการ NLP และ Retrieval-Augmented Generation

CSV เป็นรูปแบบจัดเก็บ ไม่ใช่หน่วยที่กำหนดว่าต้อง chunk อย่างไร ข้อมูลหนึ่งแถวแทนหนึ่งสูตรและมีคอลัมน์แยกชื่อ วัตถุดิบ ขั้นตอน และแหล่งอ้างอิง จึงควรเริ่มจาก retrieval ระดับสูตร แล้วใช้ผลทดลองตัดสินว่าจะ chunk เพิ่มหรือไม่ แนวทางนี้ทำให้คำตอบเรื่องเมนู วัตถุดิบ และวิธีทำยังย้อนกลับไปที่สูตรเดียวกันได้

```mermaid
flowchart LR
  A[CSV row + JSON fields] --> B[Normalize while keeping source text]
  B --> C1[Thai tokenize for lexical index]
  B --> C2[Build recipe and field views]
  C2 --> D[Thai-capable text embeddings]
  C1 --> E[Lexical retrieval]
  D --> F[Dense retrieval]
  Q[Thai user query] --> Q1[Tokenize and parse ingredients/constraints]
  Q --> Q2[Query embedding]
  Q1 --> E
  Q1 --> G[Structured ingredient filters]
  Q2 --> F
  E --> H[Hybrid ranking by recipe_id]
  F --> H
  G --> H
  H --> I[Fetch full recipe + provenance]
  I --> J[Grounded answer with citations]
```

กระบวนการที่เสนอสำหรับทำ baseline และการทดลองมีดังนี้:

1. **อ่านข้อมูลแบบมีโครงสร้าง:** อ่าน CSV ด้วย CSV parser และถอด JSON ใน `ingredients`, `instructions` และ `source_refs` อย่าตัดเซลล์ด้วย comma เพราะข้อความอาจมี comma อยู่ภายใน เก็บ `recipe_id` และข้อความต้นฉบับเป็นกุญแจเชื่อมตลอด pipeline
2. **Normalize ข้อความ:** ใช้ Unicode normalization และทำความสะอาด whitespace โดยรักษาคำไทย ตัวเลข ปริมาณ หน่วย และข้อความเดิมไว้ สร้าง field สำหรับ retrieval แยกจาก source text เพื่อปรับ preprocessing โดยไม่ทำลายข้อมูลอ้างอิง
3. **ทำ Thai tokenization สำหรับ lexical retrieval:** ใช้ PyThaiNLP `word_tokenize` เป็น baseline โดยเริ่มทดลอง `newmm` แล้วเปรียบเทียบกับตัวเลือกหรือพจนานุกรมวัตถุดิบที่ปรับเพิ่มได้ ใช้การตัดคำแบบเดียวกันกับเอกสารและ query สำหรับ BM25/การค้นคำตรง เก็บผล tokenizer และเวอร์ชันไว้เพื่อทำซ้ำ
4. **สร้าง retrieval documents:** เริ่มด้วยหนึ่ง document ต่อสูตร โดยประกอบชื่อเมนู วัตถุดิบ และวิธีทำจากคอลัมน์ที่มีข้อมูล พร้อมแนบ `recipe_id` และ source references อีก baseline ที่ควรเปรียบเทียบคือทำ document แยกตามมุมมอง เช่น ชื่อเมนู, วัตถุดิบ, และขั้นตอน แล้วรวมผลกลับด้วย `recipe_id`
5. **ตัดสินใจเรื่อง chunking จากข้อมูลและผลวัด:** อย่าเริ่มด้วยการแบ่งข้อความทุก N tokens โดยอัตโนมัติ สำหรับสูตรที่สั้นและเป็นระเบียนชัดเจน การค้นหนึ่งสูตรต่อ document ทำให้ context ครบและอ้างที่มาง่าย หากสูตรยาวหรือการค้นส่วนวิธีทำได้ไม่ดี ให้ทดลองแบ่งตามหัวข้อหรือกลุ่มขั้นตอนตามธรรมชาติ เก็บ `recipe_id`, ช่วง/หัวข้อ, และ provenance ในทุก chunk แล้วดึงสูตรเต็มกลับมาก่อนสร้างคำตอบ หลีกเลี่ยงการตัดกลางวัตถุดิบ ปริมาณ หรือประโยคขั้นตอน
6. **สร้าง dense embeddings:** ป้อน query และ retrieval document ให้ embedding model เดียวกันหรือโมเดลที่ออกแบบให้ทำงานคู่กัน เวกเตอร์ใช้จัดอันดับข้อความที่มีความหมายใกล้กัน การตัดคำของ PyThaiNLP ใช้กับ lexical branch; สำหรับ embedding ให้ป้อนข้อความที่ normalize แล้วและใช้ tokenizer/format ตามข้อกำหนดของ embedding model การแทรกช่องว่างจาก word tokenizer ก่อน embed ต้องวัดเปรียบเทียบก่อนใช้
7. **ค้นแบบ hybrid และกรองวัตถุดิบ:** ใช้ BM25/lexical search หา token และชื่อที่ตรง ใช้ cosine similarity หรือคะแนนที่โมเดลกำหนดหา semantic candidates และใช้ structured matching ตรวจวัตถุดิบจากรายการจริง แยก candidates และรวมอันดับ lexical/dense เช่นด้วย rank fusion ก่อนจัดอันดับสุดท้าย การค้น semantic เพียงอย่างเดียวไม่ยืนยันว่ามีวัตถุดิบในสูตร
8. **เรียกสูตรเต็มและสร้างคำตอบ:** ใช้ผลค้นหาเพื่อดึงระเบียนเต็มจาก CSV ด้วย `recipe_id` ส่งเฉพาะหลักฐานที่เกี่ยวข้องให้ LLM สรุปเป็นภาษาไทย แสดงวัตถุดิบที่ตรง/ขาดและ source references ไม่เติมเวลา ปริมาณ หรือขั้นตอนที่ไม่มีในระเบียน
9. **ประเมินและเปรียบเทียบ:** ทำชุด query ภาษาไทยพร้อมสูตรที่เกี่ยวข้องและวัตถุดิบที่คาดหวัง ครอบคลุมค้นชื่อเมนู ค้นด้วยวัตถุดิบ คำสะกด/คำเรียกต่างกัน และข้อจำกัด เปรียบเทียบ exact/lexical, dense, hybrid, hybrid + structured filtering และทางเลือกการ chunk โดยใช้ Recall@k, MRR หรือ nDCG สำหรับ retrieval และ precision/recall/F1 สำหรับการจับวัตถุดิบ ตรวจ citation และข้อความที่ไม่มีหลักฐานแยกต่างหาก

**Embedding model และ vector store ยังไม่ควรล็อกก่อนการทดลองภาษาไทย** ให้เริ่มด้วย pretrained Thai-capable หรือ multilingual sentence-embedding candidates จากนั้นเทียบผลบนชุด query เดียวกัน วัดคุณภาพ retrieval, latency และทรัพยากร สำหรับคลังเริ่มต้นสามารถคำนวณ similarity กับเวกเตอร์ในหน่วยความจำหรือใช้ flat index ได้ก่อน; ค่อยเลือก vector database เมื่อขนาดข้อมูลและการใช้งานต้องการ persistence หรือการค้นที่ขยายขนาดได้ Index ทั้งหมดต้องสร้างใหม่จาก CSV ได้

แนวทางประเมินแบบเป็นขั้นนี้เหมาะกับโปรเจกต์ NLP เพราะสามารถรายงานผล tokenizer, การแทนข้อความ, retrieval, การจับวัตถุดิบ, chunking และการผสาน LLM เป็นการทดลองแยกส่วน แทนการวัดเพียงว่าระบบตอบได้หรือไม่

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
- [PyThaiNLP word tokenization](https://pythainlp.org/docs/5.4.0/api/tokenize.html)
- [Sentence Transformers embeddings at Hugging Face](https://huggingface.co/docs/hub/en/sentence-transformers)
- [RAG for Knowledge-Intensive NLP Tasks (Lewis et al., NeurIPS 2020)](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)

## เอกสารโมเดลและ API

- [Typhoon 2.5 model](https://opentyphoon.ai/model/typhoon2-5)
- [Typhoon API quickstart](https://docs.opentyphoon.ai/en/quickstart/)
- [Typhoon model IDs](https://docs.opentyphoon.ai/en/models/)
- [Typhoon FAQ: API, usage data และ privacy](https://docs.opentyphoon.ai/en/faq/)
