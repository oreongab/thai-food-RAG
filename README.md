# Thai Food RAG

Thai Food RAG เป็นโครงการ NLP สำหรับสร้างคลังสูตรอาหารภาษาไทยที่ตรวจย้อนกลับแหล่งที่มาได้ และพัฒนาไปสู่ผู้ช่วยค้นสูตรอาหารด้วยแนวทาง Retrieval-Augmented Generation (RAG) เป้าหมายคือให้ผู้ใช้ค้นจากวัตถุดิบ ชื่อเมนู ความอยากอาหาร และข้อจำกัด แล้วได้สูตรพร้อมส่วนผสม วิธีทำ และแหล่งอ้างอิง โดย LLM ทำหน้าที่เรียบเรียงจากหลักฐานที่ค้นพบ ไม่แต่งข้อเท็จจริงแทนคลังข้อมูล

## ภาพรวมการทำงาน

```mermaid
flowchart LR
    A[PyThaiNLP / ChokF / Wikibooks] --> B[เก็บ raw + revision/hash]
    B --> C[แปลและ normalize]
    C --> D[ตรวจคุณภาพและชื่อซ้ำ]
    D --> E[CSV สูตรหลัก 3 หมวด]
    E --> F[เอกสารค้นคืนระดับสูตร]
    F --> G[Lexical + dense retrieval]
    E --> H[กรองจากวัตถุดิบในแถวสูตร]
    D -. ตรวจ provenance/คุณภาพเท่านั้น .-> M[metadata CSV]
    G --> I[รวมอันดับและดึงสูตรเต็ม]
    H --> I
    I --> J[LLM เรียบเรียงพร้อม citation]
    J --> K[Backend API]
    K --> L[Web UI ภาษาไทย]
```

CSV เป็นแหล่งข้อมูลหลักที่ตรวจและแก้ไขได้ ส่วนดัชนี lexical/vector ในอนาคตเป็น artifact ที่สร้างใหม่จาก CSV ไม่ใช่สำเนาความจริงอีกชุดหนึ่ง

## ขอบเขตคลังสูตร

ชุดข้อมูลหลักแบ่งตามชนิดอาหาร ไม่ใช่ภาษาของแหล่งต้นทาง:

- `dataset/สูตรอาหารทั่วไป.csv` — เมนูพื้นฐานข้ามวัฒนธรรม
- `dataset/สูตรอาหารไทย.csv` — อาหาร ขนม และเครื่องดื่มไทย
- `dataset/สูตรอาหารนานาชาติ.csv` — สูตรจากรูปแบบอาหารต่างประเทศ

ทั้งสามไฟล์ใช้ schema เดียวกัน 6 คอลัมน์ภาษาไทย และหนึ่งสูตรอยู่ในไฟล์หลักเพียงหมวดเดียว มีไฟล์ประกอบ 5 รายการใน `dataset/metadata/` สำหรับวัตถุดิบ คุณลักษณะ แหล่งอ้างอิง พจนานุกรม และกฎข้อจำกัด

คลังสูตรจากแหล่งข้อมูลที่ตรึง revision มี **1,254 สูตร**: อาหารทั่วไป 9, อาหารไทย 1,143 และอาหารนานาชาติ 102 สูตร จากนั้นเพิ่มสูตรอาหารทั่วไปแบบ mockup 50 รายการ รวมเป็น **1,304 สูตร** (อาหารทั่วไป 59, ไทย 1,143, นานาชาติ 102) mockup ทั้ง 50 รายการติดป้ายว่าเป็นร่าง ยังไม่ผ่านการตรวจโดยมนุษย์และไม่ได้ทดลองทำ ใช้สำหรับต้นแบบและต้องรักษาป้ายนี้เมื่อนำไปแสดงผล เมนูตัวอย่างที่ผู้ใช้ยกมา เช่น โจ๊ก ข้าวต้ม ราดหน้า ผัดซีอิ๊ว ส้มตำ และสูตรมาม่า มีอยู่ในชุดอาหารไทยเดิมแล้ว จึงไม่เพิ่มซ้ำ รายละเอียดแหล่งอ้างอิงและขอบเขต mockup อยู่ใน [แหล่งข้อมูลและ attribution](docs/dataset_sources.md)

ข้อมูลตั้งต้นมาจาก PyThaiNLP 159 แถวและ ChokF 1,023 แถว; เพิ่ม Wikibooks ไทยจากหน้าในหมวดสูตรอาหาร และ Wikibooks อังกฤษที่คัดจากตัวอย่าง 240 หน้าในหมวด 3,836 หน้า มีคู่ต้นฉบับ–คำแปลอังกฤษเป็นไทย 100 คู่ การคัดตัวอย่างนี้ไม่ใช่การครอบคลุม Wikibooks ทั้งหมด และคลังยังต่ำกว่าเป้าหมายระยะยาว 3,000–5,000 สูตร จึงควรเพิ่มแหล่งที่เผยแพร่ต่อได้และตรวจคำแปลก่อนอ้างว่าเป็นคลังคัมภีร์อาหารที่ครอบคลุม

รายละเอียดสิทธิ์ที่ประกาศ ข้อควรตรวจของ provenance และ revision/hash อยู่ใน [แหล่งข้อมูลและ attribution](docs/dataset_sources.md) และ [source manifest](docs/source_manifest.json) ข้อมูล raw เก็บไว้ใน `data/raw/` ในเครื่องและถูก Git ignore; CSV ที่คลีนเป็นไฟล์สำหรับผู้ร่วมงานใช้ต่อได้

## กระบวนการ NLP และ RAG

### 1. เตรียมข้อมูลและรักษาหลักฐาน

`backend/data/fetch_sources.ipynb` ดาวน์โหลดเฉพาะ revision ที่ตรึงไว้ใน resources และตรวจ SHA-256 ส่วน `prepare_recipes.ipynb` อ่าน Parquet/CSV/JSONL ด้วยตัวอ่านที่เหมาะสม แปลงชื่อ วัตถุดิบ และวิธีทำเข้า schema เดียวกัน ตรวจฟิลด์ที่จำเป็น เลือกสูตรตัวแทนเมื่อชื่อเมนูซ้ำ และเก็บ source references ของทุกระเบียนที่ถูกรวม การแปลจาก Wikibooks อังกฤษเก็บเป็นคู่ต้นฉบับ–คำแปลโดยผูก page ID, revision และ hash; สถานะระบุชัดว่ายังไม่ได้รับการตรวจโดยมนุษย์

ค่าปริมาณ เวลา จำนวนเสิร์ฟ หรืออุปกรณ์ไม่ถูกเดา ค่าเวลา/จำนวนเสิร์ฟที่มีหลักฐานและอ่านได้เก็บเป็นคุณลักษณะแบบแถวใน metadata จึงไม่เพิ่มคอลัมน์ว่างให้สูตรส่วนใหญ่ ข้อมูลแพ้อาหารเป็นกฎคัดกรองคำที่พบ ไม่ใช่คำรับรองว่าสูตรปลอดภัย

### 2. อ่าน CSV และสร้าง documents

CSV เป็นตาราง ไม่ได้บังคับให้ต้องแบ่ง chunk ทันที ขั้นแรกให้อ่านสามไฟล์สูตรหลักด้วย CSV parser แล้วสร้าง baseline หนึ่ง document ต่อหนึ่งแถว โดยใช้ชื่อเมนู วัตถุดิบ วิธีทำ และแหล่งที่มาจากแถวนั้น ไฟล์ใน `dataset/metadata/` เป็นข้อมูลประกอบสำหรับตรวจสอบและวิเคราะห์คุณภาพ ไม่จำเป็นต้องนำมาประกอบ RAG baseline เพราะข้อมูลที่ใช้ค้นและ source URL/ID อยู่ใน CSV สูตรหลักแล้ว

หากสูตรยาวหรือผลทดลองพบว่าค้นขั้นตอนเฉพาะได้ไม่ดี ให้เปรียบเทียบกับการแบ่งตามส่วนผสมหรือกลุ่มขั้นตอนตามธรรมชาติ ไม่ตัดทุกข้อความตามจำนวนตัวอักษร/โทเคนโดยไม่ดูขอบเขต ทุก chunk ต้องเก็บ `รหัสสูตร`, ประเภท field/ตำแหน่ง และ source IDs เพื่อเรียกสูตรเต็มกลับมาก่อนตอบ

### 3. Tokenization และ embedding

สำหรับ lexical branch ให้ทดลอง PyThaiNLP `newmm` เป็น baseline ร่วมกับพจนานุกรมคำเรียกวัตถุดิบ และใช้การ normalize/tokenize แบบเดียวกันทั้ง corpus กับ query เพื่อสร้าง BM25 index ส่วน dense branch ใช้ tokenizer ที่มากับ embedding model; ไม่ควรนำผลตัดคำไปแทรกช่องว่างก่อน embed จนกว่าจะวัดผลเปรียบเทียบ

ตัวเลือก embedding ที่ควร benchmark ได้แก่ multilingual E5-small และ BGE-M3 โดยตรึง revision, preprocessing และ query set เดียวกัน เปรียบเทียบ Recall@10, MRR/nDCG@10, latency และหน่วยความจำก่อนเลือกโมเดลหรือ vector store ระดับคลังเริ่มต้นอาจใช้ flat cosine/NumPy ได้ ไม่จำเป็นต้องเริ่มด้วยฐานข้อมูลเวกเตอร์

### 4. ค้นแบบ hybrid และตรวจวัตถุดิบ

วิเคราะห์คำถามเพื่อแยกชื่อเมนู วัตถุดิบที่มี คำปฏิเสธ ข้อห้าม และความชอบ เช่น เผ็ด แซ่บ รสอ่อน หรือทำง่าย ค้น lexical และ semantic แล้วรวมอันดับด้วย recipe ID ใช้ structured matching ตรวจจากรายการวัตถุดิบจริงเพื่อคำนวณของที่ตรง/ขาดและบังคับข้อห้าม; คะแนน embedding สูงไม่ใช่หลักฐานว่าสูตรมีวัตถุดิบนั้น

คำอย่าง “เผ็ด” หรือ “รสอ่อน” เป็นความชอบที่ LLM ช่วยตีความได้ แต่จะยืนยันระดับรสไม่ได้หากไม่มีข้อมูล สูตรที่ไม่มีเวลาไม่ควรถูกยืนยันว่าอยู่ในเวลาที่ผู้ใช้กำหนด คำขอเกี่ยวกับโรคไม่ใช่คำวินิจฉัยหรือคำแนะนำทางการแพทย์ และการไม่พบสารก่อภูมิแพ้ในข้อความสูตรไม่รับรองว่าไม่มีการปนเปื้อนหรือส่วนผสมแฝง

### 5. ส่งหลักฐานให้ LLM และประเมินผล

หลังค้นคืนให้ดึงสูตรเต็มจาก CSV ด้วย `รหัสสูตร` แล้วส่งข้อมูลสูตรและ source references ไปยัง LLM ผ่าน provider interface คำตอบควรแยกข้อเท็จจริงจากสูตร ของที่ขาด ข้อมูลไม่ทราบ และข้อความที่ LLM เรียบเรียง พร้อม citation ของสูตร ห้ามแต่งปริมาณ เวลา ขั้นตอน หรือคุณสมบัติสุขภาพ

การประเมินสำหรับวิชา NLP ควรเตรียมคำถามไทย 300 ข้อ (development 200 / held-out test 100) แล้วเปรียบเทียบ BM25, dense, hybrid, structured ingredient filtering, พจนานุกรมวัตถุดิบ และวิธี chunk ด้วย Recall@k, MRR/nDCG, ingredient precision/recall/F1, violation rate, citation correctness และ unsupported claims แนวทางและ notebooks อยู่ใน `backend/retrieval/` และ `backend/llm/`; notebooks เหล่านั้นเป็นแผนทดลอง ยังไม่มี search, embeddings, LLM หรือ API runtime

## แหล่งข้อมูลและเครื่องมือ

- [PyThaiNLP Thai Food Recipe v1.0](https://huggingface.co/datasets/pythainlp/thai_food_v1.0) — ภาษาไทย ฟิลด์ชื่อและข้อความสูตร; dataset card ระบุ CC0-1.0 แต่ provenance ของหนังสือ/social network ต้นทางยังต้องพิจารณา
- [ChokF Thai Food](https://huggingface.co/datasets/ChokF/thai_food) — ภาษาไทย แยกชื่อ วัตถุดิบ เครื่องปรุง วิธีทำ; dataset card ระบุ CC BY 4.0 โดยยังไม่ได้ยืนยันที่มารายสูตรครบถ้วน
- [Wikibooks ภาษาไทย: หมวดสูตรอาหาร](https://th.wikibooks.org/wiki/หมวดหมู่:สูตรอาหาร) — เพิ่มสูตรไทยและเมนูที่เผยแพร่ตามเงื่อนไขของ Wikibooks
- [Wikibooks ภาษาอังกฤษ: Recipes](https://en.wikibooks.org/wiki/Category:Recipes) — ตัวอย่างสำหรับแปลเป็นไทย; การดัดแปลงต้องรักษา attribution และเงื่อนไข share-alike ตาม [Wikibooks:Copyrights](https://en.wikibooks.org/wiki/Wikibooks:Copyrights)

เครื่องมือที่ใช้เตรียมข้อมูลคือ Python, PyArrow สำหรับ Parquet, CSV/JSONL parser และ Jupyter notebooks ส่วน PyThaiNLP, multilingual E5/BGE-M3, NumPy index และ Typhoon 2.5 เป็นตัวเลือกสำหรับการทดลอง retrieval/LLM ในระยะต่อไป ยังไม่มีการล็อก embedding model หรือ vector database

## เริ่มใช้งานข้อมูล

ต้องใช้ Python 3.9 ขึ้นไป:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[notebooks]'
```

ไฟล์ CSV สูตรพร้อมใช้โดยตรงจาก `dataset/` โดยใช้ encoding UTF-8; สำหรับ RAG baseline ใช้เฉพาะสามไฟล์สูตรหลัก ไม่ต้องโหลดไฟล์ใน `dataset/metadata/` แยกรายการวัตถุดิบในคอลัมน์ `วัตถุดิบ` ด้วย ` | ` หลังอ่าน CSV ด้วย parser แล้ว ไม่ควร split ไฟล์ CSV ด้วย comma เอง เพราะเซลล์มีเครื่องหมาย comma และ newline ได้

หากต้องสร้างผลข้อมูลซ้ำ ให้เปิดและรัน notebooks จาก repository root ตามลำดับ:

1. `backend/data/fetch_sources.ipynb` — ดาวน์โหลด Wikibooks revisions ที่ตรึงไว้ (ต้องเชื่อมต่ออินเทอร์เน็ต)
2. `backend/data/review_translations.ipynb` — ตรวจ revision/hash ตัวเลข และจำนวนรายการส่วนผสมเทียบต้นฉบับ
3. `backend/data/prepare_recipes.ipynb` — สร้าง CSV, metadata, รายงานคุณภาพ และ source manifest

`fetch_sources.ipynb` ดาวน์โหลด PyThaiNLP และ ChokF จาก revision ที่ตรึงไว้ พร้อมตรวจขนาด/SHA-256; จากนั้นดาวน์โหลด Wikibooks ตาม page IDs/revisions ที่ pin ไว้ เนื่องจาก raw ไม่ติดตามใน Git ต้องเชื่อมต่ออินเทอร์เน็ตเมื่อสร้าง raw บนเครื่องใหม่ คำแปล 100 คู่และ selection resources อยู่ใน Git เพื่อให้การสร้างผลซ้ำไม่ต้องแปลใหม่

## โครงสร้างโครงการ

```text
.
├── README.md
├── PLAN.md
├── pyproject.toml
├── .env.example
├── data/raw/                         # raw local; Git ignored
│   ├── pythainlp/
│   ├── chokf/
│   └── wikibooks/{th,en}/
├── dataset/                          # CSV พร้อมใช้
│   ├── สูตรอาหารทั่วไป.csv
│   ├── สูตรอาหารไทย.csv
│   ├── สูตรอาหารนานาชาติ.csv
│   └── metadata/                     # 5 CSV เชื่อมด้วยรหัสสูตร
├── backend/
│   ├── data/                          # ingest, translate review, cleaning notebooks
│   ├── retrieval/                     # 4 NLP/RAG experiment notebooks
│   ├── llm/grounded_answers.ipynb
│   └── src/food_rag/api/              # API placeholder
├── docs/                              # architecture, schema, sources, roadmap, manifest
├── reports/
│   ├── data_quality/
│   └── evaluation/
└── frontend/src/                      # UI placeholder
```

## ข้อจำกัดและการต่อยอด

- Corpus เป็นชุดเริ่มต้นสำหรับ baseline RAG ไม่ใช่คลังครบทุกเมนู; มีสูตร mockup 50 รายการที่ยังไม่ตรวจและไม่ทดลองทำ โดยตัวอย่าง Wikibooks อังกฤษไม่ได้ครอบคลุมทั้งหมวด และ corpus ยังต่ำกว่าเป้าหมายระยะยาว 3,000–5,000
- คำแปล 100 คู่ผ่าน structural check ของผู้ช่วย แต่ยังไม่ใช่ human-reviewed translation; ให้ทบทวนความหมาย/หน่วยก่อนใช้งานจริงในวงกว้าง
- จำนวนวัตถุดิบที่ไม่ระบุปริมาณ เวลา ความยาก ความเผ็ด และอุปกรณ์คง unknown หากไม่มีหลักฐาน
- สูตรชื่อซ้ำเลือกตัวแทนหนึ่งสูตรโดยไม่ผสมวิธีทำ; คู่ชื่อใกล้เคียงที่ไม่ชัดเก็บในรายงานให้ทบทวน
- สิทธิ์ที่ dataset card ประกาศไม่ยืนยันที่มาของต้นฉบับทุกรายการ; ตรวจเงื่อนไขก่อนเผยแพร่หรือให้บริการเชิงพาณิชย์
- API key สำหรับ provider ในอนาคตต้องอยู่ environment ฝั่ง backend ห้ามใส่ใน frontend, README หรือ Git

## เอกสาร

- [สถาปัตยกรรม](docs/architecture.md)
- [พจนานุกรมข้อมูล](docs/data_dictionary.md)
- [แหล่งข้อมูลและ attribution](docs/dataset_sources.md)
- [Roadmap](docs/roadmap.md)
- [รายงานคุณภาพข้อมูล](reports/data_quality/data_quality_report.md)
- [แผนโครงการ](PLAN.md)
