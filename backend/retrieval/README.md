# RAG baseline ด้วย notebook

กระบวนการเริ่มจาก Markdown 15 ไฟล์ที่เลือก รวม 1,329 เมนู แล้วสร้าง BM25 ภาษาไทยและ dense index ใน Qdrant เปรียบเทียบผลค้นสามแบบ ก่อนส่งสูตรเต็มให้ Typhoon ตอบคำถาม

แต่ละ notebook แบ่ง section ภาษาไทยและ cell ตามหน้าที่ baseline นี้รันขั้นเตรียมเอกสารและสร้าง index แล้วด้วย BGE-M3; ขั้นค้นคืน/ประเมินผลและการเรียก API ยังต้องรันแยกตามลำดับด้านล่าง

## เตรียม environment

ใช้ Python 3.10 ขึ้นไป ตัวอย่างนี้เลือก interpreter `python3.11` จาก root ของ repository:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebooks,rag]"
python -m ipykernel install --user --name thai-food-rag --display-name "Thai Food RAG"
jupyter lab
```

เลือก kernel `Thai Food RAG` ในทุก notebook ถ้ายังไม่มี `.env` ให้คัดลอก `.env.example` เป็น `.env` แล้วเติม `OPENTYPHOON_API_KEY` ด้วยตนเอง คีย์จำเป็นเฉพาะ notebook ตอบคำถาม ส่วน embedding ทำในเครื่อง ไม่ใช้ Typhoon เป็น embedding API

ค่าที่ปรับผ่าน `.env` ได้แก่ embedding model/revision/device, Qdrant URL/key และ Typhoon model/base URL/key ค่าเริ่มต้นของ device คือ `cpu`; เปลี่ยนเป็น `cuda` หรือ `mps` เมื่อติดตั้ง PyTorch ที่รองรับเครื่องแล้ว

## เริ่ม Qdrant

เปิดอีก terminal ที่ root:

```sh
docker run --rm --name thai-food-qdrant \
  -p 127.0.0.1:6333:6333 \
  -v "$(pwd)/backend/retrieval/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant:v1.16.3
```

ใช้ server image 1.16.3 คู่กับ Python client 1.16.2 ที่กำหนดใน `pyproject.toml` ข้อมูลอยู่ใน host directory `qdrant_storage/` แม้ปิด container ส่วน notebook 02 เป็นผู้สร้าง collection และบันทึกเวกเตอร์

ถ้ายังไม่เปิด Docker สามารถใช้ local persistence ได้โดยตั้งค่า `QDRANT_PATH=backend/retrieval/qdrant_storage_local` ใน environment ก่อนรัน notebook 02 และ 03 ระบบจะสร้างฐานข้อมูล Qdrant ใน path ดังกล่าวแทน server โดยไม่ใช้ in-memory mode

## ลำดับการใช้ notebook

| ไฟล์ | หน้าที่ | จุดโหลดโมเดลหรือเรียกบริการ |
|---|---|---|
| [01_prepare_documents.ipynb](01_prepare_documents.ipynb) | อ่านสูตร ตรวจซ้ำ แบ่งตามหัวข้อ/ย่อหน้าและ token budget บันทึก documents/chunks | section 5 โหลด tokenizer และ resolve model revision; ไม่มีน้ำหนักโมเดล |
| [02_build_indexes.ipynb](02_build_indexes.ipynb) | สร้าง embeddings และ BM25 แล้ว upsert ลง Qdrant | section 3 โหลด embedding model; 4 embed; 6–7 ติดต่อ Qdrant |
| [03_search_recipes.ipynb](03_search_recipes.ipynb) | ค้น BM25/dense/hybrid รวม chunk เป็นสูตร และส่งสูตรเต็มต่อให้ LLM | section 3 โหลดโมเดลเพื่อ embed เฉพาะคำถาม; 4 เปิดดัชนีเดิม |
| [04_evaluate_retrieval.ipynb](04_evaluate_retrieval.ipynb) | อ่านอันดับจริง สร้าง review pool และคำนวณสาม metric | ไม่มีโมเดล ไม่มี Qdrant/LLM calls |
| [grounded_answers.ipynb](../llm/grounded_answers.ipynb) | อ่านสูตรที่ค้นได้ จัด context สร้าง prompt และแสดงคำตอบพร้อม citation | section 7 เรียก Typhoon หนึ่งครั้ง; ไม่มี embedding/retrieval ซ้ำ |

สำหรับถามตอบ ให้รัน 01 → 02 → section 1–8 ของ 03 → notebook LLM การเปลี่ยนคำถามทำที่ `QUESTION` ใน 03 แล้วรัน section 7–8 ใหม่ก่อนรัน LLM อีกครั้ง ไฟล์ LLM อ่านคำถามจาก context เดียวกัน จึงไม่ใช้ผลค้นจากคำถามอื่น

สำหรับ benchmark ให้ตั้ง `RUN_BATCH=True` ใน section 9 ของ 03 แล้วรัน section 10 เพื่อเก็บอันดับทั้งสามวิธี จากนั้นเปิด 04 เลือก `SESSION` และ `RUN_ID` ค่า `None` เลือก run ล่าสุดของ session นั้น ใช้ dev ปรับพารามิเตอร์ก่อน และใช้ test หลังล็อก configuration

## วิธีค้นของ baseline

- ใช้ `BAAI/bge-m3` เป็น embedding model — รองรับหลายภาษา ให้เวกเตอร์ 1024 มิติ และรับ sequence ยาวสูงสุด 8192 tokens **ไม่ใช้ passage/query prefix** ต่างจาก E5 — ทั้งเอกสารและคำถาม encode โดยตรงไม่ต้องเติม prefix
- ขนาดปัจจุบัน 384 tokens นับรวม prefix/ชื่อเมนู สูตรสั้นเก็บทั้งบท สูตรยาวเก็บเป็น chunk ตามหัวข้อ/ย่อหน้าพร้อมชื่อสูตรและ H3 เป็นบริบท ใช้ overlap 48 tokens เฉพาะย่อหน้ายาวที่ต้องตัดเป็น windows และไม่ให้ chunk ข้ามสูตร; เนื้อสูตรเต็มคงอยู่ใน `documents.jsonl` สำหรับ LLM/citation
- ตารางสั้นเก็บทั้งบล็อก ตารางยาวแบ่งตามแถวและทำซ้ำหัวตาราง หากหนึ่งแถวยังเกินงบหรือรูปแบบตารางผิดจะหยุดแจ้งก่อน embed ข้อความเต็มยังอยู่ใน documents และถูกส่งกลับมาใช้ตอนตอบ
- BM25 ใช้ `PyThaiNLP newmm` และ `BM25Okapi(k1=1.5, b=0.75)`; dense ใช้ cosine กับเวกเตอร์ที่ normalize แล้ว; hybrid รวมอันดับแบบ RRF ที่ระดับสูตรด้วย `rrf_k=60`
- อ่านได้สูงสุด 200 chunks ต่อดัชนี รวมกลับเป็น candidate recipes สูงสุด `fetch_k=20` แล้วใช้ `top_k=5` สำหรับตัวอย่างถามตอบ ค่าเหล่านี้เป็น baseline ที่ต้องทดลองต่อ ตัวกรองที่แคบอาจทำให้ candidate pool ได้สูตรน้อยกว่าที่ขอ
- ตัวกรองหมวด/ประเภทเป็น optional แบบตรง ส่วน MenuFusion ยังมี `meal_type=None` จึงไม่ผ่านตัวกรองประเภทที่ระบุจนกว่าจะตรวจและกำหนดประเภทจริง
- ยังไม่มีตัวแยกวัตถุดิบ/คำพ้องที่ตรวจแล้ว หรือ hard filter เรื่องเวลา/การแพ้อาหาร การค้นเงื่อนไขเหล่านี้ใช้ข้อความและความหมาย ส่วน LLM ต้องอ่านสูตรและบอกข้อขัดแย้งตาม prompt จึงต้องใช้ผล eval ตรวจข้อจำกัดของ baseline ต่อ

## ไฟล์ที่แต่ละขั้นสร้าง

ทุกไฟล์ด้านล่างอยู่ใน `backend/retrieval/` และจะเกิดเมื่อผู้ใช้รัน notebook:

| ไฟล์หรือโฟลเดอร์ | ผู้สร้าง | ใช้ต่อในขั้นใด |
|---|---|---|
| `documents.jsonl` | 01 | สูตรเต็มพร้อมตำแหน่งสำหรับ 02/03/04/LLM |
| `chunks.jsonl` | 01 | ข้อความค้นคืน, UUID, recipe_key และ token count สำหรับ 02/03 |
| `lexical.json` | 02 | tokens และลำดับ chunk สำหรับสร้าง BM25 ในหน่วยความจำของ 03 |
| `index_manifest.json` | 01/02 | corpus/artifact hashes, model revision, chunk config, collection และ package versions |
| `qdrant_storage/` | Qdrant ผ่าน 02 | เวกเตอร์และ payload ที่ persist ในเครื่อง |
| `retrieved_context.json` | 03 | คำถามกับสูตรเต็มที่เลือกให้ LLM อ่าน |
| `model_cache/` | tokenizer/embedding loader | cache ที่ใช้ซ้ำระหว่าง 01/02/03 |

ติดตาม `index_manifest.json` ใน Git โดยไฟล์เริ่มต้นมี `stage=not_built` และไม่มีผลสร้างดัชนีสมมติ ส่วน JSONL, lexical index, context, model weights และ Qdrant data ถูกละเว้นจาก Git เป็น artifacts ที่สร้างใหม่ได้ ไม่ใช่ master dataset เพิ่มอีกชุด

01 resolve revision เป็น commit SHA จริงก่อนบันทึก; 02/03 ใช้ SHA นั้น สร้าง collection ตาม build_id และ upsert UUID เดิมเมื่อรันซ้ำ ไม่ลบ collection เก่าอัตโนมัติ เมื่อ Markdown เปลี่ยนต้องรัน 01/02 ใหม่ก่อนค้น หาก artifacts หรือจำนวน points ไม่ตรงกันจะหยุดแจ้งข้อผิดพลาด

## การตอบและการประเมิน

LLM ส่งสูตรเต็มสูงสุด 3 บทภายใต้งบ 18,000 ตัวอักษรซึ่งเป็น character budget ไม่ใช่ tokenizer ของ Typhoon ไม่ตัดบทกลางส่วนผสม/วิธีทำ สูตรที่ส่งไม่ครบงบจะถูกข้ามและแสดงชื่อไว้ ใช้ label `[S1]`, `[S2]` อ้างกลับไปยังชื่อและไฟล์จริง การตรวจ label ไม่ได้ยืนยันความถูกต้องของทุกข้อความที่โมเดลตอบ

ผล batch อยู่ใน `reports/evaluation/runs/{dev,test}/{run_id}/` มีอันดับของแต่ละ mode และ run manifest ส่วน 04 จะบันทึกไฟล์ผลวัดใน run เดียวกัน โดยสร้างไฟล์ผู้ตรวจ `evaluation/annotations/review_pool_{session}_{run_id}.csv` แยกออกจากรายงาน ข้อมูลคำถามต้นฉบับยังมีเพียงสองคอลัมน์ที่ `evaluation/questions/`

04 แสดง nDCG@5, Pooled Recall@20 และ MRR@10 พร้อมจำนวนข้อที่วัดได้ แยกตามระดับและสถานการณ์ เมื่อมีอันดับที่ยังไม่มีป้ายซึ่งอาจเปลี่ยนคะแนนจะแสดง N/A; qrels ที่มีตอนนี้ยังเป็นร่าง จึงใช้ dev แบบ provisional ได้ ค่าเริ่มต้นของ test ต้องใช้คะแนนที่คนยืนยันแล้ว ในไฟล์ review pool ให้ผู้ตรวจกรอก `relevance=0–3` และ `review_status=approved` หลังตกลงผลร่วมกัน แล้วรัน section 6 เป็นต้นไปใหม่เพื่อรักษาและใช้คะแนนที่กรอกไว้

## เอกสารทางการที่ใช้ประกอบโค้ด

- [BGE-M3 model card: ขนาดเวกเตอร์และวิธีใช้](https://huggingface.co/BAAI/bge-m3)
- [Sentence Transformers: model และ encode](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)
- [Qdrant quickstart](https://qdrant.tech/documentation/quickstart/) และ [server 1.16.3](https://github.com/qdrant/qdrant/releases/tag/v1.16.3)
- [PyThaiNLP tokenization](https://pythainlp.org/docs/5.1/api/tokenize.html) และ [rank_bm25](https://github.com/dorianbrown/rank_bm25)
- [Typhoon API reference](https://docs.opentyphoon.ai/en/api-reference/) และ [model IDs](https://docs.opentyphoon.ai/en/models/)
