# คัมภีร์สูตรอาหารสำหรับค้นหาและเรียนรู้ด้วย RAG

## ภาพรวม

โครงการนี้จัดทำคลังสูตรอาหารภาษาไทยสำหรับผู้ที่มีวัตถุดิบอยู่แล้ว อยากค้นชื่อเมนู หรืออยากเรียนรู้วิธีทำอาหารหลากหลายประเภท เป้าหมายคือพัฒนาเป็นผู้ช่วยทำอาหารที่ค้นสูตรจากหลักฐานในคลัง แล้วให้โมเดลภาษาช่วยอธิบายโดยไม่แต่งปริมาณ เวลา หรือขั้นตอนที่ไม่มีข้อมูลรองรับ

คลังสูตรภาษาไทยเป็น Markdown ที่อ่านเหมือนตำราอาหารและเป็นข้อมูลหลักสำหรับ RAG ระบบตั้งใจวิเคราะห์คำถามภาษาไทยและวัตถุดิบที่ผู้ใช้มี ค้นชื่อและความหมายของสูตร จัดอันดับตัวเลือกพร้อมข้อมูลที่มี/ขาด แล้วส่งหลักฐานให้ LLM เรียบเรียงผ่าน backend ไปยังเว็บภาษาไทย

งานด้าน NLP ครอบคลุมการปรับรูป Unicode การตัดคำไทย การจัดการชื่อเรียกและคำปฏิเสธ การค้นคำตรงร่วมกับ embedding และการประเมิน retrieval ด้วยคำถามจำลองที่อ้างอิงสูตรจริง

## คลังสูตร

| หมวด | จำนวนสูตร |
|---|---:|
| สูตรอาหารทั่วไป | 59 |
| สูตรอาหารไทย | 1,138 |
| สูตรอาหารนานาชาติ | 102 |
| MenuFusion | 30 |
| **รวม** | **1,329** |

คลังที่เลือกมี Markdown 15 ไฟล์: สามหมวดหลัก 14 ไฟล์ใช้ `## ชื่อเมนู`; transcript MenuFusion หนึ่งไฟล์ใช้ `##` เป็นหมวดและ `###` เป็นชื่อเมนู มีสูตร mockup เดิม 50 บทที่ยังไม่ได้ตรวจทานรายสูตรหรือทดลองทำ โดยบันทึกข้อจำกัดนี้ไว้นอกข้อความสูตร

```text
dataset/
├── MenuFusion.md                  # ข้อความถอด 30 เมนูตามลำดับหนังสือ; เลือกเป็น input ของ RAG
├── MenuFusion_FreeBook.pdf        # PDF ต้นทาง
├── สูตรอาหารฟิวชั่น/               # บทสูตรอีก representation; ไม่โหลดซ้ำเข้า RAG
├── สูตรอาหารทั่วไป/
│   ├── อาหารคาว.md
│   ├── ของหวาน.md
│   ├── เครื่องดื่ม.md
│   └── ของทานเล่น.md
├── สูตรอาหารไทย/
│   ├── อาหารคาว.md
│   ├── ของหวาน.md
│   ├── เครื่องดื่ม.md
│   ├── ของทานเล่น.md
│   └── เครื่องเคียง.md
└── สูตรอาหารนานาชาติ/
    ├── อาหารคาว.md
    ├── ของหวาน.md
    ├── เครื่องดื่ม.md
    ├── ของทานเล่น.md
    └── เครื่องเคียง.md
```

ในชุด input ที่เลือก แต่ละสูตรอยู่เพียงแห่งเดียว ไม่มีรหัสสูตรหรือ URL ต้นทางปะปนในข้อความสำหรับ RAG รายการแหล่งข้อมูล การเปลี่ยนแปลง และการตัดสินสูตรซ้ำเก็บแยกไว้นอก `dataset/` ที่ [แหล่งข้อมูลและ attribution](docs/dataset_sources.md) และ [แผนผังการย้ายสูตร](reports/data_quality/migration_map.csv)

### MenuFusion FreeBook: ข้อความถอดและบทสูตรผู้สมัคร

หนังสือ *รังสรรค์เมนูฟิวชั่นด้วยผัก ผลไม้ 100 กรัม* มี 94 หน้าและระบุ 30 เมนู ได้แก่ อาหารว่าง 10 เมนู อาหารจานหลัก 10 เมนู และเครื่องดื่ม 10 เมนู ไฟล์ `dataset/MenuFusion.md` ถอดตามลำดับและรูปแบบการเล่าในหนังสือจากเลขหน้าพิมพ์ 9–81 (PDF หน้า 10–82) โดยคงชื่อหมวด ชื่อเมนู คำบอกส่วนประกอบ และวิธีปรุงไว้ตามต้นฉบับ จัดรายการส่วนประกอบเป็นย่อหน้าตามกลุ่มเดิม คงขั้นตอนที่หนังสือเรียงเลขไว้ และทำเฉพาะตารางคุณค่าทางโภชนาการเป็น Markdown table แนวนอนตามตารางในหนังสือ แก้ช่องว่าง/อักขระไทยที่เพี้ยนและเศษส่วนเฉพาะจุดที่ตรวจเทียบกับภาพหน้าแล้ว โดยใช้ text layer ไม่ต้อง OCR ทั้งช่วง

ผู้ใช้ยืนยันว่าได้รับอนุญาตให้นำ MenuFusion มาใช้ในโครงการแล้ว การตรวจซ้ำก่อนหน้าเทียบ 30 บทในโฟลเดอร์สูตรฟิวชั่นกับคลังหลัก ส่วน transcript ที่เลือกใช้ตรวจชื่อหลัง normalize แล้วไม่พบชื่อซ้ำตรงตัวกับคลังหลัก บทสูตรในโฟลเดอร์ฟิวชั่นบางเมนูมีเนื้อหาต่างจาก transcript จึงใช้ข้อความจากหนังสือเป็นหลัก รายละเอียดและขอบเขตการตรวจอยู่ใน [รายงานตรวจเมนูซ้ำ MenuFusion](reports/data_quality/menufusion_duplicate_review.md)

ตัว PDF มี text layer จึงเริ่มถอดข้อความโดยตรงได้ ไม่ต้อง OCR ทั้งเล่มก่อน อย่างไรก็ตาม PDF ใช้ mapping ฟอนต์ไทยที่ทำให้ตัวถอดข้อความบางแบบคืนอักขระผิดหรือแทนด้วยอักขระเสียหาย และการทดลอง OCR หน้าเมนูหนึ่งหน้าก็อ่านชื่อ/คำไทยผิดหลายจุด จึงควรถอดข้อความด้วย PyMuPDF ก่อน แล้วเทียบกับภาพหน้าเอกสารและแก้คำที่เพี้ยนทีละหน้า ใช้ OCR เฉพาะหน้าที่ภาพแสดงข้อความสูตรแต่ไม่มี text layer ที่ใช้ได้ และตรวจผล OCR กับภาพต้นฉบับทุกครั้ง; ในช่วงที่เลือกมี 18 หน้าไม่มี text layer ซึ่งตรวจภาพแล้วเป็นภาพอาหารหรือหน้าคั่น ไม่มีข้อความสูตรให้ OCR

allowlist สำหรับ corpus ที่เลือกประกอบด้วยสามหมวดหลัก 1,299 บทและ transcript MenuFusion 30 เมนู รวม 1,329 เมนู โดยไม่โหลดโฟลเดอร์ `dataset/สูตรอาหารฟิวชั่น/` ซ้ำ โน้ตบุ๊กเตรียมข้อมูลตรวจยอดและรูปแบบของแต่ละแหล่งแยกกัน

คำสั่งถอดเฉพาะเลขหน้าพิมพ์ 9–81 (PDF หน้า 10–82) คือ `pdftotext -f 10 -l 82 -layout dataset/MenuFusion_FreeBook.pdf tmp/pdfs/MenuFusion_FreeBook_p09-81.txt`; หากใช้ PyMuPDF ให้เลือก `doc[9:82]` เพราะดัชนีเริ่มที่ 0 และปลายช่วงไม่รวม

หน้า [FreeBook ของสถาบันโภชนาการ มหาวิทยาลัยมหิดล](https://inmu.mahidol.ac.th/th/freebook/) มีรายการดาวน์โหลดแต่ไม่แสดง open license อย่างชัดเจน; ผู้ใช้ยืนยันว่าได้รับอนุญาตให้นำชุดนี้มาใช้ในโครงการแล้ว โดยบันทึกการยืนยันไว้ใน manifest ไม่มีเอกสารเงื่อนไขสิทธิ์แนบใน repository

## รูปแบบบทสูตร

บทสูตรประกอบด้วยชื่อเมนู บทเกริ่น ส่วนผสม การเตรียม วิธีปรุง และข้อควรรู้หรือข้อมูลเวลา/จำนวนเสิร์ฟเมื่อแหล่งข้อมูลระบุจริง ส่วนที่ไม่ทราบจะไม่สร้างหัวข้อว่างและไม่เติมค่าคาดเดา วัตถุดิบและวิธีทำยึดตามสูตรต้นทางที่เลือก หากข้อมูลต้นทางสั้น บทจะคงรายละเอียดเท่าที่มีและบันทึกข้อจำกัดไว้ใน [รายงานคุณภาพ](reports/data_quality/data_quality_report.md)

## แนวทางทำ NLP และ RAG

**ลำดับการทำงานปัจจุบัน**

1. อ่านสูตรจาก Markdown เป็น document แล้วใช้ E5 tokenizer นับ token เพื่อแบ่ง chunk ไม่เกิน 384 tokens และ overlap 64 เฉพาะย่อหน้ายาว
2. ใช้ tokenizer และโมเดล BGE-M3 สร้าง embedding ของ chunk แล้วเก็บ vector กับ chunk ID ใน Qdrant Cloud ส่วน lexical index ใช้ PyThaiNLP newmm ตัดคำไทยก่อนคำนวณ BM25/BM25F
3. เมื่อมีคำถามค้นสูตรทั่วไป ระบบสร้าง query embedding ด้วย BGE-M3 แล้วค้น Qdrant พร้อมค้น lexical ก่อนยุบ chunk เป็นสูตร กรองเงื่อนไขและรวมอันดับด้วย RRF บางคำถามชื่อสูตรตรงหรือไม่มีผู้สมัคร lexical จะจบก่อนเรียก dense
4. การประเมินเรียก hybrid function เดียวกับ API เพื่อเก็บอันดับก่อนเปิดป้าย ส่วนแชตตรวจ context และเงื่อนไขเพิ่มเติมแล้วเลือกสูตรส่งให้ Typhoon หรือแสดงคำตอบจากสูตรโดยตรงตามประเภทคำถาม

คำขอเมนูง่ายที่ระบบแยกได้ใช้การผสมอันดับอีกแบบ ร่วมกับข้อมูลจำนวนรายการส่วนผสมจากคลัง จึงไม่ควรนำผลประเมินวิธีเดิมมาอ้างว่าเป็นคะแนนของวิธีใหม่นี้ ดูวิธีทดลองและจุดที่ยังผิดใน [รายงาน QA](docs/simple_retrieval_qa.md)

ดูแผนภาพและข้อยกเว้นของแต่ละเส้นทางได้ใน [สถาปัตยกรรม](docs/architecture.md)


งานนี้เป็นโครงการด้าน NLP โดยใช้การค้นคืนเอกสารร่วมกับโมเดลภาษา ขั้นตอนที่วางไว้มีดังนี้:

1. **ทำความเข้าใจคำถามภาษาไทย** — แยกเจตนาว่าต้องการค้นเมนูจากวัตถุดิบ ค้นชื่อสูตร หรือถามวิธีทำ พร้อมดึงเงื่อนไขอย่างประเภทอาหาร ความเผ็ด ความง่าย และเวลาที่ผู้ใช้ระบุ
2. **ปรับรูปคำและตัดคำ** — ทำ Unicode/ช่องว่างให้สม่ำเสมอ จัดการคำสะกดหรือชื่อเรียกที่มีหลักฐาน และทดลองตัวตัดคำภาษาไทย เช่น PyThaiNLP เพื่อช่วยค้นคำวัตถุดิบและชื่อเมนู การตัดคำเป็นส่วนเตรียมดัชนี ไม่เปลี่ยนถ้อยคำในตำรา
3. **สร้างเอกสารค้นคืนจาก Markdown** — อ่านสามโฟลเดอร์หลักและ transcript MenuFusion; สูตรหลักเริ่มที่ `##` ส่วนหนังสือเริ่มเมนูที่ `###` ใต้หมวด `##` หนึ่งเมนูเป็นหนึ่งเอกสาร หากยาวให้แบ่งภายในสูตรและรักษาตาราง/บริบท ไม่ให้ chunk คร่อมเมนู
4. **ค้นทั้งคำตรงและความหมาย** — ใช้ lexical ร่วมกับ dense retrieval จาก Qdrant Cloud และประเมินผลก่อนเลือกวิธีใช้จริง
5. **จัดอันดับตามวัตถุดิบและข้อจำกัด** — ใช้รายการวัตถุดิบในบทสูตรตรวจของที่มีและของที่ขาด ส่วนเวลาใช้กรองได้เฉพาะสูตรที่ระบุเวลาไว้จริง ค่าไม่ทราบต้องไม่ถูกตีความว่าเป็นศูนย์
6. **เรียบเรียงคำตอบแบบยึดหลักฐาน** — ส่งสูตรที่ค้นได้ให้ LLM อธิบาย แยกวัตถุดิบที่มี/ขาด และระบุเมื่อข้อมูลไม่มี คำตอบต้องไม่สร้างปริมาณ เวลา หรือขั้นตอนใหม่แทนต้นฉบับ
7. **ประเมิน retrieval** — วัด Precision, Recall, nDCG และ MRR หลายค่า K บน dev และ test พร้อมจำนวนรายการที่ยังไม่มีป้าย

ระบบค้นผู้สมัครเพื่อส่งให้แชตตรวจเงื่อนไขก่อนเลือกแสดงสูตร Notebook 03 เก็บอันดับถึง 100 เพื่อใช้ประเมินคุณภาพต้นอันดับและความครอบคลุม

ตำแหน่งอ้างอิงภายในระบบใช้เส้นทางไฟล์กับชื่อเมนู เช่น `สูตรอาหารไทย/อาหารคาว.md — ผัดซีอิ๊วหมูชิ้น` ไม่ต้องฝังรหัสเทคนิคในเนื้อหา สูตรจากเว็บไซต์เดิมตรวจย้อนกลับได้จากทะเบียนแหล่งข้อมูลแยกต่างหาก

## การประเมิน RAG

ชุดทดสอบมีคำถามจำลอง 120 ข้อที่เขียนเป็นภาษาผู้ใช้ แบ่ง [dev](evaluation/questions/dev.csv) และ [test](evaluation/questions/test.csv) ชุดละ 60 ข้อ ไฟล์ที่ป้อนเข้าระบบมีเพียง `ข้อ,คำถาม` ส่วนระดับง่าย/กลาง/ยาก เหตุผลการจัดระดับ และ qrels อยู่ใน `evaluation/annotations/` แยกจาก input และรายงานผล

ระดับง่ายเป็นคำขอทั่วไปทั้งค้นชื่อเมนูและบอกวัตถุดิบที่มี เช่น “มีไข่กับหมูสับ ทำอะไรกินดี” ระดับกลางเพิ่มการเข้าใจความหมายหรือความต้องการเฉพาะ เช่น “อยากกินเมนูไข่แบบไม่ต้องทอด” ระดับยากต้องรวมหลายเงื่อนไขหรือเชื่อมหลายส่วนของสูตร เช่น ต้องใช้ไข่กับหมูสับ ให้เนื้อนุ่ม ไม่ทอด และไม่ใส่นม แต่ละชุดมีระดับละ 20 ข้อ รายละเอียดและเหตุผลรายข้ออยู่ใน [คู่มือชุดทดสอบ](evaluation/README.md)

การประเมินใช้ Precision เพื่อดูสัดส่วนผลค้นที่ตรงใน K อันดับแรก, Recall เพื่อดูสัดส่วนสูตรตรงที่ค้นพบ, nDCG เพื่อดูความเกี่ยวข้องตามอันดับ และ MRR เพื่อดูอันดับแรกที่พบสูตรตรง ป้ายที่ยังไม่ตรวจอาจทำให้คะแนนคลาดเคลื่อน และชุด test เคยถูกใช้ระหว่างพัฒนา ผลรันและรายงานรวมเก็บไว้ในเครื่อง

## คำถามที่ระบบตั้งใจรองรับ

ผู้ใช้อาจถามว่า “มีไข่ ข้าวสวย และต้นหอม ทำอะไรได้บ้าง”, “ผัดซีอิ๊วทำอย่างไร”, “อยากได้เมนูทำง่าย”, หรือ “ขออาหารรสอ่อน” การค้นความหมายช่วยหาเมนูใกล้เคียงได้ แต่คลังปัจจุบันยังไม่ได้ติดป้ายความเผ็ด ความยาก หรือความเหมาะกับผู้ป่วยอย่างเป็นระบบ จึงต้องตอบเฉพาะสิ่งที่สูตรรองรับและขอข้อมูลเพิ่มเมื่อจำเป็น

สูตรไม่ได้รับรองว่าไม่มีสารก่อภูมิแพ้หรือเหมาะกับโรคใด การไม่พบชื่อวัตถุดิบในข้อความไม่ยืนยันว่าอาหารปลอดภัย เพราะอาจมีส่วนผสมแฝงหรือการปนเปื้อนระหว่างปรุง

## เครื่องมือและส่วนประกอบ

- **Python และ Jupyter Notebook** — ตรวจแหล่งข้อมูล จัดรูปแบบ และตรวจคลัง Markdown
- **PyThaiNLP** — ใช้ `newmm` ตัดคำภาษาไทยก่อนทำ lexical retrieval
- **BM25/การค้นคำ** — จับชื่อ วัตถุดิบ และเนื้อหาสูตรที่ตรงกัน; Notebook 02 สร้าง BM25F index ในเครื่อง ส่วน BM25 ของเว็บใช้ memory
- **BGE-M3** ใช้ค้นความหมายเมื่อมีโมเดลในเครื่อง ส่วน tokenizer ของ multilingual-e5-small ใช้แบ่งข้อความใน Notebook 01
- **Qdrant** — dense index สำหรับ hybrid retrieval ในเว็บและการประเมินปัจจุบัน โดยไม่ commit vector data
- **LLM provider interface** — มี Typhoon adapter สำหรับตอบจากสูตรที่ค้นได้ อ่าน API key จาก `.env` ฝั่ง backend
- **FastAPI และเว็บภาษาไทย** ใช้ retrieval เดียวกับ Notebook 03 และส่งบริบทคำถามต่อเนื่องจากแท็บที่เปิดอยู่

Embedding สำหรับค้นความหมายและ LLM สำหรับเรียบเรียงคำตอบเป็นคนละส่วน ต้องเลือกและประเมินแยกกัน

## การอ่านคลังสูตร

เปิด Markdown ใน `dataset/` ได้โดยตรง; input ที่เลือกสำหรับ RAG คือสามโฟลเดอร์หลักและ `dataset/MenuFusion.md` เท่านั้น `backend/retrieval/01_prepare_documents.ipynb` อ่านต้นฉบับโดยไม่แก้ Markdown แล้วสร้าง runtime documents/chunks ตัวตรวจ corpus อยู่ใน `backend/data/prepare_recipes.ipynb` ชุดคำถามอยู่ใน `evaluation/` และผลวัดหลังรันอยู่ใน `reports/evaluation/`



โน้ตบุ๊ก `backend/data/prepare_recipes.ipynb` ใช้ตรวจความครบและเรียงบทเดิมอย่างคงที่ ไม่สร้างร้อยแก้วใหม่หรือเขียนทับบทที่แก้ไว้

## ติดตั้ง รันเว็บ และรัน Lab

คำสั่งทั้งหมดเริ่มจากราก repository ใช้ Python 3.10 ขึ้นไป เว็บเสิร์ฟจาก FastAPI โดยตรง

### 1. ติดตั้งครั้งแรก

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebooks,rag,web,evaluation]"
test -f .env || cp .env.example .env
```

ชุด `rag` ติดตั้ง dependency สำหรับ BGE-M3 และ Qdrant รวม torch ตามการตรวจ version ของ manifest ปัจจุบัน ส่วน `evaluation` เพิ่มเครื่องมือทดลอง Backend อ่าน `.env` เอง; เว็บโหมดเริ่มต้นต้องมี Qdrant URL/key ตาม collection ส่วนโหมด `RETRIEVAL_WEB_MODE=lexical` ค้นในเครื่องโดยไม่ใช้ Qdrant

### 2. เตรียมคลังและเปิดเว็บ

```sh
source .venv/bin/activate
python -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=1800 backend/retrieval/01_prepare_documents.ipynb
python -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=1800 backend/retrieval/02_build_indexes.ipynb
python -m uvicorn food_rag.api.app:app --host 127.0.0.1 --port 8000
```

Notebook 01 อาจโหลด tokenizer E5 ในรอบแรกเพื่อแบ่ง chunk ในเครื่องนี้ไฟล์ fast tokenizer ที่แคชมีขนาดประมาณ 16 MiB รอบเตรียมคลังโหลดเฉพาะ tokenizer เมื่อมี cache แล้วใช้ `HF_HUB_OFFLINE=1` ได้

เปิด [หน้าเว็บ](http://127.0.0.1:8000) และดูโหมดค้นที่ [API health](http://127.0.0.1:8000/api/health) ตัวอย่างการใช้คือพิมพ์ “มีไข่ ทำอะไรกินดี” แล้วถามต่อ “ใช้ไข่กี่ฟอง” ปุ่ม **เริ่มแชทใหม่** ใช้ล้างบริบทของแท็บ

เว็บใช้ `guarded_hybrid`: ค้น lexical ด้วย BM25/BM25F แล้วผสานผล Qdrant Cloud ที่สร้างเวกเตอร์คำถามด้วย BGE-M3 ในเครื่อง ด้วย Reciprocal Rank Fusion (RRF k=60) ตั้งแต่ต้นอันดับ ตอนเริ่มเว็บระบบโหลดดัชนีและโมเดล พร้อมตรวจการเชื่อม Qdrant ก่อนรับคำขอ หากเตรียมไม่สำเร็จจะบอกข้อผิดพลาดและไม่เริ่มเซิร์ฟเวอร์; `GET /api/health` แสดงการตั้งค่าแต่ไม่ได้ตรวจการเชื่อมต่อใหม่ทุกครั้ง หาก Qdrant ขัดข้องภายหลัง API จะแจ้ง 503 ตั้ง `RETRIEVAL_WEB_MODE=lexical` เพื่อใช้งาน lexical อย่างเดียว SQLite BM25 postings มีไว้สำหรับการทดลอง แต่เส้นทางเว็บปัจจุบันบังคับใช้ memory แม้ตั้ง `RETRIEVAL_LOCAL_INDEX=sqlite` ส่วน BM25F ใช้ไฟล์ index ในเครื่อง Qdrant collection ปัจจุบันเก็บ dense vectors การใช้ BM25 ใน Qdrant ต้องสร้าง sparse index และประเมิน tokenizer ภาษาไทยกับอันดับใหม่ก่อนนำมาแทน

เมื่อมี Typhoon API ระบบใช้ประวัติล่าสุดสูงสุด 6 turn แยกคำถามทั่วไปและคำถามสูตร คำถามเชิงแนวคิดด้านอาหารและน้ำหนักใช้ความรู้ทั่วไปของ LLM โดยไม่ค้นสูตร ส่วนคำถามที่ระบุวัตถุดิบหรือสูตรใช้ retrieval; หากถามผลต่อน้ำหนักของสูตรใดโดยเฉพาะ LLM วิเคราะห์เชิงคุณภาพจากส่วนผสม/วิธีปรุงและความรู้ทั่วไป โดยแยกจากข้อเท็จจริงในสูตรและไม่แต่งตัวเลขโภชนาการ คำตอบที่อ้างสูตรมีลิงก์ต้นฉบับ การตรวจด้วยโมเดลยังอาจผิดพลาด [รายละเอียด API](backend/src/food_rag/api/README.md)

### 3. เปิด Notebook และวัด dev กับ test

```sh
source .venv/bin/activate
python -m jupyter lab
```

| ลำดับ | Notebook | ดูอะไรได้ |
|---|---|---|
| 01 | [Prepare](backend/retrieval/01_prepare_documents.ipynb) | งบ 384 tokens และ overlap 64 เฉพาะหน้าต่างย่อหน้ายาว |
| 02 | [Index](backend/retrieval/02_build_indexes.ipynb) | สร้าง BM25F พร้อมตรวจ embedding และ Qdrant collection |
| 03 | [Search](backend/retrieval/03_search_recipes.ipynb) | เรียก method เดียวกับ Backend API และบันทึกอันดับ dev/test ก่อนอ่านป้าย |
| 04 | [Run Eval](backend/retrieval/04_evaluate_retrieval.ipynb) | อ่านผลค้นจาก 03 แล้วแสดงตาราง Precision, Recall, nDCG, MRR ที่ @1/@3/@5/@10/@20/@100 |
| 05 | [Compare](backend/retrieval/05_compare_retrieval.ipynb) | แสดงกราฟ dev และ test ใน Notebook พร้อมคะแนนทศนิยม |
| 06 | [Retrieval latency](backend/retrieval/06_measure_retrieval_latency.ipynb) | วัดคำถาม dev/test ทุกข้อ แสดง median, P95, mean และกราฟเวลาแต่ละขั้น โดยไม่เรียก LLM |
| LLM | [Grounded Answers](backend/llm/grounded_answers.ipynb) | ดูตัวอย่างผลค้นและ prompt ที่เว็บใช้ ตั้ง `LLM_RUN_TYPHOON=1` เพื่อเรียกแชทจริง และตั้ง `LLM_RUN_FOLLOWUP=1` เพิ่มเมื่อต้องการถามต่อ |

รันประเมินจาก terminal หลังเตรียมคลังได้เช่นกัน

```sh
HF_HUB_OFFLINE=1 python -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=1800 \
  backend/retrieval/02_build_indexes.ipynb backend/retrieval/03_search_recipes.ipynb \
  backend/retrieval/04_evaluate_retrieval.ipynb backend/retrieval/05_compare_retrieval.ipynb
```

Notebook 03 เก็บอันดับก่อนอ่าน qrels ใน `reports/evaluation/search_runs/` และ Notebook 04 วัดผลใน `reports/evaluation/notebook_runs/` Notebook 05 แสดงผลล่าสุดและเทียบผลเก่าเมื่อมีไฟล์เปรียบเทียบอยู่ในเครื่อง รายงานรวมไม่อยู่ใน repository ดูขั้นตอนใน [Retrieval Lab](backend/retrieval/README.md)

### 4. สร้างใหม่และล้างผลชั่วคราว

- **อัปเดตแพ็กเกจ** เปิด `.venv` แล้วใช้คำสั่งติดตั้งในข้อ 1 ซ้ำ หากต้องการ environment ใหม่ ให้ปิดเว็บและ Jupyter แล้วเปลี่ยนชื่อ `.venv` เป็น `.venv-backup` ก่อนสร้างใหม่
- **สร้างเอกสารหรือ BM25F ใหม่** รัน 01 แล้ว 02 ตามลำดับ Notebook 02 สร้างดัชนี BM25F และตรวจ Qdrant collection เดิมแบบอ่านอย่างเดียว หาก corpus เปลี่ยน ต้องสร้าง dense collection รุ่นใหม่ก่อนใช้งาน
- **เตรียม corpus รุ่นใหม่แยกจาก Qdrant ที่ใช้อยู่** ตั้ง `RETRIEVAL_PREPARE_DIR=data/indexes/staging` ตอนรัน 01 แล้วตรวจ corpus และดัชนีใหม่ก่อนสลับ manifest
- **ล้างผลทดลองเก่า** ย้ายเฉพาะโฟลเดอร์ run ที่เลือกจาก `reports/evaluation/notebook_runs/` หรือ `comparisons/` ไปเก็บสำรอง ป้ายและคำถามอยู่ใน `evaluation/` คนละตำแหน่ง

### 5. ทดสอบระบบและหน้าเว็บ

```sh
source .venv/bin/activate
python -m unittest discover -s tests

# เปิดเว็บที่ port 8000 ใน terminal อีกหน้าหนึ่งก่อน
cd frontend
PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm ci
QA_BASE_URL=http://127.0.0.1:8000 npm run test:browser
```

ชุด Playwright ต้องใช้ Node.js 20 ขึ้นไปและ Google Chrome ที่ติดตั้งอยู่แล้ว โดยจำลอง API เพื่อทดสอบการแสดงผลและการส่งบริบทโดยไม่เสียค่าเรียก LLM หากต้องการทดสอบผ่าน Qdrant และ LLM จริง ให้ตั้ง `QA_LIVE=1` เพิ่มและเลือกเฉพาะกรณีเว็บจริง:

```sh
QA_BASE_URL=http://127.0.0.1:8000 QA_LIVE=1 npm run test:browser -- --grep 'เว็บจริง' --workers=1
```

กรณีจริงใช้ค่าและบริการจาก `.env` อาจใช้เวลาและมีค่าเรียก API ตามผู้ให้บริการ การผ่านชุดนี้ตรวจพฤติกรรมและการเชื่อมต่อบางกรณี ไม่รับประกันว่าคำตอบทางโภชนาการถูกต้องหรือวัดคุณภาพ retrieval ได้ครบ หากเปลี่ยนวิธีค้นหรือจัดอันดับให้รัน Notebook 03–04 วัด dev/test ใหม่ด้วย

## โครงสร้างโครงการ

```text
backend/
├── data/
│   ├── fetch_sources.ipynb
│   ├── prepare_recipes.ipynb
│   ├── review_translations.ipynb
│   └── resources/
│       ├── taxonomy.json
│       ├── wikibooks_th_selection.json
│       └── translations/wikibooks_en_selection.json
├── retrieval/
│   ├── README.md
│   ├── 01_prepare_documents.ipynb
│   ├── 02_build_indexes.ipynb
│   ├── 03_search_recipes.ipynb
│   ├── 04_evaluate_retrieval.ipynb
│   ├── 05_compare_retrieval.ipynb
│   ├── archive/
│   └── index_manifest.json    # ข้อมูลรุ่นคลังและ collection
└── src/food_rag/
    ├── search/      # runtime สำหรับ tokenizer, BM25 และตรวจหลักฐาน
    ├── chat/        # context และ preference ของบทสนทนา
    ├── llm/         # prompt และ Typhoon runtime (notebook อยู่ที่ backend/llm/)
    ├── storage/     # Qdrant และ SQLite adapters
    ├── providers/   # adapters สำหรับบริการภายนอก
    └── api/         # FastAPI

data/                       # raw/ และ indexes/ ในเครื่อง
dataset/                    # คลัง Markdown หลักสำหรับ RAG
docs/                    # ภาพรวม แบบข้อมูล แหล่งข้อมูล และแผนงาน
evaluation/
    ├── questions/           # คำถาม dev/test
    ├── annotations/         # qrels และ audit
    ├── experiments/         # CLI runners สำหรับสร้างซ้ำผลเดิม
    └── review/              # เครื่องมือทบทวนป้าย แยกจาก retrieval
reports/
    ├── data_quality/        # ผลตรวจและประวัติย้ายสูตร
    └── evaluation/          # ผลวัดหลังรันระบบจริง
frontend/src/                # เว็บค้นสูตรและแชท
```

## เอกสารประกอบ

- [สถาปัตยกรรม](docs/architecture.md)
- [พจนานุกรมข้อมูล Markdown](docs/data_dictionary.md)
- [แหล่งข้อมูลและ attribution](docs/dataset_sources.md)
- [Roadmap](docs/roadmap.md)
- [แผนดำเนินงาน](PLAN.md)
- [รายงานคุณภาพข้อมูล](reports/data_quality/data_quality_report.md)
- [ชุดคำถามและวิธีประเมิน retrieval](evaluation/README.md)
- [Source manifest](docs/source_manifest.json)


### โมเดลและ collection สำหรับเครื่องใหม่

BGE-M3 ONNX quantized ใช้ไฟล์ weights ประมาณ 570 MB และต้องเตรียมไว้ใน `backend/retrieval/model_cache/` ก่อนรัน Notebook 02 หรือค้น Qdrant โดยดาวน์โหลดโมเดลและ tokenizer ที่ตรึง revision ได้ด้วยคำสั่ง `python -c 'from food_rag.search.embeddings import BGEEncoder; BGEEncoder("backend/retrieval/model_cache")'` เว็บใช้ collection ที่ระบุใน `backend/retrieval/index_manifest.json` และ endpoint ใน `.env` ต้องตรงกับ manifest ส่วน Notebook 02 ตรวจ collection เดิมและสร้าง BM25F ในเครื่อง ปัจจุบันยังไม่มีขั้นสร้างและอัปโหลด Qdrant collection ใหม่ หากไม่มี collection ตาม manifest โหมด `RETRIEVAL_WEB_MODE=lexical` ใช้ค้นในเครื่องได้หลังเตรียมเอกสารและ BM25F

ตัว manifest บันทึก revision และรุ่นแพ็กเกจที่ใช้สร้าง index โดย runtime ตรวจให้ตรงกัน หากใช้เครื่องอื่นต้องติดตั้งรุ่นที่ตรงกับ manifest ก่อนค้น dense

## รันด้วย Docker

ใช้ `docker compose up --build -d` เพื่อเปิดเว็บและ API ที่ `http://127.0.0.1:8000` ระบบใช้ Qdrant Cloud ที่ตั้งไว้ใน `.env` จึงไม่ต้องเปิด database container เพิ่ม ดูการเตรียม artifacts, วิธีตรวจสถานะ และการหยุดระบบที่ [คู่มือ Docker](docs/docker.md)
