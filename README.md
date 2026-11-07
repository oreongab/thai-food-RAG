# Thai Food RAG

โครงการเตรียมคลังสูตรภาษาไทยเพื่อค้นเมนูจากวัตถุดิบ เช่น “มีไข่กับข้าวทำอะไรกินได้บ้าง” และแสดงขั้นตอนพร้อมแหล่งที่มา ขณะนี้เป็น Phase 0–1: pipeline และ CSV สำหรับตรวจในเครื่อง ยังไม่มี RAG, LLM, API หรือเว็บที่ใช้งานได้

`datasets → raw/quarantine → clean/ตรวจซ้ำ → CSV + รายงาน → (อนาคต) retrieval → LLM → API → UI`

| ชุดข้อมูล | แถวจริง | การใช้ |
|---|---:|---|
| [PyThaiNLP](https://huggingface.co/datasets/pythainlp/thai_food_v1.0) | 159 | card ระบุ CC0; working corpus ในเครื่อง สิทธิ์ต้นฉบับรายสูตรยังต้องตรวจ |
| [ChokF](https://huggingface.co/datasets/ChokF/thai_food) | 1,023 | card ระบุ CC BY 4.0 แต่ provenance ไม่ครบ จึง quarantine ไม่นำเข้า master |

รายละเอียด [แหล่งข้อมูล](docs/dataset_sources.md), [schema](docs/data_dictionary.md), [สถาปัตยกรรม](docs/architecture.md), [roadmap](docs/roadmap.md), [รายงานคุณภาพ](reports/data_quality/data_quality_report.md), และ [manifest](data/source_manifest.json)

## สร้างผลลัพธ์ซ้ำ

ต้องมี Python 3.10+ และ network เพื่อดาวน์โหลดครั้งแรก:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python -m food_rag.data.fetch
python -m food_rag.data.pipeline
python -m unittest discover -s tests/data -v
```

ผลลัพธ์อยู่ `data/processed/recipes_master.csv` เป็น CSV ที่มี nested JSON ในเซลล์ อ่านด้วย CSV parser ก่อนถอด JSON ส่วน raw, quarantine และ processed ไม่ถูก commit เพราะสิทธิ์ต้นทางยังตรวจไม่ครบ ข้อมูลนี้ใช้เตรียมและตรวจในเครื่อง ต้องตรวจสิทธิ์ก่อนเผยแพร่หรือเปิดบริการ

รายงานแสดงจำนวนจริงและคู่ที่ต้องตรวจ รายการชื่อเหมือนกันถูกเลือกหนึ่งสูตรตามเกณฑ์ที่บันทึกไว้ ข้อความวิธีทำบางส่วนยังไม่แยกเป็นขั้นย่อย วัตถุดิบบางรายการแยกไม่ได้ ต้นฉบับอาจมีคำผิดหรือต้องอ้างสูตรอื่น เวลาและจำนวนผู้รับประทานไม่มีฟิลด์แยก การสรุปโดย LLM ต้องไม่แต่งค่าที่ไม่มีหลักฐาน ต้องตรวจสูตรและแหล่งที่มาเพิ่มเติมก่อนนำเสนอเป็นข้อมูลที่ผ่านการยืนยัน
