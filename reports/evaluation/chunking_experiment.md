# รายงานทดลองการแบ่ง chunk สำหรับ RAG สูตรอาหาร

## สรุปผล (รันซ้ำในงานนี้)

รัน 60 ข้อ dev แบบ CPU-only บนโมเดลเปรียบเทียบเดิมโดยใช้เฉพาะ 3 กลยุทธ์ที่เกี่ยวข้อง:
`full`, `full+paragraph` และ `full+heading-context-paragraph`

เลือก **full recipe + heading-context chunk และ hybrid RRF** เป็น default
เพราะวัดได้ recall และ MRR ที่ดีที่สุดในกลุ่ม hybrid ที่เพิ่มบริบทย่อย

- nDCG@5: 0.5059
- Pooled Recall@20: 0.6435
- MRR@10: 0.6958
- P@5: 0.3233
- Strict Hit@1: 0.4833

ต้องอ่าน trade-off คู่กับ `full` แบบ RRF:

- Full RRF ได้ nDCG@5 0.5165 และ P@5 0.3400 ดีกว่า
- Full + heading-context RRF ได้ Pooled Recall@20 0.6435 และ MRR@10 0.6958 ดีกว่า
- Full + paragraph RRF ได้ Recall@20 0.6503 สูงสุด แต่ nDCG@5 0.5143 ต่ำกว่าฟูล

ถ้ากำหนดให้วัดเฉพาะ dense embedding แทน hybrid,
**full recipe + heading-context chunk** ได้:

- nDCG@5: 0.5105
- Pooled Recall@20: 0.5976
- MRR@10: 0.6727
- P@5: 0.3167
- Strict Hit@1: 0.5667

Dense อย่างเดียวที่ดีที่สุดรองลงคือ
**full recipe + paragraph chunk**:

- nDCG@5: 0.5113
- Pooled Recall@20: 0.6065
- MRR@10: 0.6577
- P@5: 0.3167
- Strict Hit@1: 0.5333

ดังนั้นแนะนำให้เก็บทั้งสูตรเต็มและสร้าง chunk ย่อยตามบริบทหัวข้อหรือย่อหน้า
และใช้ RRF รวม dense กับ BM25 สำหรับ ranking สุดท้าย

## วิธีทดลอง

- Corpus: สูตรใน 15 ไฟล์ จำนวน 1,329 สูตร
- Evaluation: 60 ข้อใน dev session
- Labels: ใช้เฉพาะ approved qrels ของ dev
- Embedding: `intfloat/multilingual-e5-small`
- BM25: `PyThaiNLP newmm`, k1=1.5, b=0.75
- Hybrid: Reciprocal Rank Fusion, rrf_k=60
- การรวมผล chunk กลับเป็นระดับสูตร: ใช้คะแนน chunk สูงสุดต่อสูตร

ไม่ใช้ test session ในการปรับ strategy หรือเลือกผล

## ผลเปรียบเทียบ strategy

| Strategy | Retrieval | nDCG@5 | Recall@20 | MRR@10 | P@5 | Strict Hit@1 |
|---|---|---:|---:|---:|---:|---:|
| Full recipe | Dense | 0.4986 | 0.5973 | 0.6253 | 0.3167 | 0.5000 |
| Full recipe | BM25 | 0.3729 | 0.5116 | 0.5126 | 0.2333 | 0.3333 |
| Heading chunk | Dense | 0.4818 | 0.6056 | 0.6119 | 0.3067 | 0.4500 |
| Paragraph chunk | Dense | 0.4896 | 0.6047 | 0.6256 | 0.3067 | 0.5000 |
| Full + heading | Dense | 0.4894 | 0.6152 | 0.6256 | 0.3067 | 0.4833 |
| Full + paragraph | Dense | 0.5113 | 0.6065 | 0.6577 | 0.3167 | 0.5333 |
| Heading with title | Dense | 0.4900 | 0.5920 | 0.6207 | 0.3167 | 0.4667 |
| Full + heading-context | Dense | 0.5161 | 0.6002 | 0.6677 | 0.3267 | 0.5500 |
| Full + heading-context | RRF | 0.5059 | 0.6435 | 0.6958 | 0.3233 | 0.4833 |
| Full | RRF | 0.5165 | 0.6263 | 0.6869 | 0.3400 | 0.5167 |
| Full + paragraph | RRF | 0.5143 | 0.6503 | 0.6802 | 0.3233 | 0.4833 |
| Full + heading | RRF | 0.5019 | 0.6512 | 0.6590 | 0.3267 | 0.4500 |

## การตัดสินกลยุทธ์

1. ไม่ใช้ heading-only หรือ paragraph-only เพราะลด nDCG@5 และ P@5
2. Full recipe ควรเก็บเสมอเพื่อให้ LLM และ citation ได้ส่วนผสมกับวิธีปรุงครบ
3. เพิ่ม chunk ย่อยเพื่อช่วย retrieval โดยมีชื่อสูตร หมวด ประเภท และหัวข้อ H3 ร่วมกับเนื้อหา
4. สำหรับประโยชน์หลายประเด็น ให้ใช้ทั้ง full recipe และ paragraph/heading-context chunks
5. ใช้ RRF สำหรับ ranking สุดท้ายถ้า run BM25 และ dense

## ผลจากรอบทดลองขยาย

รอบต่อไปเพิ่มวิธี chunk แบบต่างกันและเปรียบเทียบกับ baseline
`full+heading-context-paragraph` บน dev 60 ข้อ ชุดโมเดลและ qrels เดียวกัน

| รอบ | กลยุทธ์ที่ทดลอง | Dense nDCG@5 | RRF nDCG@5 | Dense Recall@20 | RRF Recall@20 | ผล |
|---|---|---:|---:|---:|---:|---|
| Baseline | Full + heading-context paragraph | 0.5161 | 0.5059 | 0.6002 | 0.6435 | เป้าหมายเทียบ |
| 1 | Sentence overlap | 0.4705 | 0.4963 | 0.5984 | 0.6089 | ไม่ชนะ |
| 1 | Heading overlap | 0.4732 | 0.5037 | 0.5894 | 0.6301 | ไม่ชนะ |
| 1 | Full + sentence | 0.4684 | 0.4910 | 0.6071 | 0.5998 | ไม่ชนะ |
| 1 | Full + heading overlap | 0.4844 | 0.4915 | 0.5951 | 0.6378 | ไม่ชนะ |
| 2 | Recursive 600 chars | 0.4746 | — | 0.6078 | — | ไม่ชนะ |
| 2 | Recursive 1200 chars | 0.4917 | — | 0.5994 | — | ไม่ชนะ |
| 3 | Role-aware | 0.4815 | 0.4948 | 0.6195 | 0.6291 | ไม่ชนะ |
| 3 | Full + role | 0.4903 | 0.4935 | 0.6221 | 0.6267 | ไม่ชนะ |
| 3 | Role dense-only | 0.4442 | 0.4788 | 0.6189 | 0.6092 | ไม่ชนะ |
| 4 | Full + paragraph context | 0.5118 | 0.4807 | 0.6101 | 0.6306 | ไม่ชนะ |
| 4 | Full + line context | 0.5133 | 0.4992 | 0.6049 | 0.6197 | ไม่ชนะ |
| 5 | Full + heading window 300 chars | 0.5002 | 0.4942 | 0.5981 | 0.6493 | ไม่ชนะ nDCG/P/strict |
| 5 | Full + heading window 600 chars | 0.4905 | 0.4939 | 0.5970 | 0.6388 | ไม่ชนะ |

ผลสรุป:

- หน่วย chunk ที่ใหญ่พอและตรง heading/paragraph เดิมยังดีกว่า chunk ที่ตัดเล็ก/ห่อ context ซ้ำ
- Sentence/recursive/role/window ทำให้นDCG@5 หรือ P@5 ลดลง
- Window 300 chars ทำให้ RRF Recall@20 สูงขึ้น 0.0058
  แต่ dense nDCG@5 ลดจาก 0.5161 เป็น 0.5002 และ P@5 ลด
- ไม่มีรอบใดชนะ baseline แบบครอบคลุมทุก metric จึงคง chunk strategy เดิม
- ไม่เปลี่ยน test หรือ qrels เป็นตัวปรับคะแนน

## รอบสุดท้าย: การรวมหลาย chunk และ BGE-M3

รอบสุดท้ายทดสอบทั้ง:

- การรวมคะแนน top-2 ต่อสูตรแทนค่า chunk สูงสุดอย่างเดียว
- โมเดล `BAAI/bge-m3` เทียบกับ `intfloat/multilingual-e5-small`
- full, full+heading-context และ full+paragraph บน dev 60 ข้อ

ผล top-2 บน E5:

| Strategy | Dense nDCG@5 | RRF nDCG@5 | Dense Recall@20 | RRF Recall@20 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Full | 0.4986 | 0.5165 | 0.5973 | 0.6263 | 0.6869 |
| Full + heading-context | 0.5134 | 0.5235 | 0.6159 | 0.6650 | 0.6986 |
| Full + paragraph | 0.5091 | 0.5174 | 0.6196 | 0.6543 | 0.6832 |

เทียบ max-chunk baseline เดิม:

- Heading-context RRF nDCG@5 เพิ่มจาก `0.5059` เป็น `0.5235`
- Heading-context RRF Recall@20 เพิ่มจาก `0.6435` เป็น `0.6650`
- Heading-context RRF MRR@10 เพิ่มจาก `0.6958` เป็น `0.6986`
- Full + paragraph RRF nDCG@5 เพิ่มเล็กน้อยจาก `0.5143` เป็น `0.5174`

ผลนี้แสดงว่าการรวม Top-2 ชนะ baseline บางส่วน แต่ยังต่ำกว่าเป้าหมาย `0.8`

ผล BGE-M3 รอบที่รันครบ full recipe:

- Dense nDCG@5: `0.5814`
- Dense Pooled Recall@20: `0.7086`
- Dense MRR@10: `0.7215`
- Dense P@5: `0.3600`
- Dense Strict Hit@1: `0.5333`

รอบ BGE-M3 สำหรับ chunk ย่อยถูกหยุดเพราะ encode บน CPU ใช้เวลานานเกิน
ไม่ใช้เวลา remainder/reranker/LLM และไม่ถือเป็นผลเต็มเพื่อเปลี่ยน default

สรุปสุดท้าย:

- วิธีที่ดีที่สุดในรอบนี้คือ **BGE-M3 full recipe** สำหรับ nDCG/recall แต่ไม่ได้ทดสอบครบกับ chunk ย่อย
- Top-2 ชนะ baseline บน E5 แต่ไม่ถึง `0.8`
- การเพิ่ม chunk ย่อยแบบเดิมหลายรูปแบบยังไม่ให้ gains ครอบคลุมทุก metric
- ไม่เปลี่ยน test qrels, corpus หรือ API เพื่อไล่คะแนน

## รูปแบบ chunk ที่แนะนำ

- `document`/`recipe`:
  เก็บเนื้อสูตรเต็มพร้อม `recipe_key`, `title`, `category`, `meal_type`, `path`
- `chunk_full`:
  embedding จาก full recipe พร้อม passage prefix
- `chunk_context`:
  ข้อความย่อหน้าหรือตามบล็อกพร้อมชื่อสูตรและหัวข้อ H3 ข้างต้น
- ห้าม chunk คร่อมสูตร
- เมื่อ chunk ย่อยยาวเกินงบ ให้ตัดด้วยตัวตัดคำและ overlap แต่ไม่ตัดกลางจุดวัตถุดิบหรือวิธีปรุง
- Tables ควรคง header และข้อมูลที่เกี่ยวข้องใน chunk เดียว

## ข้อจำกัด

- คะแนน dev เป็นปรับตั้งค่าเท่านั้น ไม่ควรใช้เป็น human gold standard
- จำนวน qrels ไม่ครอบคลุมทั้ง corpus และมีคำตอบที่ AI review ยังอาจเปลี่ยนได้
- Experiment นี้ยังไม่ได้ทำ paired significance test หรือรัน test session
- Dense และ BM25 ยังไม่ได้ constraint reranking, ingredient parser หรือ reranker
- ผลเปรียบเทียบใช้โมเดลเดียวคือ `intfloat/multilingual-e5-small`

## ขั้นถัดไป

ก่อนรันระบบจริง ให้ใช้กลยุทธ์ full + heading-context เป็น config หลัก
จากนั้นเพิ่ม BM25 และ dense ด้วย RRF ใน notebook ที่สร้างดัชนี
ห้ามเปลี่ยนหรือเพิ่มเนื้อหา Markdown ต้นฉบับ
