# Roadmap

## คลังข้อมูลและการเตรียมสูตร

คลัง Markdown ที่เลือกมี 1,329 เมนู: สามหมวดหลัก 1,299 บท และ transcript MenuFusion 30 เมนู มีสูตร mockup เดิม 50 บทที่ยังไม่ได้ทบทวนรายสูตรหรือทดลองทำ

งานดูแลระยะต่อไป:

- MenuFusion ใช้ transcript รูปแบบหนังสือ 30 เมนูเป็น input; โฟลเดอร์บทสูตรอีก representation ไม่ถูกโหลดซ้ำ

- ตรวจสูตรที่มีวิธีปรุงสั้นกว่า 200 ตัวอักษรหรือมีส่วนผสม/วิธีทำไม่สอดคล้อง
- ยืนยันปริมาณที่ต้นทางอ่านไม่ชัดโดยใช้แหล่งที่นำกลับมาใช้ได้ตามเงื่อนไข; หากยืนยันไม่ได้ให้คงข้อจำกัด
- ตรวจคำแปล Wikibooks อังกฤษโดยมนุษย์และปรับศัพท์/หน่วยโดยไม่เดา
- ตรวจ provenance รายสูตรและเงื่อนไข license ก่อนเผยแพร่หรือเพิ่มสูตรจากเว็บ
- ทบทวนและทดลองสูตร mockup ก่อนนำเสนอเป็นสูตรที่ยืนยันแล้ว

## Phase 2 — RAG document preparation and retrieval

เขียน notebook baseline 01–04 แล้ว แยก section ตามหน้าที่ และเตรียม dependency group `rag` พร้อม `.env.example` ยังไม่รันโมเดลหรือบริการ งานถัดไปคือรันตามคู่มือ ตรวจ artifacts และเปรียบเทียบ BM25/dense/hybrid จากผลจริง

- อ่าน Markdown สามหมวดหลักและ transcript MenuFusion; แยกบทตามระดับหัวข้อของแต่ละแหล่ง
- สร้าง document/chunk ในหน่วยความจำโดยใช้หมวด/ประเภทจาก path
- ใช้ Qdrant เป็น vector-store baseline แบบ Docker local; เก็บ persistent data ที่ `backend/retrieval/qdrant_storage/` โดยไม่ commit binary/index จริง
- เปรียบเทียบ BM25 ที่ผ่านการตัดคำไทยกับ dense retrieval ใน Qdrant และทดสอบการรวมอันดับก่อนกำหนด hybrid retrieval
- สร้าง test queries ภาษาไทยสำหรับชื่อเมนู วัตถุดิบ คำเรียกหลายแบบ และคำถามเชิงความหมาย
- เลือก chunking และ embedding จาก benchmark; Qdrant เป็นตัวเลือกฐานข้อมูลที่วางไว้ แต่จะรับเข้าการใช้งานหลังทดสอบคุณภาพค้นคืนและการกรอง
- ระบุ payload/point ID ที่สร้างซ้ำได้จาก path, ชื่อเมนูและ chunk; เก็บ corpus hash และรุ่น embedding/chunking ไว้ใน manifest ที่ติดตามใน Git
- deduplicate exact duplicate จาก normalized content ก่อนสร้างเวกเตอร์; อย่าลบ recipe variants จากระยะเวกเตอร์เพียงอย่างเดียว
- รวม chunk ตาม recipe key ก่อนสร้างคำตอบ; ทดลอง `fetch_k=20` และ `top_k=5` เป็นค่าเริ่มต้น โดยจำกัดหนึ่งรายการต่อกลุ่มที่ยืนยันว่าซ้ำและอนุญาตหลาย variant เมื่อผู้ใช้ขอเปรียบเทียบ
- ประเมิน retrieval ด้วย nDCG@5, Pooled Recall@20 และ MRR@10; วิเคราะห์ข้อผิดพลาดวัตถุดิบ เงื่อนไข และสูตรซ้ำประกอบ
- วางขั้นสร้างดัชนีซ้ำ, snapshot/restore และ persistent volume สำหรับ deploy; Markdown ยังคงเป็นข้อมูลต้นฉบับ
- จัดทำชุดคำค้น CSV และ qrels ที่ตรวจโดยคนสำหรับวัดสาม metric ของ retrieval

## Phase 3 — NLP query understanding and grounded LLM

เขียน Typhoon provider adapter และขั้นตอน grounded answer ใน notebook แล้ว แต่ยังไม่เรียก API ส่วน query understanding และ structured filtering ที่ผ่านการตรวจยังเป็นงานถัดไป

- ทดลอง PyThaiNLP สำหรับ segmentation/normalization โดยประเมินชื่อวัตถุดิบและคำทับศัพท์
- ทำพจนานุกรมวัตถุดิบและคำพ้องที่ทบทวนโดยคน; ห้ามถือว่าวัตถุดิบทดแทนเป็นคำพ้องหรือเทียบกันได้โดยอัตโนมัติ
- แยก intent: ค้นจากของที่มี, ค้นชื่อเมนู, ขอวิธีทำ, ระบุเวลา/ความเผ็ด/ความง่าย/ประเภทอาหาร
- ใช้คำในบทสูตรเป็นหลักฐาน; ไม่สร้าง label ความเผ็ด ความง่าย หรือเหมาะกับผู้ป่วยจากชื่ออาหารเพียงอย่างเดียว
- provider interface แยก LLM ออกจาก embedding และตัวค้นคืน
- ตอบพร้อมสูตรเต็ม/ตำแหน่งในคลัง ระบุข้อมูลที่ขาด และป้องกันการแต่งรายละเอียด

## Phase 4 — Backend API and frontend

- API สำหรับค้นสูตร รายละเอียดสูตร และถามตอบโดยใช้ evidence ที่ค้นได้
- Web UI ภาษาไทย แสดงวัตถุดิบที่ตรง/ขาด เงื่อนไขที่รองรับ เวลาเมื่อมีข้อมูล และสูตรฉบับเต็ม
- คีย์ผู้ให้บริการอยู่ backend; เพิ่มการจัดการ error, rate limit และ privacy ก่อนใช้งานจริง

## Phase 5 — Evaluation and operations

- ตรวจคำถามภาษาผู้ใช้และ qrels ใน `evaluation/` โดยผู้ตรวจ; ป้อนเข้าโมเดลเฉพาะไฟล์คำถามสองคอลัมน์
- วัด nDCG@5, Pooled Recall@20 และ MRR@10 สำหรับ retrieval/context
- ประเมินคำถามแบบหลายเงื่อนไข ข้อความกำกวม และข้อจำกัดด้านแพ้อาหาร/สุขภาพ
- ติดตาม latency/ค่าใช้จ่ายและเวอร์ชันข้อมูล/ดัชนี โดยลดการเก็บข้อมูลส่วนบุคคล
- ทำคู่มือ rebuild index จาก Markdown และ deploy หลังผ่านการประเมิน
