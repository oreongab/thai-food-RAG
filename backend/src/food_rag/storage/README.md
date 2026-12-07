# Storage ของ Retrieval

| ตัวจัดเก็บ | ข้อมูลที่เก็บ | ใช้เมื่อ |
|---|---|---|
| Qdrant Cloud | dense vector ของ chunk ขนาด 1,024 มิติ และ ID สำหรับอ้างถึงข้อความในคลัง | เว็บโหมด `guarded_hybrid` |
| NumPy cache | สำเนา dense vectors ในเครื่องสำหรับ exact cosine | โหมด neural ที่เลือก `RETRIEVAL_DENSE_BACKEND=local` |
| SQLite | postings ของ BM25 แยกชื่อ วัตถุดิบ และ chunk | เครื่องมือทดลองที่สร้าง postings แยกเอง |
| BM25 ในหน่วยความจำ | คะแนนคำจากฟิลด์เดียวกับ SQLite | ค่าเริ่มต้นในโหมด lexical |

SQLite อยู่ที่ `data/indexes/local_bm25_postings.sqlite3` สร้างได้จากเครื่องมือ SQLite สำหรับทดลอง ส่วนสูตรและขั้นตอนอ่านจากคลัง Markdown ผ่าน documents/chunks ที่สร้างจาก Notebook 01

เว็บเริ่มต้นใช้ `guarded_hybrid` โดยสร้าง embedding คำถามในเครื่องและค้น dense จาก Qdrant Cloud ก่อนรวมกับ lexical; ตอนเริ่มเว็บระบบตรวจ Qdrant และโหลดโมเดลก่อนรับคำขอ ส่วน `GET /api/health` ไม่ได้ตรวจการเชื่อมต่อใหม่ทุกครั้ง การค้นสูตรชื่อเฉพาะหรือบางกรณีจะใช้ lexical โดยตรง หาก Qdrant ใช้งานไม่ได้ตอนเริ่ม เซิร์ฟเวอร์จะไม่เริ่ม และหากขัดข้องภายหลัง API ส่ง 503 ไม่มีการสลับโหมดเงียบ ๆ ตั้ง `RETRIEVAL_WEB_MODE=lexical` เพื่อใช้ lexical เพียงอย่างเดียว เส้นทางเว็บบังคับ memory ภายใน จึงไม่ใช้ SQLite แม้ตั้ง `RETRIEVAL_LOCAL_INDEX=sqlite`; SQLite ใช้ได้กับเส้นทางทดลองที่รองรับค่าดังกล่าว. BM25F ยังอ่าน index จากไฟล์ในเครื่อง

Qdrant รองรับ sparse index และ hybrid search ได้ด้วย ปัจจุบัน collection มี dense vector เท่านั้น การย้าย BM25 ต้องเพิ่ม sparse representation ที่ใช้วิธีตัดคำและน้ำหนักที่กำหนดสำหรับภาษาไทย แล้วตรวจอันดับและเวลาเทียบกับ local บนคำถามเดียวกัน [เอกสาร Qdrant](https://qdrant.tech/documentation/manage-data/indexing/)
