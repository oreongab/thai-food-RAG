# สถาปัตยกรรม

Phase 1: แหล่งข้อมูล → raw หรือ quarantine ตามการตรวจสิทธิ์ → normalize แบบรักษาต้นฉบับ → แยก incomplete/ตรวจซ้ำ → CSV และ quality report; CSV เป็น source of truth สำหรับงานถัดไปในเครื่อง ไฟล์ต้นทางยังต้องเก็บเพื่อย้อนตรวจ

อนาคต: ฐานสูตรเชิงโครงสร้าง → structured filter วัตถุดิบ/เวลาเมื่อทราบ + lexical/semantic retrieval → ส่งสูตรพร้อม source ID เข้า provider interface → API → UI ภาษาไทย แยกข้อมูลสูตรจากคำตอบที่ LLM เรียบเรียง และต้องไม่สร้างรายละเอียดไม่มีหลักฐาน Vector index เป็นดัชนีสร้างซ้ำได้ ไม่ใช่ source of truth และ API key อยู่ backend เท่านั้น

Phase 2 ต้อง benchmark ภาษาไทยก่อนเลือก embedding, vector store หรือ framework ตัวเลือก lexical ช่วยคำตรง ส่วน semantic ช่วยคำคล้ายแต่ไม่ยืนยันว่ามีวัตถุดิบจริง สำหรับ Phase 3 Typhoon เป็นตัวเลือกหลังตรวจราคา rate limits terms และ privacy อีกครั้ง ไม่สมมติว่าบริการมี embeddings; provider interface ควรรองรับการสลับผู้ให้บริการ

Phase 4 UI ควรแสดงของที่มี/ขาด วิธีทำ และแหล่งอ้างอิงโดยไม่ยืนยันเวลาที่ไม่ทราบ Phase 5 ประเมิน retrieval, ingredient matching, citation, latency และค่าใช้จ่าย Phase 6 ตรวจสิทธิ์ข้อมูล ความเป็นส่วนตัว secrets และ deploy; ทั้งหมดนี้ยังไม่ implement
