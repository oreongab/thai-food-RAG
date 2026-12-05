# LLM และ System Prompt

- [prompts.py](prompts.py) เก็บ prompt หลัก รวมถึง prompt เปรียบเทียบและปรับสูตร
- [grounded_chat.py](grounded_chat.py) ประกอบหลักฐานจากสูตร เรียก Typhoon และตรวจรหัสอ้างอิงกับปริมาณที่ตอบ
- สำหรับคำแนะนำ ระบบพยายามปฏิเสธข้อความที่รับรองว่าวัตถุดิบมีครบโดยยังไม่ได้ตรวจส่วนผสมทั้งหมด แต่ตัวตรวจรูปแบบไม่สามารถรับประกันความถูกต้องเชิงความหมายของข้อความ LLM ได้ทุกกรณี
- [grounded_answers.ipynb](../../../llm/grounded_answers.ipynb) อ่าน context จาก Notebook 03 ตรวจหลักฐาน และแสดงผล ตั้ง `LLM_RUN_TYPHOON=1` เมื่อต้องการเรียก Typhoon จาก Notebook

เว็บและ Notebook ใช้ prompt จากไฟล์เดียวกัน ส่วนสถานะบทสนทนาอยู่ใน `chat/` และ API routes อยู่ใน `api/`
