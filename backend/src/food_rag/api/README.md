# Backend API

โฟลเดอร์นี้สงวนไว้สำหรับ API contract, request/response validation และ runtime ใน Phase 3; ยังไม่มี endpoint หรือ business logic ในช่วงเตรียมข้อมูล

API ในอนาคตจะค้นสูตรและอ่าน metadata จาก `dataset/`, ส่ง recipe IDs พร้อม source references กลับไปยัง client และเรียก LLM provider ฝั่ง backend เท่านั้น API key ต้องอยู่ใน environment และห้ามใส่ใน frontend หรือ source control
