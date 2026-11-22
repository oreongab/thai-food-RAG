# Frontend ค้นหาสูตรอาหาร

หน้าเว็บต้นแบบภาษาไทยอยู่ใน `index.html` และ `app.js` โดยส่วนผู้ช่วย LLM เป็น placeholder ที่ปิดใช้งาน

หน้าเว็บเรียก `GET /api/search` ใน origin เดียวกัน พร้อม `q`, `top_k=8` และ `category` เมื่อเลือกหมวดหมู่ Backend ควรส่ง JSON ที่มี `results` ซึ่งรายการสูตรอาจมี `id`, `recipe_name`, `category`, `meal_type`, `intro`, `ingredients`, `prep`, `instructions` และ `source`; ฟิลด์ที่ไม่มีข้อมูลละไว้ได้

ไฟล์เหล่านี้เป็น frontend เท่านั้น ไม่รวม API, retrieval index หรือข้อมูลดัชนี จึงต้องใช้ backend ที่มี endpoint ดังกล่าวจึงจะค้นหาได้ หน้าเว็บคาดว่า backend จะเสิร์ฟไฟล์นี้เป็นหน้าแรกและ JavaScript ที่ `/static/app.js` เนื้อหาจาก API แสดงเป็นข้อความ ไม่แปลเป็น HTML ส่วน Tailwind CSS และฟอนต์ Prompt โหลดจาก CDN
