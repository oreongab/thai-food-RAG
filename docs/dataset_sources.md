# ทะเบียนแหล่งข้อมูล

ตรวจเมื่อ 7 พฤศจิกายน 2026; revision, checksum และจำนวนจริงอยู่ใน [manifest](../data/source_manifest.json)

## PyThaiNLP Thai Food Recipe v1.0

[Dataset card](https://huggingface.co/datasets/pythainlp/thai_food_v1.0) และ [card ตรึง revision](https://huggingface.co/datasets/pythainlp/thai_food_v1.0/blob/1787e78555f8faf2980b1db237450ceda37a8356/README.md) ระบุ CC0-1.0, 159 แถว `name`/`text` และระบุภาพรวมว่ารวบรวมจากหนังสือเก่าและ social network รายการแหล่งประกอบด้วยตำรับอาหารของ ม.ร.ว. เตื้อง สนิทวงศ์, ผัดกะเพราจากทีมครัวเนื้อหอม และสูตรเกี๊ยวกุ้ง แต่ card ไม่เชื่อมแต่ละแถวกับแหล่งเดิมหรืออธิบายสิทธิ์ของทุกแหล่ง จึงยังยืนยันสิทธิ์ต้นทางรายสูตรและสิทธิ์เผยแพร่ทั้งหมดไม่ได้ ป้าย CC0 ไม่เพียงพอให้สรุปแทนเจ้าของต้นทาง

ใช้สร้าง working corpus ในเครื่องสำหรับตรวจและพัฒนาต่อเท่านั้น ไฟล์ต้นฉบับและ processed ถูก ignore; ก่อนเผยแพร่ corpus หรือเปิดบริการต้องตรวจผู้ทรงสิทธิ์และแหล่งต้นทางรายรายการก่อน ลิงก์ dataset ในแต่ละแถวคือแหล่งที่ดึง ไม่ใช่ลิงก์เฉพาะสูตรต้นฉบับ

## ChokF Thai Food

[Dataset](https://huggingface.co/datasets/ChokF/thai_food), [card ตรึง revision](https://huggingface.co/datasets/ChokF/thai_food/blob/c614eb6fbf031d4a68575a753f90420d564f2fee/README.md): card ประกาศ CC BY 4.0 และเตือนว่ามีคำ/ความหมายผิด แต่ไม่ได้แจกแจงต้นทาง ผู้สร้างต้นฉบับ หรืออำนาจให้สิทธิ์ ทั้ง repository ใน metadata มี README และ CSV โดยไม่พบไฟล์ license แยก ดังนั้น `license_unverified` ทั้ง 1,023 แถวอยู่ใน `data/quarantine/` ซึ่ง Git ignore และไม่มีเนื้อหาปะปน master; มี parser แยกเพื่อเตรียมโครงสร้างเท่านั้น ไม่ใช่การอนุมัติใช้ข้อมูล

## การได้มา

ใช้ notebook `backend/data/fetch_sources.ipynb` ตาม README ไฟล์ตรึง revision และตรวจ SHA-256 ก่อนบันทึก read-only; การดาวน์โหลดต้องเข้าถึง Hugging Face ได้ ถ้า checksum ไม่ตรงจะหยุด ไม่เขียนทับ raw ที่มีอยู่
