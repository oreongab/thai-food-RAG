# รายงานคุณภาพข้อมูล

สร้างจาก pipeline ที่ตรึง revision และ checksum; จำนวนเป็นผลจริง

- PyThaiNLP raw rows: 159
- parse ทั้งหมด: 159
- parser ไม่พบชื่อหรือหัวข้อวิธีทำ (exclude): 6
- exact duplicates ที่ merge: 0
- ชื่อซ้ำแต่ข้อความต่างที่ตัดออก: 1
- คู่ชื่อใกล้เคียงรอตรวจ: 5
- สูตรที่เหลือใน CSV: 152
- ChokF rows ใน quarantine: 1023; นำเข้า master: 0

## Quality flags

- `ingredient_section_unstructured`: 1
- `ingredients_unparsed`: 4
- `instructions_unsplit`: 139
- `manual_structure_review`: 3
- `possible_cross_recipe_reference`: 2
- `source_text_needs_review`: 152
- `unclassified_section`: 1

ชื่อเดียวกันเลือกจำนวนรายการวัตถุดิบมากที่สุด ตามด้วยความยาววิธีทำ แล้ว recipe_id; สูตรที่ต่างกันถูกตัดออกตามคำขอและไม่อ้างว่าเป็นสำเนาเดียวกัน
คู่ชื่อใกล้เคียงเป็นเพียง candidate ไม่ใช่การยืนยันว่าซ้ำ; ไม่มีการตรวจคนโดยอัตโนมัติ
แหล่ง PyThaiNLP ระบุ CC0 ระดับชุดข้อมูล แต่ยังไม่ยืนยันสิทธิ์ต้นทางรายสูตร: เก็บไฟล์สูตรและผลลัพธ์ไว้ local และไม่เผยแพร่จนตรวจเพิ่ม
ChokF ระบุ CC BY 4.0 แต่ไม่มี provenance ต้นทางเพียงพอ จึงกักกันทั้งหมด; รายงานไม่มีข้อความสูตร
