# แหล่งข้อมูลและ attribution

ไฟล์ CSV กลางรวมข้อมูลจากสองชุดต่อไปนี้ตามคำขอของเจ้าของโครงการ Revision, checksum และจำนวนแถวต้นฉบับบันทึกไว้ใน [source manifest](source_manifest.json) เลขแถวใน CSV เริ่มนับจาก 0 และอ้างอิงลำดับของไฟล์ตาม revision นั้น

## PyThaiNLP Thai Food Recipe v1.0

- ผู้เผยแพร่ dataset: [PyThaiNLP](https://huggingface.co/pythainlp)
- Dataset: [pythainlp/thai_food_v1.0](https://huggingface.co/datasets/pythainlp/thai_food_v1.0)
- [Dataset card ที่ตรึง revision](https://huggingface.co/datasets/pythainlp/thai_food_v1.0/blob/1787e78555f8faf2980b1db237450ceda37a8356/README.md) ระบุ CC0-1.0 และบอกว่าข้อมูลมาจากหนังสือเก่าและ social network
- การเปลี่ยนแปลง: แยกชื่อ วัตถุดิบ และวิธีทำจากข้อความรวม; ทำความสะอาด whitespace; ดึงวัตถุดิบที่ระบุในวิธีทำบางแถว; เชื่อมสูตรที่ต้นฉบับอ้างถึง; คัดข้อมูลไม่สมบูรณ์และชื่อซ้ำ

## ChokF Thai Food

- ผู้เผยแพร่ dataset: [ChokF](https://huggingface.co/ChokF)
- Dataset: [ChokF/thai_food](https://huggingface.co/datasets/ChokF/thai_food)
- [Dataset card ที่ตรึง revision](https://huggingface.co/datasets/ChokF/thai_food/blob/c614eb6fbf031d4a68575a753f90420d564f2fee/README.md) ระบุ [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) และเตือนว่าข้อมูลอาจมีคำหรือความหมายผิด
- การเปลี่ยนแปลง: รวมคอลัมน์วัตถุดิบและเครื่องปรุงเป็นรายการเดียว; ทำความสะอาด whitespace; ปรับชื่อสะกดต่างที่ตรวจแล้วและคัดชื่อซ้ำ; เพิ่ม ID, source URL และเลขแถว

## แหล่งเพิ่มเติมสำหรับเติมข้อมูล

สูตรเกี๊ยวกุ้งของ PyThaiNLP มีเฉพาะการเตรียมวัตถุดิบและน้ำซุป จึงเติมแผ่นเกี๊ยวและสรุปวิธีห่อ/ต้มโดยอ้างอิง [สูตรเกี๊ยวกุ้งต้ม โดย Sunday Sunnyday บน Wongnai](https://www.wongnai.com/recipes/ugc/2559b5fee035404b954461131f104f00) โดยติดป้ายส่วนที่เติมและใส่ URL ทั้งสองแหล่งในแถว CSV; ไม่อ้างว่าสูตรภายนอกเป็นสูตรต้นฉบับเดียวกัน

## ข้อจำกัดของแหล่งข้อมูล

Dataset cards ไม่เชื่อมทุกแถวกับผู้สร้างสูตรต้นฉบับหรืออธิบายสิทธิ์ต้นทางครบถ้วน จึงยังยืนยันสิทธิ์ของต้นฉบับแต่ละสูตรไม่ได้ แม้ผู้เผยแพร่ dataset จะระบุ license แล้ว โครงการบันทึก attribution และการเปลี่ยนแปลงไว้เพื่อให้ตรวจต่อได้ ก่อนนำไปเผยแพร่ในวงกว้างหรือเปิดบริการควรตรวจสิทธิ์ต้นทางและเงื่อนไขเพิ่มเติม

ต้นฉบับทั้งสองเก็บใน `data/raw/` ซึ่ง Git ignore; ไฟล์คลีน `data/processed/recipes_master.csv` ถูกติดตามใน Git เพื่อให้ผู้ร่วมงานใช้ร่วมกัน ดาวน์โหลด revision ที่ตรึงไว้ด้วย [fetch_sources.ipynb](../backend/data/fetch_sources.ipynb) ตาม README โดยสคริปต์ตรวจ SHA-256 และไม่เขียนทับ raw ที่มีอยู่
