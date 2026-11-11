# แหล่งข้อมูลและ attribution

สูตรใน `dataset/` เป็นข้อความภาษาไทยที่เรียบเรียงตามข้อมูลจากชุดแหล่งที่ระบุด้านล่าง หมวดไฟล์ไม่ได้บอกแหล่งต้นทาง ให้ตรวจที่มาและประวัติการย้ายจาก [source manifest](source_manifest.json) และ [migration map](../reports/data_quality/migration_map.csv) ซึ่งไม่ต้องนำเข้า RAG

## PyThaiNLP Thai Food Recipe v1.0

- Dataset: [PyThaiNLP Thai Food Recipe v1.0](https://huggingface.co/datasets/pythainlp/thai_food_v1.0)
- ดาวน์โหลดไฟล์ Parquet จาก revision ที่ pin ไว้บน Hugging Face; โครงการไม่ scrape หนังสือหรือ social network ต้นทางโดยตรง
- revision ที่ใช้และ checksum อยู่ใน manifest
- dataset card ระบุ CC0-1.0 แต่บอกว่าเนื้อหาสูตรมาจากหนังสือเก่าและ social network ด้วย จึงไม่ถือว่าป้าย CC0 ยืนยัน provenance หรือสิทธิ์ของต้นฉบับทุกสูตรโดยอัตโนมัติ
- ข้อความอ้างข้ามสูตรในต้นฉบับถูกย้าย/เรียบเรียงเฉพาะส่วนที่มีหลักฐานจากระเบียนที่เกี่ยวข้อง; จุดที่ปริมาณอ่านไม่ชัดถูกระบุไว้ในรายงานคุณภาพ

## ChokF Thai Food

- Dataset: [ChokF Thai Food](https://huggingface.co/datasets/ChokF/thai_food)
- ดาวน์โหลดไฟล์ CSV จาก revision ที่ pin ไว้บน Hugging Face; เป็นการนำเข้า dataset ไม่ใช่การ scrape หน้าเว็บสูตรทีละหน้า
- revision ที่ใช้, จำนวนแถว, และ checksum อยู่ใน manifest
- dataset card ประกาศ CC BY 4.0 แต่ provenance รายสูตรยังไม่ครบถ้วน จึงบันทึกข้อควรตรวจไว้ในทะเบียนและไม่อ้างว่าได้ยืนยันสิทธิ์รายสูตรแล้ว

## MenuFusion FreeBook — แหล่ง PDF ที่รอรับเข้า

- ชื่อหนังสือ: *รังสรรค์เมนูฟิวชั่นด้วยผัก ผลไม้ 100 กรัม*; ผู้เขียน ผศ. ดร. ชนิพรรณ บุตรยี่; สถาบันโภชนาการ มหาวิทยาลัยมหิดล; พิมพ์ครั้งแรก พ.ศ. 2561; ISBN 978-616-443-087-7
- แหล่งเผยแพร่: [หน้า FreeBook ของสถาบัน](https://inmu.mahidol.ac.th/th/freebook/) และ [ไฟล์ PDF ต้นทาง](https://inmu.mahidol.ac.th/uploads_file/freebook/MenuFusion_FreeBook.pdf)
- ไฟล์ต้นฉบับ `dataset/MenuFusion_FreeBook.pdf` (94 หน้า; SHA-256 และขนาดไบต์อยู่ใน `source_manifest.json`) ถูก commit/push ตามคำสั่งของเจ้าของโครงการ แต่ยังเป็น source candidate ไม่ใช่ Markdown สำหรับ RAG
- สารบัญและคำนำระบุ 30 เมนู: อาหารว่าง 10, อาหารจานหลัก 10, เครื่องดื่ม 10; ยังไม่รวมใน 1,299 บท Markdown และยังไม่ผ่านการตรวจซ้ำกับคลังเดิม
- ขอบเขตที่ผู้ใช้เลือกสำหรับการถอดข้อความคือเลขหน้าพิมพ์ 9–81 ซึ่งตรงกับ PDF หน้า 10–82 แบบนับรวม; ใช้ `pdftotext -f 10 -l 82 -layout` หรือ PyMuPDF slice `doc[9:82]`
- มี text layer และถอดข้อความโดยตรงได้ ไม่จำเป็นต้อง OCR ทั้งเล่มก่อน แต่ผลดึงข้อความจากฟอนต์ไทยมีอักขระผิดบางตำแหน่ง; ทดลอง OCR หน้าเมนูด้วย Tesseract แล้วพบการอ่านชื่อ/คำไทยผิด จึงแนะนำ text extraction ก่อน เทียบภาพเพื่อแก้คำ และใช้ OCR เฉพาะหน้าที่ภาพมีข้อความสูตรแต่ไม่มี text layer ที่ใช้ได้ ในช่วงนี้มี 18 หน้าไม่มี text layer ซึ่งตรวจภาพแล้วเป็นภาพอาหาร/หน้าคั่น ไม่ต้อง OCR
- หน้า FreeBook แสดงปุ่มดาวน์โหลด แต่ไม่พบเงื่อนไขเปิดให้เผยแพร่ซ้ำใน PDF/หน้ารายการที่ตรวจ; PDF ถูกนำเข้า Git ตามคำสั่งผู้ใช้ ขณะที่สูตรทั้ง 30 ยังไม่รวมใน Markdown/RAG จนกว่าจะตรวจสิทธิ์ใช้ซ้ำ แก้ข้อความ และตรวจชื่อซ้ำ

## Wikibooks ภาษาไทยและภาษาอังกฤษ

- [Wikibooks ภาษาไทย: หมวดสูตรอาหาร](https://th.wikibooks.org/wiki/หมวดหมู่:สูตรอาหาร)
- [Wikibooks Cookbook](https://en.wikibooks.org/wiki/Cookbook)
- โครงการดึงรายชื่อหน้าและเนื้อหาจาก Wikibooks โดยตรงผ่าน MediaWiki Action API ใน `backend/data/fetch_sources.ipynb` จึงเป็นการเก็บข้อมูลหน้าเว็บผ่าน API ไม่ใช่การ scrape ผลค้นหาจาก Google
- ไฟล์ raw ที่ดึงไว้เก็บใน `data/raw/wikibooks/{th,en}/` เฉพาะในเครื่องและถูก gitignore; manifest บันทึกหน้า/revision ที่เลือกและ checksum เพื่อดึงซ้ำได้
- นโยบายลิขสิทธิ์ของ [Wikibooks](https://en.wikibooks.org/wiki/Wikibooks:Copyrights) ระบุเงื่อนไข attribution และ share-alike สำหรับเนื้อหาที่ใช้สัญญาอนุญาต CC BY-SA/GFDL การดัดแปลงที่เผยแพร่ต่อควรรักษาข้อมูล attribution และแจ้งว่ามีการเปลี่ยนแปลงไว้ในเอกสารประกอบ
- คำแปลจากหน้าอังกฤษที่มีอยู่ในคลังยังไม่ผ่านการตรวจโดยผู้แปล/ผู้เชี่ยวชาญทุกสูตร การเรียบเรียงใหม่ใน Markdown ไม่ถือเป็นการตรวจความถูกต้องเชิงอาหารหรือการทดลองทำ ผู้สมัคร “ซุปหูฉลาม” อยู่นอกคลังและบันทึกเป็น `excluded_candidate_pending_review` ใน migration map เพื่อให้ตรวจชนิดสัตว์/ผลกระทบต่อประชากรฉลามก่อนตัดสินใจ; หน้า [ต้นทาง](https://en.wikibooks.org/wiki/Cookbook:Shark_Fin_Soup) ระบุข้อถกเถียงเรื่องผลต่อประชากรฉลาม

## สูตรทั่วไปที่โครงการจัดทำ 50 รายการ

สูตร mockup ทั้ง 50 รายการถูกสร้างในโครงการเพื่อเติมเมนูชีวิตประจำวันตามคำขอ และไม่อ้างว่าเป็นสูตรจาก dataset ภายนอก ตามการตัดสินใจของเจ้าของโครงการ ไม่มีข้อความสถานะสูตรร่างในบท Markdown ที่นำเข้า RAG อย่างไรก็ตามทั้ง 50 บทยังไม่ได้ผ่านการตรวจทานรายสูตรหรือทดลองทำ ข้อจำกัดนี้บันทึกในรายงานคุณภาพและต้องนำไปพิจารณาก่อนแนะนำเป็นสูตรที่ยืนยันแล้ว

## แหล่งเว็บที่ตรวจแต่ไม่นำมาใช้เติมสูตร

ระหว่างตรวจสูตรสั้นมีการพิจารณาหน้าสูตรจาก Hot Thai Kitchen, Phol Food Mafia และรสชาติไทย ตัวอย่างเช่น:

- [Hot Thai Kitchen — Breakfast Congee](https://hot-thai-kitchen.com/breakfast-congee/)
- [Phol Food Mafia — ผัดซีอิ๊วหมู](https://www.pholfoodmafia.com/recipe/stir-fried-rice-noodles-with-soy-sauce-and-pork-%E0%B8%9C%E0%B8%B1%E0%B8%94%E0%B8%8B%E0%B8%B5%E0%B8%AD%E0%B8%B4%E0%B9%8A%E0%B8%A7%E0%B8%AB%E0%B8%A1%E0%B8%B9/)
- [Phol Food Mafia — ข้าวต้มปลา](https://www.pholfoodmafia.com/recipe/rice-soup-with-fish-%E0%B8%82%E0%B9%89%E0%B8%B2%E0%B8%A7%E0%B8%95%E0%B9%89%E0%B8%A1%E0%B8%9B%E0%B8%A5%E0%B8%B2/)
- [รสชาติไทย — ส้มตำไทย](https://www.roschaadthai.com/th/recipe/185-som-tum-thai)

หน้าที่ตรวจพบข้อสงวนลิขสิทธิ์หรือไม่พบใบอนุญาตเปิดให้นำเนื้อหามาเรียบเรียงซ้ำอย่างชัดเจน จึงไม่นำส่วนผสม/วิธีทำจากหน้าเหล่านี้เข้าคลัง Markdown ให้ตรวจสถานะก่อนนำมาเสริมในอนาคต บันทึกสรุปและ checksum อยู่ในเครื่องที่ `data/raw/web_supplements/recipe_research_notes.md` และไม่ติดตามใน Git

## การดูแล provenance

- raw เก็บใน `data/raw/` ตามขอบเขตการใช้และ `.gitignore`; ไม่ push raw ที่ไม่ควรเผยแพร่
- `migration_map.csv` เชื่อมระเบียนเดิมเข้าบทปลายทางและเก็บแหล่งประกาศ/license/ประวัติ merge
- เนื้อหาในตำราไม่มี URL หรือรหัสต้นทาง เพื่อให้ RAG อ่านได้สะอาด แต่เอกสาร provenance ต้องเก็บคู่กับ repository สำหรับการทบทวน/เผยแพร่
- อย่าสรุปว่า license ของคลังทั้งหมดเหมือนกัน เพราะชุดข้อมูลมีเงื่อนไขและความชัดเจนต่างกัน
