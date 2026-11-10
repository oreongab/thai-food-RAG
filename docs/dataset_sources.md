# แหล่งข้อมูลและ attribution

รายละเอียดจำนวนแถว raw, revision, checksum, page IDs และ SHA-256 รายหน้าอยู่ใน [source manifest](source_manifest.json) ชุดข้อมูล raw อยู่ใน `data/raw/` และไม่ commit; สคริปต์/notebooks ใช้ revision ที่ตรึงไว้เพื่อลดการเปลี่ยนผลจากข้อมูลต้นทางรุ่นใหม่

## PyThaiNLP Thai Food Recipe v1.0

- แหล่ง: [dataset card](https://huggingface.co/datasets/pythainlp/thai_food_v1.0), revision `1787e78555f8faf2980b1db237450ceda37a8356`
- จำนวนดิบ: 159 แถว; ไฟล์ต้นทาง `data/train-00000-of-00001-e8b362f32bb3715c.parquet` ดาวน์โหลดจาก revision ข้างต้นมาเก็บเป็น `data/raw/pythainlp/train.parquet`; raw SHA-256/ขนาด/วันรับไฟล์อยู่ใน manifest
- Dataset card ระบุ CC0-1.0 แต่บอกว่าข้อความมาจากหนังสือเก่าและ social network; ป้ายนี้ไม่ได้ยืนยันสิทธิ์ของแหล่งต้นทางทุกสูตร
- การแปลง: แยกชื่อ วัตถุดิบ และวิธีทำจากข้อความรวม; คง ID แถวต้นทาง; ตัดข้อมูลที่ใช้เป็นสูตรไม่ได้; คง provenance ของ record ที่เชื่อมกับสูตรอื่น

## ChokF Thai Food

- แหล่ง: [dataset card](https://huggingface.co/datasets/ChokF/thai_food), revision `c614eb6fbf031d4a68575a753f90420d564f2fee`
- จำนวนดิบ: 1,023 แถว; ไฟล์ต้นทาง `thai_food_dataset.csv` ดาวน์โหลดจาก revision ข้างต้นมาเก็บเป็น `data/raw/chokf/source.csv`; raw SHA-256/ขนาด/วันรับไฟล์อยู่ใน manifest
- Dataset card ระบุ CC BY 4.0 และเตือนว่าเนื้อหาอาจมีคำหรือความหมายไม่ถูกต้อง แต่ provenance ต้นฉบับรายสูตรยังไม่ครบ
- การแปลง: รวมวัตถุดิบและเครื่องปรุงเป็นรายการเดียว, normalize whitespace/ชื่อที่ตรวจแล้ว, คัดรายการไม่สมบูรณ์และชื่อซ้ำ พร้อมคงหมายเลขแถว

## Wikibooks ภาษาไทย

- แหล่ง: [หมวดสูตรอาหารภาษาไทย](https://th.wikibooks.org/wiki/หมวดหมู่:สูตรอาหาร); คัดและตรึง 30 หน้าจากรายการที่พบ
- เผยแพร่ภายใต้เงื่อนไข attribution/share-alike ของ [Wikibooks](https://en.wikibooks.org/wiki/Wikibooks:Copyrights); แต่ละหน้าเก็บ revision และ SHA-256
- แยกหัวข้อสูตร ส่วนผสม วิธีทำ และ variants หากหัวข้อระบุชัด; หน้า copyright-review, template/บทความที่ไม่ใช่สูตร และหน้าที่ไม่มีวิธีทำถูกคัดออกพร้อมเหตุผล

## Wikibooks ภาษาอังกฤษ

- แหล่ง: [หมวด Recipes](https://en.wikibooks.org/wiki/Category:Recipes) มี 3,836 หน้าตาม snapshot ของการคัดเลือก
- คัดตัวอย่าง 240 หน้าจากชื่อที่เรียงตามตัวอักษร แล้วตรวจเนื้อหาเพื่อเลือก 112 หน้าสูตรพร้อม revision/hash; ตัวอย่างนี้ไม่ใช่การเก็บทั้งหมวด
- บันทึกคำแปลไทย 100 คู่ใน `backend/data/resources/translations/wikibooks_en.jsonl` ผูกกับ page ID, revision และ content SHA-256
- สถานะทุกคู่เป็น `assistant_structural_check_only; not human reviewed`; numeric audit หลังตัด markup ไม่พบตัวเลขสูตรที่หายไปในคำแปล ส่วนจำนวนบรรทัดส่วนผสมที่ต่างกันยังเป็น candidate ให้ตรวจ เพราะบางสูตรบอกส่วนผสมเพิ่มในวิธีทำหรือแบ่ง/รวมรายการ
- หน้าเนื้อหาไม่ครบ หน้าที่ไม่ใช่สูตร และกรณีที่มีสิทธิ์/ความปลอดภัย/ชนิดสัตว์ต้องพิจารณาแยก ถูกตัดออกพร้อมเหตุผลในรายงาน

## Attribution และการเปลี่ยนแปลง

ทุกแถวที่เผยแพร่มี source URL และต้นทางที่ตรวจย้อนกลับได้; `แหล่งอ้างอิงสูตร.csv` ระบุ revision/hash/การเปลี่ยนแปลง ส่วนการแปลจาก Wikibooks ต้องคง attribution และเงื่อนไข share-alike ตามนโยบายของแหล่งต้นทาง โปรดตรวจเงื่อนไขล่าสุดก่อนนำไปใช้ในบริการหรือเผยแพร่ซ้ำ

ค่า license จาก dataset card ถูกบันทึกตามที่ประกาศ ไม่ใช่ความเห็นทางกฎหมายและไม่รับรองสิทธิ์ที่มาของทุกสูตรโดยอัตโนมัติ ข้อมูลดิบไม่ถูกรวมใน Git; CSV คลีนและคำแปลที่อ้างอิงกลับไปต้นทางถูกติดตามใน Git ตามขอบเขตการใช้ของโครงการ
