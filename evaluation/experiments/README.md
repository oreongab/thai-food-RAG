# Retrieval experiments

โฟลเดอร์นี้เก็บ CLI runners และตัวทดลองรุ่นก่อนที่ยังจำเป็นต่อการสร้างซ้ำ/อ่านรายงานเดิม เช่น BM25F, LSA, depth matrix และการ rescore run เก่า

Workflow หลักที่แก้และรันต่อจากนี้อยู่ใน `backend/retrieval/01`–`05` notebooks: 01 เตรียมข้อมูล, 02 สร้าง index, 03 ตรวจการค้นปัจจุบัน, 04 รัน evaluation, 05 เปรียบเทียบผลและวาดกราฟ ไฟล์ในโฟลเดอร์นี้คงไว้เพื่อ provenance และการตรวจสอบ ไม่ใช่ผลรันล่าสุดแทน Notebook 04

รัน CLI จาก root repository เช่น:

```sh
.venv/bin/python -m evaluation.experiments.depth_matrix
.venv/bin/python -m evaluation.experiments.render_depth_matrix_report --run-id <run-id>
```
