"""Read question inputs and, separately, evaluation judgments."""

import csv
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def read_questions(session="dev"):
    """อ่านเฉพาะ input สองคอลัมน์ โดยไม่แนบ labels เข้ากับ query"""
    rows = read_csv(BENCHMARK_DIR / "questions" / f"{session}.csv")
    if not rows or any(set(row) != {"ข้อ", "คำถาม"} for row in rows):
        raise ValueError("ไฟล์คำถามต้องมีเพียง ข้อ,คำถาม")
    if any(not row["ข้อ"].strip() or not row["คำถาม"].strip() for row in rows):
        raise ValueError("พบข้อหรือคำถามว่าง")
    if len({row["ข้อ"] for row in rows}) != len(rows):
        raise ValueError("เลขข้อซ้ำ")
    return rows

def read_eval_annotations(session="dev"):
    """โหลด qrels/cases สำหรับประเมินหลังจากมี rankings แล้วเท่านั้น"""
    ids = {row["ข้อ"] for row in read_questions(session)}
    raw_cases = [row for row in read_csv(BENCHMARK_DIR / "annotations" / "cases.csv")
                 if row["ชุด"] == session]
    if {row["ข้อ"] for row in raw_cases} != ids:
        raise ValueError("เลขข้อใน annotations ไม่ตรงกับไฟล์คำถาม")
    cases = []
    for row in raw_cases:
        kind = "named_recipe" if row["เจตนา"] == "ค้นสูตร" else \
               "unsupported" if row["เจตนา"] in {"กำกวม", "ข้อมูลไม่พอ"} else "recommendation"
        cases.append({"query_id": row["ข้อ"], "split": session, "task_type": kind,
                      "difficulty": row["ระดับ"], "scenario": row["สถานการณ์"]})
    judgments = []
    for row in read_csv(BENCHMARK_DIR / "annotations" / "qrels.csv"):
        if row["ข้อ"] not in ids:
            continue
        if row["สถานะ"] not in {"รอตรวจ", "ยืนยันแล้ว"}:
            raise ValueError(f"สถานะ qrels ไม่ถูกต้อง: {row['ข้อ']}")
        approved = row["สถานะ"] == "ยืนยันแล้ว"
        judgments.append({"query_id": row["ข้อ"], "recipe_key": row["ตำแหน่งสูตร"],
                          "relevance_draft": row["ความเกี่ยวข้อง"],
                          "relevance_final": row["ความเกี่ยวข้อง"] if approved else "",
                          "review_status": "approved" if approved else "draft"})
    return cases, judgments
