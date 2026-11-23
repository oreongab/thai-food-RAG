import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

docs = {json.loads(line)["recipe_key"] for line in Path("backend/retrieval/documents.jsonl").open(encoding="utf-8") if line.strip()}
qrels = defaultdict(dict)
for r in csv.DictReader(Path("evaluation/focused/qrels.csv").open(encoding="utf-8-sig")):
    qrels[r["query_id"]][r["recipe_key"]] = int(r["relevance"])
pos_counts = {qid: sum(g >= 2 for g in gmap.values()) for qid, gmap in qrels.items()}

models = [
    ("intfloat/multilingual-e5-base", "reports/evaluation/focused_results/ranking_intfloat_multilingual-e5-base.csv"),
    ("intfloat/multilingual-e5-large", "reports/evaluation/focused_results/ranking_intfloat_multilingual-e5-large.csv"),
    ("BAAI/bge-m3", "reports/evaluation/focused_results/ranking_BAAI_bge-m3.csv"),
    ("ibm-granite/granite-embedding-107m-multilingual", "reports/evaluation/focused_results/ranking_ibm-granite_granite-embedding-107m-multilingual.csv"),
    ("sentence-transformers/LaBSE", "reports/evaluation/focused_results/ranking_sentence-transformers_LaBSE.csv"),
    ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "reports/evaluation/focused_results/ranking_sentence-transformers_paraphrase-multilingual-MiniLM-L12-v2.csv"),
]

rows_out = []
for m_name, csv_p in models:
    p = Path(csv_p)
    if not p.exists():
        continue
    by_q, unmatched = defaultdict(list), 0
    for r in csv.DictReader(p.open(encoding="utf-8")):
        rk, key = int(r["rank"]), r["recipe_key"]
        if rk > 0:
            if key not in docs:
                unmatched += 1
            by_q[r["query_id"]].append((rk, key))
    rec5, prec5, ndcg5, mrrs = [], [], [], []
    for qid, cnt in pos_counts.items():
        ranked = [k for _, k in sorted(by_q[qid])][:5]
        gains = [qrels[qid].get(k, 0) for k in ranked]
        ideal = sorted(qrels[qid].values(), reverse=True)[:5]
        hits = sum(g >= 2 for g in gains)
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal)) or 1.0
        rec5.append(hits / cnt)
        prec5.append(hits / 5.0)
        ndcg5.append(dcg / idcg)
        mrrs.append(next((1.0 / idx for idx, g in enumerate(gains, 1) if g >= 2), 0.0))
    rows_out.append({"Model": m_name, "MRR": mean(mrrs), "Recall@5": mean(rec5), "Precision@5": mean(prec5), "nDCG@5": mean(ndcg5), "unmatched": unmatched})

rows_out.sort(key=lambda x: x["MRR"], reverse=True)
print("%-4s %-52s %8s %10s %12s %8s %10s" % ("Rank", "Model", "MRR", "Recall@5", "Precision@5", "nDCG@5", "Unmatched"))
print("-" * 110)
for i, r in enumerate(rows_out, 1):
    print("%-4d %-52s %8.4f %10.4f %12.4f %8.4f %10d" % (i, r["Model"], r["MRR"], r["Recall@5"], r["Precision@5"], r["nDCG@5"], r["unmatched"]))

# บันทึกเป็น CSV
csv_out_path = Path("reports/evaluation/focused_leaderboard.csv")
with csv_out_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Rank", "Model", "MRR", "Recall@5", "Precision@5", "nDCG@5", "Unmatched"])
    for i, r in enumerate(rows_out, 1):
        writer.writerow([i, r["Model"], f"{r['MRR']:.4f}", f"{r['Recall@5']:.4f}", f"{r['Precision@5']:.4f}", f"{r['nDCG@5']:.4f}", r["unmatched"]])

# บันทึกเป็น Markdown
md_out_path = Path("reports/evaluation/focused_leaderboard.md")
with md_out_path.open("w", encoding="utf-8") as f:
    f.write("# ตารางรวมผลเปรียบเทียบ Focused Benchmark (24 ข้อ)\n\n")
    f.write("| Rank | Model | MRR | Recall@5 | Precision@5 | nDCG@5 | Unmatched |\n")
    f.write("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |\n")
    for i, r in enumerate(rows_out, 1):
        f.write(f"| {i} | {r['Model']} | {r['MRR']:.4f} | {r['Recall@5']:.4f} | {r['Precision@5']:.4f} | {r['nDCG@5']:.4f} | {r['unmatched']} |\n")

print(f"\nบันทึกไฟล์ผลการประเมินเรียบร้อยแล้วที่:\n1. {csv_out_path}\n2. {md_out_path}")
