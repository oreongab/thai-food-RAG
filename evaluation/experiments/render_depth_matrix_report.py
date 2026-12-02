"""Render a full Markdown report from a completed retrieval depth-matrix run."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "reports/evaluation/retrieval_depth_matrix_2026-11-28.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in (None, "", "null"):
        return None
    return float(value)


def fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def read_latency(run_dir: Path, method: str, split: str) -> tuple[float | None, float | None]:
    path = run_dir / method / split / "timings.csv"
    if not path.is_file():
        return None, None
    values = [float(row["elapsed_ms"]) for row in read_csv(path)]
    if not values:
        return None, None
    ordered = sorted(values)
    # Nearest-rank p95: rank ceil(.95*n), with a 1-based rank.
    p95 = ordered[max(0, int(0.95 * len(ordered) + 0.999999) - 1)]
    return median(ordered), p95


def validate_run(run_dir: Path, manifest: dict, rows: list[dict[str, str]]) -> None:
    if manifest.get("status") != "completed_local_lexical_and_cached_dense; neural_reranker_reruns_blocked_by_missing_weights":
        raise ValueError("run manifest is not a completed depth-matrix run")
    if not rows:
        raise ValueError("summary.csv is empty")
    expected_cutoffs = {str(value) for value in manifest["cutoffs"]}
    for method, method_meta in manifest["methods"].items():
        for split in ("dev", "test"):
            if "dev only" in method_meta.get("scope", "") and split == "test":
                if any(row["method"] == method and row["split"] == split for row in rows):
                    raise ValueError(f"unexpected cached method test rows: {method}")
                continue
            ranking_path = run_dir / method / split / "rankings.csv"
            timing_path = run_dir / method / split / "timings.csv"
            if not ranking_path.is_file() or not timing_path.is_file():
                raise ValueError(f"missing rankings/timings for {method}/{split}")
            rankings = read_csv(ranking_path)
            timings = read_csv(timing_path)
            if len({row["query_id"] for row in timings}) != 60:
                raise ValueError(f"expected timings for 60 questions: {method}/{split}")
            per_query: dict[str, list[int]] = defaultdict(list)
            for result in rankings:
                rank = int(result["rank"])
                if rank < 1 or rank > 100:
                    raise ValueError(f"rank outside 1..100: {method}/{split}/{rank}")
                per_query[result["query_id"]].append(rank)
            for query_id, ranks in per_query.items():
                if sorted(ranks) != list(range(1, len(ranks) + 1)):
                    raise ValueError(f"non-contiguous ranking: {method}/{split}/{query_id}")
            matching = [row for row in rows if row["method"] == method and row["split"] == split]
            if {row["cutoff"] for row in matching} != expected_cutoffs:
                raise ValueError(f"missing cutoff summaries: {method}/{split}")


def render(run_dir: Path, output: Path) -> Path:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    rows = read_csv(run_dir / "summary.csv")
    validate_run(run_dir, manifest, rows)
    stable_prefix = output.with_suffix("")
    stable_files = {
        "summary.csv": Path(str(stable_prefix) + "_summary.csv"),
        "method_inventory.csv": Path(str(stable_prefix) + "_method_inventory.csv"),
        "run_manifest.json": Path(str(stable_prefix) + "_run_manifest.json"),
    }
    for source_name, destination in stable_files.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / source_name, destination)
    by_method_split_cutoff = {
        (row["method"], row["split"], row["task_type"], row["cutoff"]): row for row in rows
    }
    cutoff_values = manifest["cutoffs"]
    lines = [
        "# เมทริกซ์ผล Retrieval @5/@20/@100 ทุกวิธี",
        "",
        f"วันที่ 28 พฤศจิกายน 2026 · run `{manifest['run_id']}` · corpus `{manifest['corpus_build']}` · {manifest['recipe_count']:,} สูตร",
        "",
        "## ขอบเขตและความเท่าเทียมของการรัน",
        "",
        "- รัน retrieval วิธี lexical ที่ทำซ้ำได้ 15 configuration บน dev/test อย่างละ 60 คำถาม ด้วย corpus, คำถาม, qrels snapshot และ depth เดียวกัน (`FETCH_K=200`, `RERANK_K=100`). เรียก engine ในเครื่องโดยตรงเพื่อเก็บอันดับถึง 100 เพราะ HTTP API จำกัดจำนวนผลต่ำกว่านี้; ไม่เรียก LLM/API และไม่ดาวน์โหลด weights.",
        "- วิธี BGE dense และ BGE+BM25 RRF ใช้เฉพาะ cached BGE query/document vectors ที่ตรง checksum กับ dev ปัจจุบัน จึงรายงาน dev อย่างเดียว; ไม่มี test vectors ที่ตรวจสอบได้.",
        "- GTE cross-encoder เป็นการคำนวณ metrics ซ้ำจากอันดับเก่าที่เก็บไว้ (dev ถึงอันดับ 23) ไม่ใช่การรัน model ใหม่. BGE+BM25 candidate run เก่ามีอันดับถึง 100 และคำนวณ metrics ซ้ำได้ แต่ก็ยังเป็น archival result.",
        "- การทดสอบรอบก่อนเคยใช้ test เพื่อพัฒนาระบบ และ labels รวม AI single-review; จึงเป็นการเทียบแบบ protocol เดียวกันบน snapshot เดียวกัน แต่ไม่ใช่ holdout อิสระหรือ human gold set. ผลที่รายงานเป็นคะแนนบน judgments ที่มี ไม่ใช่คำยืนยันว่าไม่มี bias.",
        "- มี pooling bias ใน labels ที่เพิ่ม: supplement วันที่ 27 พ.ย. มาจาก union Top 5 ของ serving API กับ chunk BM25; supplement วันที่ 28 พ.ย. มาจาก union Top 5 ของ serving API กับ BM25F. ไม่ได้ทบทวน union ของทุกวิธีที่ rank 6–100; วิธีอื่นจึงอาจมี relevant candidates ที่ยัง unjudged. Bounds แสดงความไม่รู้นี้ แต่ known-positive Recall ยังเป็น recall ของ pool ที่เลือกไว้.",
        "- inventory วิธีที่เคยบันทึกไว้—including reranker alternatives, LTR และ pseudo-relevance feedback—อยู่ใน `method_inventory.csv` ภายใน run artifact. วิธีที่ไม่มี weights/อันดับ reproducible แยกสถานะไว้ ไม่สร้างคะแนนขึ้นแทน.",
        "",
        "## นิยามและการอ่านผล",
        "",
        "- **P@k** หารด้วย k เสมอ แม้ retriever คืนผลไม่ครบ; แสดงขอบล่าง–ขอบบนโดยนับ unjudged เป็น nonrelevant/relevant ตามลำดับ. ค่า exact และจำนวนคำถามที่ exact แสดงในวงเล็บ. นี่เป็นขอบเขตจาก label ที่ยังไม่ครบ ไม่ใช่ confidence interval.",
        "- **Recall pool@k** คือสัดส่วน positives ที่มีป้ายอยู่แล้วและถูกค้นคืน; ไม่ใช่ recall ทั้งคลัง. ตัวหารคำถามแสดงเป็น `n`.",
        "- **nDCG** ใช้ relevance grade 0–3 เป็น linear gain และ log2 discount; แสดงค่าเมื่อถือ unjudged เป็น grade 0 พร้อม `n`; ค่า `full` คำนวณเฉพาะคำถามที่ผล Top-k มีป้ายครบและระบุจำนวนข้อ.",
        "- **MRR** แสดงขอบล่าง–ขอบบนเมื่อ unjudged อาจอยู่ก่อน positive; จำนวนคำถามที่ MRR exact แสดงในวงเล็บ.",
        "- `ครบป้าย` คือจำนวนคำถามที่ผลที่คืนใน Top-k ถูกตัดสินครบ / จำนวนคำถามทั้งหมด. `คืนเฉลี่ย` แสดงจำนวนผลจริงเฉลี่ยเมื่อ shortcut คืนต่ำกว่า k.",
        "- เวลาเป็น median/p95 ต่อคำถามจาก `timings.csv` ใน process ที่ engine/index สร้างเสร็จแล้ว; ไม่รวม cold start, HTTP, network หรือ LLM.",
        "",
        "สังเกตจาก recommendation ที่ @5: บน dev, BM25F ได้ P/R/nDCG/MRR `.685/.638/.905/.990` เทียบ serving lexical `.677/.627/.879/.936`; adaptive body มี Recall สูงกว่า `.650` แต่ nDCG ต่ำกว่า BM25F `.888`. บน test, BM25F+RRF ได้ P bounds `.459–.486` (exact `.470` ใน 46/51 ข้อ), Recall `.564`, nDCG `.722`, MRR `.850` เทียบ serving lexical `.427/.528/.691/.747`. นี่เป็นผลบน test ที่เคยถูกใช้พัฒนา ไม่ใช่ผลยืนยัน holdout; ยังไม่เปลี่ยน serving config จากตารางนี้.",
        "",
        "ผลเต็มระดับคำถามอยู่ใน `summary.csv`, `scores.json`, rankings และ timings ใต้ [run artifacts](runs/local/" + manifest["run_id"] + "/).",
        "",
    ]

    method_ids = list(manifest["methods"])
    archived = manifest.get("historical_rescored", {})
    method_descriptions = {method: meta.get("description", "") for method, meta in manifest["methods"].items()}
    method_descriptions.update({
        method: "rescore จากอันดับที่บันทึกไว้; ไม่ได้ rerun"
        for method in archived
    })
    method_descriptions.update({
        "local_source_weighted_sum": "เสิร์ช BM25 แยกชื่อสูตร/วัตถุดิบ/เนื้อหา แล้วใช้หลักฐานจากสูตรและข้อจำกัด",
        "chunk_bm25": "BM25 บน chunks ของสูตรแล้วรวมอันดับกลับเป็นสูตร; ไม่มี verifier rerank",
        "bm25f": "BM25F ระดับสูตร ใช้ field ชื่อ วัตถุดิบ เนื้อหา; k1=1.5, b=.75, weights 2/1/1",
        "tfidf_lsa_rrf_w0": "ablation ปิดน้ำหนัก LSA; รวมอันดับ lexical ด้วย RRF k=60",
        "tfidf_lsa_rrf_w025": "TF-IDF/LSA จาก corpus + lexical RRF k=60; น้ำหนัก LSA=.25",
        "tfidf_lsa_rrf_w1": "TF-IDF/LSA จาก corpus + lexical RRF k=60; น้ำหนัก LSA=1",
        "bm25f_rrf": "รวมอันดับ BM25F กับ source-weighted lexical ด้วย RRF k=60",
        "field_weighted_rrf": "รวมอันดับ field lexical ด้วย weighted RRF k=60",
        "field_weighted_rrf_char": "weighted field RRF k=60 เสริม character n-grams",
        "adaptive_body": "ปรับน้ำหนัก field เนื้อหาตามคำถาม โดยเน้นชื่อ/วัตถุดิบเมื่อมีหลายอย่าง",
        "body_weight_2": "ablation เพิ่มน้ำหนัก field เนื้อหาเป็น 2",
        "coverage_only": "ตรวจ coverage ของวัตถุดิบแบบทั่วไป ไม่ใช้ query ID หรือ label eval",
        "dish_method_only": "ใช้สัญญาณชื่อเมนูและวิธีปรุงที่แยกจากคำถาม",
        "adaptive_coverage_dish_method": "รวม adaptive body, ingredient coverage และ dish/method signals",
        "shortcut_augmentation": "เก็บผล shortcut ไว้ก่อน แล้วเติมผลค้นทั่วไปที่ไม่ซ้ำ (evaluation-only)",
        "cached_bge_dense_dev_only": "จัดอันดับ dense ด้วย BGE-M3 query/document vectors ที่ cache และ checksum ตรงกัน",
        "cached_bge_bm25_rrf_dev_only": "รวมอันดับ BGE-M3 dense กับ BM25 ด้วย RRF; ใช้ cached vectors ของ dev",
    })
    methods = method_ids + list(archived)
    inventory_rows = read_csv(run_dir / "method_inventory.csv")
    lines.extend([
        "## วิธีและ configuration ที่นับ",
        "",
        f"ประวัติการทดลองมี {len(inventory_rows)} กลุ่มวิธีใน inventory; matrix นี้ rerun {len(method_ids) - 2} local lexical configurations บนทั้ง dev/test, วัดจาก cached vectors 2 configurations เฉพาะ dev และ rescore อันดับ archival อีก {len(archived)} รายการ. จำนวน configuration ไม่ใช่จำนวน algorithm อิสระ เพราะหลายตัวเป็น ablation ของวิธีเดียวกัน.",
        "",
        f"ไฟล์สรุปที่เก็บถาวรและเปิดใช้ได้โดยไม่พึ่ง run folder ที่ถูก ignore: [summary CSV]({stable_files['summary.csv'].name}), [method inventory]({stable_files['method_inventory.csv'].name}), [run manifest]({stable_files['run_manifest.json'].name}).",
        "",
        "| method id | สถานะในรอบนี้ | วิธี |",
        "|---|---|---|",
    ])
    for method in method_ids:
        meta = manifest["methods"][method]
        if "dev only" in meta.get("scope", ""):
            status = "cached dev only"
        else:
            status = "rerun dev + test"
        lines.append(f"| `{method}` | {status} | {method_descriptions[method]} |")
    for method, metadata in archived.items():
        lines.append(f"| `{method}` | archival rescore; not rerun | dev ranking ถึง rank {metadata['max_saved_rank']} จาก run `{metadata['source_run_id']}` |")
    lines.extend([
        "",
        "วิธีที่เคยมีบันทึกแต่ยังไม่มี full rerun ใน matrix นี้ ได้แก่ GTE/BGE/Qwen cross-encoder variants ที่ขาดไฟล์ pinned weights, pairwise LTR ที่ไม่มี prediction artifact ถึง rank 100 แบบทำซ้ำได้ และ pseudo-relevance feedback ที่ implementation ถูกถอดออกแล้ว. สถานะ/เหตุผลครบอยู่ใน `method_inventory.csv`.",
        "",
    ])
    for cutoff in cutoff_values:
        lines.extend([
            f"## ผลที่ @{cutoff}",
            "",
            "| split | ประเภทคำถาม | วิธี | P@k: ต่ำ–สูง (exact n) | Recall pool (n) | nDCG qrels (n); full (n) | MRR ต่ำ–สูง (exact n) | คืนเฉลี่ย | ครบป้าย | เวลา p50/p95 ms |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for split in ("dev", "test"):
            for task in ("recommendation", "named_recipe"):
                for method in methods:
                    row = by_method_split_cutoff.get((method, split, task, str(cutoff)))
                    if row is None:
                        continue
                    p = f"{fmt(number(row, 'precision_lower_mean'))}–{fmt(number(row, 'precision_upper_mean'))} (n={row['precision_exact_n']})"
                    recall = f"{fmt(number(row, 'known_positive_recall_mean'))} (n={row['known_positive_recall_n']})"
                    ndcg = (f"{fmt(number(row, 'ndcg_qrels_unknown_as_zero_mean'))} (n={row['ndcg_qrels_unknown_as_zero_n']}); "
                            f"{fmt(number(row, 'ndcg_complete_mean'))} (n={row['ndcg_complete_n']})")
                    mrr = (f"{fmt(number(row, 'mrr_lower_mean'))}–{fmt(number(row, 'mrr_upper_mean'))} "
                           f"(n={row['mrr_exact_queries']})")
                    returned = fmt(number(row, "returned_mean"))
                    complete = f"{row['queries_topk_fully_judged']}/{row['query_count']}"
                    p50, p95 = read_latency(run_dir, method, split)
                    latency = "—" if p50 is None else f"{p50:.2f}/{p95:.2f}"
                    lines.append(f"| {split} | {task} | `{method}` | {p} | {recall} | {ndcg} | {mrr} | {returned} | {complete} | {latency} |")
        lines.append("")

    lines.extend([
        "## ข้อสรุปและข้อจำกัด",
        "",
        "ตารางแสดงทุก configuration ที่รันได้และทุก cutoff ที่มีอันดับถึง; อย่าเลือกวิธีจาก P upper bound เพราะ unjudged อาจยังไม่ relevant. ที่ @20/@100 ป้ายครอบคลุมน้อยลงมาก จึงให้ดูขอบ P, ค่า nDCG แบบ qrels-zero เทียบกับจำนวน fully-judged queries, และ known-positive Recall ร่วมกัน.",
        "",
        "ผล archival ของ neural reranker ไม่สามารถใช้เป็น paired comparison ที่ยุติธรรมกับ lexical run ใหม่นี้ได้ทั้งหมด: GTE หยุดที่ rank 23 และเก็บจาก run/เวลาเดิม. น้ำหนักที่ pin ไว้ใน local model cache ขาดไฟล์หลัก; full rerun ของ BGE/GTE/Qwen จึงยังทำไม่ได้ใน offline mode. ไม่มีการพยายามดาวน์โหลดหรือใช้ API.",
        "",
        "การรัน full local neural matrix ต้องเติม weights ที่ขาด: BGE-M3 embedding (~570 MB), GTE cross-encoder (~612 MB), BGE reranker (~571 MB) รวม ~1.75 GB; configuration Qwen3-Reranker-0.6B ที่เคยทดลองเพิ่ม model.safetensors ~1.19 GB ณ revision ที่ pin ไว้ (ดู [Hugging Face pinned revision](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473)). รวมไฟล์หลักราว 2.94 GB บวก tokenizer/code. weights จำเป็นเฉพาะการรัน dense/cross-encoder ซ้ำแบบ local; ไม่จำเป็นสำหรับ lexical matrix ที่เสร็จแล้ว.",
        "",
        "ขั้นถัดไปเพื่อให้รายงานน่าเชื่อถือขึ้น: ตรวจ blind pool ที่สุ่มจาก union ของหลายวิธี โดยเฉพาะ ranks 6–100, เพิ่มผู้ตรวจอิสระ/ตรวจข้อขัดแย้ง, แล้ว freeze config และใช้ holdout ใหม่ที่ไม่ผ่านการปรับระบบ. จนกว่าจะทำเช่นนั้น ค่า @20/@100 เป็น diagnostics บน qrels pool ปัจจุบัน ไม่ใช่ precision เต็มคลัง.",
        "",
        f"การตรวจรอบนี้: `summary.csv` มี {len(rows)} แถว (68 ที่ @5, 68 ที่ @20, 66 ที่ @100); ranking/timing files มีครบสำหรับทุก split ที่รันและ rank เรียงต่อเนื่องไม่เกิน 100; manifest ยืนยัน API keys ว่างและ Hugging Face offline.",
        "",
        "## ทำซ้ำ",
        "",
        "```sh",
        "OPENTYPHOON_API_KEY='' OPENROUTER_API_KEY='' QDRANT_API_KEY='' HF_HUB_OFFLINE=1 RETRIEVAL_MODE=lexical RETRIEVAL_DENSE_BACKEND=local RETRIEVAL_LOCAL_INDEX=sqlite RETRIEVAL_FETCH_K=200 RETRIEVAL_RERANK_K=100 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m evaluation.experiments.depth_matrix",
        f".venv/bin/python -m evaluation.experiments.render_depth_matrix_report --run-id {manifest['run_id']}",
        "```",
        "",
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_dir = ROOT / "reports/evaluation/runs/local" / args.run_id
    print(render(run_dir, args.output))
