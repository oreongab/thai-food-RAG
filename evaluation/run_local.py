"""Measure the serving API and chunk BM25 on the same question texts and corpus."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from food_rag.api import app as api
from evaluation.focused.evaluate import evaluate, load_benchmark, read_rows, sha256
from evaluation.judgments import BENCHMARK_DIR, read_eval_annotations, read_questions
from evaluation.legacy_metrics import evaluate_retrieval

SUITES = ("dev", "test", "focused", "alternatives")
METHODS = ("chunk_bm25", "api")
SUPPLEMENT = BENCHMARK_DIR / "annotations/pooled_top5_20261127.csv"


def write_rows(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(suite, client, engine, directory):
    legacy = suite in ("test", "dev")
    path = BENCHMARK_DIR / ("questions/" + suite + ".csv" if legacy else suite + "/questions.csv")
    questions = read_questions(suite) if legacy else read_rows(path)
    rankings = {method: [] for method in METHODS}
    timings = []
    chat = []
    for row in questions:
        qid, question = (row["ข้อ"], row["คำถาม"]) if legacy else (row["query_id"], row["question"])
        for method in METHODS:
            start = perf_counter()
            if method == "api":
                response = client.get("/api/search", params={"q": question, "top_k": 20})
                response.raise_for_status()
                hits = response.json()["results"]
            else:
                hits = engine.search_bm25(question, limit=20)
            timings.append({"query_id": qid, "method": method, "ms": round(1000 * (perf_counter() - start), 2)})
            keys = [hit["recipe_key"] for hit in hits]
            if len(set(keys)) != len(keys) or any(k not in engine.documents_by_key for k in keys):
                raise ValueError(f"Invalid ranking for {qid}")
            rankings[method].extend({"query_id": qid, "rank": rank, "recipe_key": key}
                                    for rank, key in enumerate(keys, 1))
            if not keys:
                rankings[method].append({"query_id": qid, "rank": 0, "recipe_key": ""})
        # A new conversation for every benchmark question. Provider calls are disabled.
        with patch.dict(os.environ, OPENTYPHOON_API_KEY=""):
            response = client.post("/api/chat", json={"question": question})
        response.raise_for_status()
        reply = response.json()
        keys = [c["recipe_key"] for c in reply["citations"]]
        for card in reply["citations"]:
            doc = engine.documents_by_key[card["recipe_key"]]
            if api.recipe_id(doc) != card["id"] or doc["path"] != card["source"] or doc["title"] != card["recipe_name"]:
                raise ValueError(f"Unresolvable chat citation for {qid}")
        chat.append({"query_id": qid, "question": question, "kind": reply["kind"], "answer": reply["answer"], "citations": keys,
                     "adaptations": len(reply["adaptations"]), "alternatives": len(reply["alternatives"])})
    for method, rows in rankings.items():
        write_rows(directory / f"{method}.csv", ("query_id", "rank", "recipe_key"), rows)
    write_rows(directory / "timing.csv", ("query_id", "method", "ms"), timings)
    (directory / "chat.json").write_text(json.dumps(chat, ensure_ascii=False, indent=2), encoding="utf-8")
    return rankings, chat, sha256(path)


def chat_scores(chat, grades, *, closed_pool):
    answered = relevant = unjudged = citations = 0
    for turn in chat:
        if turn["kind"] != "answer" or not turn["citations"]:
            continue
        answered += 1
        citations += len(turn["citations"])
        grade = grades[turn["query_id"]].get(turn["citations"][0])
        relevant += grade is not None and grade >= 2
        unjudged += grade is None and not closed_pool
    return {"turns": len(chat), "clarifications": sum(t["kind"] == "clarify" for t in chat),
            "answers_with_citations": answered, "valid_citations_on_answers": citations,
            "relevant_first_citation": relevant, "unjudged_first_citation": unjudged,
            "first_hit_bounds_all_turns": [relevant / len(chat), (relevant + unjudged) / len(chat)]}


def case_report(suite, chat, rankings, grades, documents):
    first = {method: {row["query_id"]: row["recipe_key"] for row in rows if row["rank"] == 1}
             for method, rows in rankings.items()}
    outside_pool = 0 if suite in ("focused", "alternatives") else None
    for turn in chat:
        qid = turn["query_id"]
        row = {"ชุด": suite, "ข้อ": qid, "คำถาม": turn["question"]}
        chat_key = next(iter(turn["citations"]), None)
        for label, key in (("BM25", first["chunk_bm25"].get(qid)), ("API", first["api"].get(qid)), ("แชท", chat_key)):
            row[f"สูตรแรก {label}"] = documents[key]["title"] if key else ""
            row[f"ระดับ {label}"] = grades[qid].get(key, outside_pool) if key else None
        row["ประเภทคำตอบ"] = turn["kind"]
        row["จำนวนสูตรในแชท"] = len(turn["citations"])
        yield row


def cached_dense_ablation(suite, digest, engine, directory):
    """Measure first-stage dense retrieval only if verified vectors already exist."""
    path = engine.WORK / f"query_vectors_{suite}_bge_m3_{engine.manifest['build_id'][:16]}_{digest[:12]}.npy"
    if engine.prepared_only or not path.is_file() or not path.with_suffix(".json").is_file():
        return None
    meta = json.loads(path.with_suffix(".json").read_text())
    questions = read_questions(suite)
    expected = {"build_id": engine.manifest["build_id"], "question_sha256": digest, "input_type": "query",
                "embedding": engine.BGE_SPEC, "status": "complete", "completed_count": len(questions),
                "vectors_sha256": sha256(path)}
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Query vectors do not match {suite}")
    cases, judgments = read_eval_annotations(suite)
    rankings = defaultdict(list)
    for row, vector in zip(questions, np.load(path, allow_pickle=False), strict=True):
        dense = engine.search_dense(vector, local=True, limit=engine.FETCH_K)
        fused = engine.fuse_rankings(dense, engine.search_bm25(row["คำถาม"]))
        for name, hits in (("dense_only", dense), ("rrf", fused)):
            rankings[name].extend({"query_id": row["ข้อ"], "rank": i, "recipe_key": hit["recipe_key"]}
                                  for i, hit in enumerate(hits[:20], 1))
    scores = {}
    for name, rows in rankings.items():
        write_rows(directory / f"{name}.csv", ("query_id", "rank", "recipe_key"), rows)
        scores[name] = evaluate_retrieval(cases, judgments, rows, split=suite)[0]
    return {"query_vectors_sha256": meta["vectors_sha256"], **scores}


def compare_groups(groups, differences):
    by_group = defaultdict(list)
    for qid, value in differences.items():
        by_group[groups[qid]].append(value)
    blocks = list(by_group.values())
    rng = random.Random(42)
    samples = sorted(mean(v for block in rng.choices(blocks, k=len(blocks)) for v in block) for _ in range(2000))
    return {"mean_delta": mean(differences.values()), "groups": len(blocks), "n": len(differences),
            "ci95": [samples[49], samples[1949]]}


def reviewed_supplement(suite, engine):
    manifest = json.loads(SUPPLEMENT.with_suffix(".json").read_text())
    paths = ((SUPPLEMENT, manifest["supplement_sha256"]),
             (engine.WORK / "documents.jsonl", manifest["documents_sha256"]),
             (BENCHMARK_DIR / "annotations/qrels.csv", manifest["original_qrels_sha256"]),
             (BENCHMARK_DIR / "annotations/cases.csv", manifest["cases_sha256"]),
             (BENCHMARK_DIR / f"questions/{suite}.csv", manifest["question_sha256"][suite]))
    if any(sha256(path) != expected for path, expected in paths):
        raise ValueError("Pooled review snapshot differs from corpus, questions or labels")
    rows = [r for r in read_rows(SUPPLEMENT) if r["split"] == suite]
    if len(rows) != manifest["reviewed_pairs"][suite] or any(not r["source_review"].strip() for r in rows):
        raise ValueError("Incomplete supplemental review")
    return [{"query_id": r["query_id"], "recipe_key": r["recipe_key"], "relevance_final": r["relevance"],
             "review_status": "approved"} for r in rows]


def score_legacy(suite, directory, rankings, engine, *, supplement=False):
    cases, judgments = read_eval_annotations(suite)
    if supplement:
        judgments += reviewed_supplement(suite, engine)
    info = [c for c in read_rows(BENCHMARK_DIR / "annotations/cases.csv") if c["ชุด"] == suite]
    ids = {c["query_id"] for c in cases}
    grades = defaultdict(dict)
    for row in judgments:
        if row["review_status"] != "approved":
            continue
        qid, key = row["query_id"], row["recipe_key"]
        if qid not in ids or key in grades[qid] or key not in engine.documents_by_key:
            raise ValueError(f"Duplicate or missing judgment target {qid}, {key}")
        grades[qid][key] = int(row["relevance_final"])
    results, pending, by_method = {}, set(), {}
    for method, ranking in rankings.items():
        rows = [r for r in ranking if r["rank"] > 0]
        summary, details = evaluate_retrieval(cases, judgments, rows, split=suite)
        top = defaultdict(list)
        for row in rows:
            if row["rank"] <= 5:
                top[row["query_id"]].append(row["recipe_key"])
        for d in details:
            qid = d["query_id"]
            known = grades[qid]
            unjudged = [k for k in top[qid] if k not in known]
            pending.update((qid, k) for k in unjudged)
            if not top[qid] or top[qid][0] in known:
                d["hit_at_1"] = int(bool(top[qid]) and known[top[qid][0]] >= 2)
            if not unjudged:
                d["mrr_at_5"] = next((1 / i for i, k in enumerate(top[qid], 1) if known[k] >= 2), 0)
            if d["task_type"] == "recommendation":
                hits = sum(known.get(k, -1) >= 2 for k in top[qid])
                d["p5_lower"] = hits / 5
                d["p5_upper"] = (hits + len(unjudged)) / 5
        rec = [d for d in details if d["task_type"] == "recommendation"]
        summary["precision_bounds_all"] = [mean(d[k] for d in rec) for k in ("p5_lower", "p5_upper")]
        summary["unjudged_returned_top5"] = sum(d["unjudged_in_top_5"] for d in details)
        summary["nonempty_queries"] = sum(bool(keys) for keys in top.values())
        for metric in ("hit_at_1", "mrr_at_5"):
            subset = [d[metric] for d in details if metric in d]
            summary[metric] = {"mean": mean(subset) if subset else None, "n": len(subset)}
        results[method] = summary
        by_method[method] = {d["query_id"]: d["known_positive_recall_at_5"] for d in rec}
        fields = list(dict.fromkeys(k for d in details for k in d))
        write_rows(directory / f"{method}_per_query.csv", fields, details)
    groups = {r["ข้อ"]: r["กลุ่ม"] for r in info}
    deltas = {q: v - by_method["chunk_bm25"][q] for q, v in by_method["api"].items() if v is not None}
    results["paired_known_recall"] = compare_groups(groups, deltas)
    # The queue hides rank and method. Reviewers can judge both sides against the same source.
    write_rows(directory / "unjudged.csv", ("query_id", "recipe_key"),
               ({"query_id": q, "recipe_key": k} for q, k in sorted(pending)))
    raw = [r for r in read_rows(BENCHMARK_DIR / "annotations/qrels.csv") if r["ข้อ"] in groups]
    results["labels"] = {"pairs": len(raw), "missing_rationale": sum(not r["หลักฐาน"].strip() for r in raw),
                         "reviewers": dict(Counter(r["ผู้ตรวจ"] for r in raw)), "supplemental_pairs": len(judgments) - len(raw)}
    return results


def run(suites=SUITES):
    engine, _ = api.catalog()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = engine.ROOT / "reports/evaluation/runs/local" / stamp
    out.mkdir(parents=True)
    report = {"build": engine.manifest["build_id"], "mode": engine.search_mode(), "suites": {},
              "hashes": {p.name: sha256(p) for p in [*Path(engine.__file__).parent.glob("*.py"),
                         Path(api.__file__), Path(__file__), BENCHMARK_DIR / "judgments.py",
                         BENCHMARK_DIR / "scoring.py", BENCHMARK_DIR / "legacy_metrics.py",
                         BENCHMARK_DIR / "annotations/cases.csv", BENCHMARK_DIR / "annotations/qrels.csv",
                         SUPPLEMENT, SUPPLEMENT.with_suffix(".json")]}}
    all_cases = read_rows(BENCHMARK_DIR / "annotations/cases.csv")
    group_sets = [{r["กลุ่ม"] for r in all_cases if r["ชุด"] == s} for s in ("dev", "test")]
    report["overlapping_groups"] = sorted(group_sets[0] & group_sets[1])
    cases_to_export = []
    with TestClient(api.app) as client:
        for suite in suites:
            directory = out / suite
            directory.mkdir()
            rankings, chat, digest = collect(suite, client, engine, directory)
            if suite in ("dev", "test"):
                archive = directory / "original_labels"
                archive.mkdir()
                original = score_legacy(suite, archive, rankings, engine)
                scores = score_legacy(suite, directory, rankings, engine, supplement=True)
                scores["original_labels"] = original
                expected = json.loads(SUPPLEMENT.with_suffix(".json").read_text())["rankings_sha256"][suite]
                scores["matches_reviewed_rankings"] = all(sha256(directory / f"{m}.csv") == expected[m] for m in METHODS)
                scores["cached_first_stage"] = cached_dense_ablation(suite, digest, engine, directory)
                _, original_judgments = read_eval_annotations(suite)
                grades = defaultdict(dict)
                for row in original_judgments + reviewed_supplement(suite, engine):
                    if row["review_status"] == "approved":
                        grades[row["query_id"]][row["recipe_key"]] = int(row["relevance_final"])
            else:
                docs, grades, counts = load_benchmark(engine.WORK / "documents.jsonl", BENCHMARK_DIR / suite)
                scores = {m: evaluate(directory / f"{m}.csv", docs, grades, counts) for m in METHODS}
                scores["manifest_hash"] = sha256(BENCHMARK_DIR / suite / "manifest.json")
                scores["oracle_precision_at_5"] = mean(min(5, c) / 5 for c in counts.values())
                scores["oracle_recall_at_5"] = mean(min(5, c) / c for c in counts.values())
            scores["chat"] = chat_scores(chat, grades, closed_pool=suite in ("focused", "alternatives"))
            report["suites"][suite] = {"questions": len(chat), "question_sha256": digest, **scores}
            cases_to_export.extend(case_report(suite, chat, rankings, grades, engine.documents_by_key))
    if cases_to_export:
        write_rows(out / "all_questions.csv", cases_to_export[0].keys(), cases_to_export)
    (out / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report, out


def summary_table(report):
    lines = ["| ชุด | วิธี | จำนวนข้อ | P@5 | Recall@5 | nDCG@5 |",
             "|---|---|---:|---:|---:|---:|"]
    for suite, result in report["suites"].items():
        for method in METHODS:
            values = result[method].get("scores", result[method])
            cells = []
            for metric in ("precision_at_5", "recall_at_5", "ndcg_at_5"):
                value = values[metric]
                if isinstance(value, dict):
                    cells.append(f"{value['mean']:.4f} (n={value['n']})" if value["n"] else "— (n=0)")
                else:
                    cells.append(f"{value:.4f}")
            lines.append("| " + " | ".join([suite, method, str(result["questions"]), *cells]) + " |")
    lines.extend(["", "P@5, Recall@5 และ nDCG@5 ของ dev/test วัดเฉพาะโจทย์แนะนำเมนู",
                  "", "| ชุด | ตอบพร้อมสูตร | ถามกลับ | สูตรแรกตรง / ทุกคำถาม | ค้นชื่อถูกที่อันดับ 1 (API) |",
                  "|---|---:|---:|---:|---:|"])
    for suite, result in report["suites"].items():
        chat = result["chat"]
        named = result["api"].get("exact_name_hit_at_1")
        exact = f"{round(named['mean'] * named['n'])}/{named['n']}" if named and named["n"] else "—"
        lines.append(f"| {suite} | {chat['answers_with_citations']} | {chat['clarifications']} | "
                     f"{chat['relevant_first_citation']}/{chat['turns']} | {exact} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", choices=SUITES)
    report, directory = run(parser.parse_args().suite or SUITES)
    print(summary_table(report))
    print(directory)
