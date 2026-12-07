"""Run the latest retrieval comparison on the eight alternatives queries."""

import csv
import json
from pathlib import Path

from evaluation.focused.evaluate import evaluate, load_benchmark, read_rows, sha256


def run_comparison():
    from food_rag.search import engine

    benchmark = Path(__file__).resolve().parent
    question_file = benchmark / "questions.csv"
    docs_path = engine.WORK / engine.manifest["artifacts"]["documents"]["file"]
    docs, grades, counts = load_benchmark(docs_path, benchmark)
    questions = read_rows(question_file)
    run_dir = engine.ROOT / "reports/evaluation/runs/alternatives/five-results-v1"
    run_dir.mkdir(parents=True, exist_ok=True)

    runs = {}
    for filename, mode in (("bm25_baseline.csv", "bm25"), ("retrieval_rankings.csv", "latest")):
        path = run_dir / filename
        temp_path = path.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("query_id", "rank", "recipe_key"))
            for row in questions:
                question = row["question"]
                hits = (
                    engine.search_bm25(question, limit=20)
                    if mode == "bm25"
                    else engine.retrieve_recipes(question, local=True)
                )
                writer.writerows((row["query_id"], rank, hit["recipe_key"]) for rank, hit in enumerate(hits, 1))
                if not hits:
                    writer.writerow((row["query_id"], 0, ""))
        temp_path.replace(path)
        runs[filename] = {"sha256": sha256(path), **evaluate(path, docs, grades, counts)}

    report = {
        "query_count": len(counts),
        "build_id": engine.manifest["build_id"],
        "benchmark_sha256": sha256(benchmark / "manifest.json"),
        "retrieval": engine.current_retrieval_config(),
        "runs": runs,
    }
    report_path = run_dir / "scores.json"
    temp_path = report_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(report_path)
    return report_path, report


if __name__ == "__main__":
    path, report = run_comparison()
    print(json.dumps({key: result["scores"] for key, result in report["runs"].items()}, indent=2))
    print(path)
