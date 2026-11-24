"""Score the source-reviewed focused benchmark at the fixed cutoff of five."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
CUTOFF = 5


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_benchmark(documents_path, benchmark_dir=HERE):
    manifest = json.loads((benchmark_dir / "manifest.json").read_text())
    for name, path in (("documents", documents_path), ("questions", benchmark_dir / "questions.csv"),
                       ("qrels", benchmark_dir / "qrels.csv"), ("review_scope", benchmark_dir / "review_scope.json")):
        if sha256(path) != manifest[f"{name}_sha256"]:
            raise ValueError(f"{name} does not match the reviewed benchmark snapshot")
    with documents_path.open(encoding="utf-8") as stream:
        documents = [json.loads(line) for line in stream if line.strip()]
    docs = {item["recipe_key"]: f"{item['title']}\n{item['body']}" for item in documents}
    questions = read_rows(benchmark_dir / "questions.csv")
    ids = {row["query_id"] for row in questions}
    if (len(docs) != len(documents) or len(docs) != manifest["recipe_count"] or len(ids) != len(questions)
            or len(ids) != manifest["query_count"] or any(not row["question"].strip() for row in questions)):
        raise ValueError("Invalid corpus or questions")
    grades = defaultdict(dict)
    rows = read_rows(benchmark_dir / "qrels.csv")
    for row in rows:
        qid, key, grade = row["query_id"], row["recipe_key"], int(row["relevance"])
        if (qid not in ids or key not in docs or grade not in range(4)
                or key in grades[qid] or not row["source_review"].strip()):
            raise ValueError(f"Invalid or duplicate judgment: {qid} / {key}")
        grades[qid][key] = grade
    scope = json.loads((benchmark_dir / "review_scope.json").read_text())
    if scope.keys() != ids:
        raise ValueError("Review scope must cover every question")
    for qid, case in scope.items():
        terms = tuple(re.compile(pattern, re.I) for pattern in case["patterns"])
        if len(terms) != 2:
            raise ValueError(f"Expected two mandatory ingredient patterns: {qid}")
        expected = {key for key, source in docs.items() if all(term.search(source) for term in terms)}
        if expected != grades[qid].keys():
            raise ValueError(f"Incomplete ingredient review pool: {qid}")
    positive_counts = {qid: sum(grade >= 2 for grade in grades[qid].values()) for qid in ids}
    if (any(count == 0 for count in positive_counts.values())
            or len(rows) != manifest["reviewed_pairs"]
            or sum(positive_counts.values()) != manifest["relevant_pairs"]):
        raise ValueError("Invalid reviewed pool or oracle")
    return set(docs), grades, positive_counts


def evaluate(rankings_path, docs, grades, positive_counts):
    results = defaultdict(list)
    empty = set()
    for row in read_rows(rankings_path):
        qid, key, rank = row["query_id"], row["recipe_key"], int(row["rank"])
        if qid not in positive_counts or (rank == 0 and key):
            raise ValueError(f"Invalid ranking row: {row}")
        if rank == 0:
            if qid in empty:
                raise ValueError(f"Duplicate empty result: {qid}")
            empty.add(qid)
        elif rank > 0 and key in docs:
            results[qid].append((rank, key))
        else:
            raise ValueError(f"Invalid ranking row: {row}")
    if set(results) & empty or set(results) | empty != positive_counts.keys():
        raise ValueError("Rankings must include each question, even when it returns nothing")
    details = {}
    for qid in sorted(positive_counts):
        ranked = sorted(results[qid])
        if ([rank for rank, _ in ranked] != list(range(1, len(ranked) + 1))
                or len({key for _, key in ranked}) != len(ranked)):
            raise ValueError(f"Nonconsecutive ranks or duplicate recipes: {qid}")
        # Outside the reviewed ingredient pool a recipe lacks evidence for
        # a mandatory ingredient in this pinned corpus. This policy applies
        # to this specific benchmark, while legacy eval handles unknowns separately.
        gains = [grades[qid].get(key, 0) for _, key in ranked]
        ideal = sorted(grades[qid].values(), reverse=True)[:CUTOFF]
        hits = sum(grade >= 2 for grade in gains[:CUTOFF])
        dcg = sum(grade / math.log2(i + 2) for i, grade in enumerate(gains[:CUTOFF]))
        idcg = sum(grade / math.log2(i + 2) for i, grade in enumerate(ideal))
        details[qid] = {
            "recall_at_5": hits / positive_counts[qid],
            "precision_at_5": hits / CUTOFF,
            "ndcg_at_5": dcg / idcg,
            "mrr": next((1 / rank for rank, grade in enumerate(gains, 1) if grade >= 2), 0.0),
        }
    return {"scores": {key: mean(row[key] for row in details.values())
                       for key in next(iter(details.values()))}, "by_query": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, default=Path("backend/retrieval/documents.jsonl"))
    parser.add_argument("--benchmark", type=Path, default=HERE,
                        help="Directory containing the reviewed questions, qrels and manifest")
    parser.add_argument("rankings", nargs="*", type=Path,
                        help="CSV files with query_id, rank, recipe_key")
    args = parser.parse_args()
    docs, grades, counts = load_benchmark(args.documents, args.benchmark)
    result = {
        "query_count": len(counts),
        "known_relevant_pairs": sum(counts.values()),
        "oracle_recall_at_5": mean(min(CUTOFF, count) / count for count in counts.values()),
        "oracle_precision_at_5": mean(min(CUTOFF, count) / CUTOFF for count in counts.values()),
        "runs": {str(path): evaluate(path, docs, grades, counts) for path in args.rankings},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
