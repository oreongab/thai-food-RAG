"""Create a rank- and method-hidden queue for unjudged top-five results."""

import argparse
from collections import defaultdict
import csv
import random
from pathlib import Path

from evaluation.judgments import read_eval_annotations, read_questions
from evaluation.experiments.compare_local_runs import compare
from evaluation.run_local import reviewed_supplement
from food_rag.api import app as api

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "reports/evaluation/runs/local"


def build(baseline, candidate, split):
    # Refuse to mix question sets or judgment snapshots.
    compare(baseline, candidate, split)
    engine, _ = api.catalog()
    cases, original = read_eval_annotations(split)
    judgments = original + reviewed_supplement(split, engine)
    known = defaultdict(set)
    for row in judgments:
        if row["review_status"] == "approved":
            known[row["query_id"]].add(row["recipe_key"])
    allowed = {case["query_id"] for case in cases}
    questions = {row["ข้อ"]: row["คำถาม"] for row in read_questions(split)}
    pairs = set()
    for run in (baseline, candidate):
        with (RUNS / run / split / "api.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                qid, key, rank = row["query_id"], row["recipe_key"], int(row["rank"])
                if qid in allowed and key and 1 <= rank <= 5 and key not in known[qid]:
                    if key not in engine.documents_by_key:
                        raise ValueError(f"Unknown recipe: {key}")
                    pairs.add((qid, key))
    pairs = sorted(pairs)
    random.Random(42).shuffle(pairs)
    out = RUNS / candidate / split / "blind_review_queue.csv"
    fields = ("review_id", "query_id", "question", "recipe_key", "grade", "reason", "reviewer")
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for i, (qid, key) in enumerate(pairs, 1):
            writer.writerow({"review_id": f"{split}-{i:03d}", "query_id": qid,
                             "question": questions[qid], "recipe_key": key})
    return out, len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    path, count = build(args.baseline, args.candidate, args.split)
    print(f"{count} unjudged query-recipe pairs: {path}")
