"""Compare two saved runs on the same labeled recommendation questions."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from evaluation.run_local import compare_groups

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "reports/evaluation/runs/local"
METRICS = ("precision_at_5", "recall_at_5", "ndcg_at_5", "known_positive_recall_at_5")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(baseline, candidate, split):
    directories = [RUNS / baseline, RUNS / candidate]
    scores = [json.loads((directory / "scores.json").read_text(encoding="utf-8")) for directory in directories]
    if scores[0]["build"] != scores[1]["build"]:
        raise ValueError("Runs use different corpus builds")
    for key in ("qrels.csv", "cases.csv", "pooled_top5_20261127.csv", "pooled_top5_20261127.json"):
        if scores[0]["hashes"][key] != scores[1]["hashes"][key]:
            raise ValueError(f"Judgments differ: {key}")
    if scores[0]["suites"][split]["question_sha256"] != scores[1]["suites"][split]["question_sha256"]:
        raise ValueError("Question sets differ")
    data = [{r["query_id"]: r for r in read_rows(directory / split / "api_per_query.csv")
             if r["task_type"] == "recommendation"} for directory in directories]
    if data[0].keys() != data[1].keys():
        raise ValueError("Recommendation question IDs differ")
    groups = {r["ข้อ"]: r["กลุ่ม"] for r in read_rows(ROOT / "evaluation/annotations/cases.csv")
              if r["ชุด"] == split}
    result = {"split": split, "baseline": baseline, "candidate": candidate, "metrics": {}}
    for metric in METRICS:
        ids = [qid for qid in data[0] if data[0][qid][metric] and data[1][qid][metric]]
        if not ids:
            result["metrics"][metric] = {"n": 0}
            continue
        before = {qid: float(data[0][qid][metric]) for qid in ids}
        after = {qid: float(data[1][qid][metric]) for qid in ids}
        delta = {qid: after[qid] - before[qid] for qid in ids}
        result["metrics"][metric] = {
            "n": len(ids), "baseline_mean": mean(before.values()), "candidate_mean": mean(after.values()),
            "wins": sum(value > 1e-12 for value in delta.values()),
            "ties": sum(abs(value) <= 1e-12 for value in delta.values()),
            "losses": sum(value < -1e-12 for value in delta.values()),
            "group_bootstrap": compare_groups(groups, delta),
        }
    result["precision_bounds_all"] = [s["suites"][split]["api"]["precision_bounds_all"] for s in scores]
    result["unjudged_top5_all_tasks"] = [s["suites"][split]["api"]["unjudged_returned_top5"] for s in scores]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.split), ensure_ascii=False, indent=2))
