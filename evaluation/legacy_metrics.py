"""Report metrics with the historical full-judgment eligibility rules."""

from collections import defaultdict

from evaluation.scoring import score_at_k


def precision_recall_at_k(ordered, known, k):
    """Score returned unique results; unknown labels give precision bounds.

    Precision divides by k, so a short result list is padded with non-results.
    Recall uses only known positives and is not an estimate of corpus recall.
    """
    if k < 1:
        raise ValueError("k must be positive")
    top = list(dict.fromkeys(ordered))[:k]
    metrics = score_at_k(top, known, k)
    keys = ("precision_lower", "precision_upper", "known_positive_recall", "returned", "unjudged")
    return {**{key: metrics[key] for key in keys}, "precision_if_judged": metrics["precision_exact"]}



def evaluate_retrieval(queries, judgments, rankings, *, split="dev", allow_draft=False):
    """Evaluate each task with metrics whose population matches its intent."""
    selected = {row["query_id"]: row for row in queries if row["split"] == split}
    if not selected:
        raise ValueError(f"ไม่พบคำถาม split={split}")
    grades = defaultdict(dict)
    for row in judgments:
        query_id = row["query_id"]
        if query_id not in selected:
            continue
        if row.get("review_status") == "approved":
            raw = row["relevance_final"]
        elif allow_draft:
            raw = row.get("relevance_draft", "")
        else:
            continue
        if raw == "":
            continue
        grade = int(raw)
        if grade not in range(4):
            raise ValueError(f"relevance ต้องอยู่ระหว่าง 0–3: {query_id}")
        recipe_key = row["recipe_key"]
        if recipe_key in grades[query_id] and grades[query_id][recipe_key] != grade:
            raise ValueError(f"คะแนนสูตรขัดแย้ง: {query_id} / {recipe_key}")
        grades[query_id][recipe_key] = grade
    if not grades:
        raise ValueError("ไม่มี qrels ที่อนุมัติแล้วใน split นี้")
    if not allow_draft:
        missing = [query_id for query_id, case in selected.items()
                   if case["task_type"] != "unsupported" and not grades.get(query_id)]
        if missing:
            raise ValueError(f"คำถาม {len(missing)} ข้อยังไม่มี qrels ที่ยืนยันแล้ว")
    ranked = defaultdict(list)
    for row in rankings:
        query_id = row["query_id"]
        if query_id in selected:
            rank = int(row["rank"])
            if rank < 1 or not row["recipe_key"]:
                raise ValueError(f"อันดับหรือ recipe_key ไม่ถูกต้อง: {query_id}")
            ranked[query_id].append((rank, row["recipe_key"]))
    per_query = []
    for query_id, query in selected.items():
        entries = sorted(ranked[query_id])
        if len({rank for rank, _ in entries}) != len(entries):
            raise ValueError(f"อันดับซ้ำในผลค้น: {query_id}")
        seen, ordered = set(), []
        for _, key in entries:
            if key not in seen:
                seen.add(key)
                ordered.append(key)
        known = grades.get(query_id, {})
        top5, top20, top100 = ordered[:5], ordered[:20], ordered[:100]
        positives = {key for key, grade in known.items() if grade >= 2}
        top5_judged = all(key in known for key in top5) and len(top5) == min(5, len(ordered))
        top20_judged = len(top20) == min(20, len(ordered)) and all(key in known for key in top20)
        top100_judged = len(ordered) >= 100 and all(key in known for key in top100)
        ndcg_known = score_at_k(ordered, known, 5)["ndcg_qrels_unknown_as_zero"]
        ndcg = recall5 = precision5 = known_positive_recall5 = None
        known_positive_recall20 = pooled_recall20 = None
        known_positive_recall100 = pooled_recall100 = None
        reciprocal_rank = strict_hit_at_1 = exact_name_hit_at_1 = None
        if query["task_type"] == "recommendation":
            if positives:
                known_positive_recall5 = len(positives.intersection(top5)) / len(positives)
                known_positive_recall20 = len(positives.intersection(top20)) / len(positives)
                if len(ordered) >= 100:
                    known_positive_recall100 = len(positives.intersection(top100)) / len(positives)
                if top5_judged:
                    recall5 = known_positive_recall5
                if top20_judged:
                    pooled_recall20 = known_positive_recall20
                if top100_judged:
                    pooled_recall100 = known_positive_recall100
            if top5_judged:
                precision5 = sum(known[key] >= 2 for key in top5) / 5
            if positives and top5_judged:
                ndcg = ndcg_known
            if not ordered:
                strict_hit_at_1 = 0
            elif ordered[0] in known:
                strict_hit_at_1 = int(known[ordered[0]] == 3)
        elif query["task_type"] == "named_recipe":
            if positives:
                for position, key in enumerate(ordered, 1):
                    if key not in known:
                        break
                    if known[key] >= 2:
                        reciprocal_rank = 1 / position
                        break
                else:
                    reciprocal_rank = 0.0
            if not ordered:
                exact_name_hit_at_1 = 0
            elif ordered[0] in known:
                exact_name_hit_at_1 = int(known[ordered[0]] == 3)
        per_query.append({"query_id": query_id, "task_type": query["task_type"],
                          "strict_hit_at_1": strict_hit_at_1,
                          "exact_name_hit_at_1": exact_name_hit_at_1,
                          "ndcg_at_5": ndcg, "recall_at_5": recall5,
                          "precision_at_5": precision5, "known_positive_recall_at_5": known_positive_recall5,
                          "known_positive_recall_at_20": known_positive_recall20,
                          "pooled_recall_at_20": pooled_recall20,
                          "known_positive_recall_at_100": known_positive_recall100,
                          "pooled_recall_at_100": pooled_recall100,
                          "mrr": reciprocal_rank, "unjudged_in_top_5": sum(key not in known for key in top5),
                          "unjudged_in_top_20": sum(key not in known for key in top20),
                          "unjudged_in_top_100": sum(key not in known for key in top100),
                          "judged_candidates": len(known), "unique_recipes_returned": len(ordered)})
    recommendation_ids = [qid for qid, case in selected.items() if case["task_type"] == "recommendation"]
    named_recipe_ids = [qid for qid, case in selected.items() if case["task_type"] == "named_recipe"]
    unsupported_ids = [qid for qid, case in selected.items() if case["task_type"] == "unsupported"]
    positive_counts = {
        query_id: sum(grade >= 2 for grade in grades.get(query_id, {}).values())
        for query_id in recommendation_ids
    }
    counts = list(positive_counts.values())
    coverage = {
        "queries_with_fewer_than_5_known_positives": sum(count < 5 for count in counts),
        "queries_with_more_than_5_known_positives": sum(count > 5 for count in counts),
        "known_positive_pairs": sum(counts),
        "max_precision_at_5_from_judged": sum(min(count, 5) for count in counts) / (5 * len(counts))
            if counts else None,
        "max_recall_at_5_from_judged": (
            sum(min(count, 5) / count for count in counts if count) / sum(count > 0 for count in counts)
            if any(counts) else None
        ),
    }
    def aggregate(metric):
        values = [row[metric] for row in per_query if row[metric] is not None]
        return {"mean": sum(values) / len(values) if values else None, "n": len(values)}
    summary = {"split": split, "label_mode": "provisional_draft" if allow_draft else "reviewed_qrels",
               "query_count": len(selected),
               "query_counts_by_task": {"recommendation": len(recommendation_ids),
                                        "named_recipe": len(named_recipe_ids),
                                        "unsupported": len(unsupported_ids)},
               "metric_population": {
                   "recommendation": ["ndcg_at_5", "recall_at_5", "precision_at_5",
                                      "known_positive_recall_at_5", "known_positive_recall_at_20",
                                      "pooled_recall_at_20", "known_positive_recall_at_100",
                                      "pooled_recall_at_100", "strict_hit_at_1"],
                   "named_recipe": ["mrr", "exact_name_hit_at_1"],
               },
               "judgment_coverage": coverage,
               "queries_without_judgments": sum(not grades.get(query_id) for query_id in selected),
               **{metric: aggregate(metric) for metric in (
                   "ndcg_at_5", "recall_at_5", "precision_at_5", "known_positive_recall_at_5",
                   "known_positive_recall_at_20", "pooled_recall_at_20",
                   "known_positive_recall_at_100", "pooled_recall_at_100", "mrr",
                   "strict_hit_at_1", "exact_name_hit_at_1")}}
    return summary, per_query
