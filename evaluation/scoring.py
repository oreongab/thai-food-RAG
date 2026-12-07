"""Ranked recipe metrics shared by the lab and historical evaluation tools."""

import math


def score_at_k(ordered, grades, cutoff):
    """Score one query at a cutoff, preserving judgment coverage."""
    if cutoff < 1:
        raise ValueError("cutoff must be positive")
    top = list(ordered[:cutoff])
    positive_keys = {key for key, grade in grades.items() if grade >= 2}
    hits = sum(grades.get(key, -1) >= 2 for key in top)
    unknown = sum(key not in grades for key in top)
    precision_lower = hits / cutoff
    precision_upper = (hits + unknown) / cutoff
    precision_exact = precision_lower if unknown == 0 else None
    known_recall = hits / len(positive_keys) if positive_keys else None
    fully_judged = unknown == 0
    pooled_recall = known_recall if fully_judged else None
    ideal = sorted(grades.values(), reverse=True)[:cutoff]
    idcg = sum(grade / math.log2(rank + 2) for rank, grade in enumerate(ideal))
    dcg = sum(grades.get(key, 0) / math.log2(rank + 2) for rank, key in enumerate(top))
    ndcg_known_qrels = dcg / idcg if idcg else None
    ndcg_fully_judged = ndcg_known_qrels if fully_judged else None
    first_known = next((rank for rank, key in enumerate(top, 1) if grades.get(key, -1) >= 2), None)
    first_unknown = next((rank for rank, key in enumerate(top, 1) if key not in grades), None)
    if first_known is not None and (first_unknown is None or first_known < first_unknown):
        mrr_lower = mrr_upper = 1 / first_known
    elif first_unknown is not None:
        mrr_lower, mrr_upper = 0.0, 1 / first_unknown
    else:
        mrr_lower = mrr_upper = 0.0
    observed_mrr = 1 / first_known if first_known is not None else 0.0
    return {
        "mrr_known_positive": observed_mrr,
        "precision_lower": precision_lower,
        "precision_upper": precision_upper,
        "precision_exact": precision_exact,
        "known_positive_recall": known_recall,
        "pooled_recall": pooled_recall,
        "ndcg_qrels_unknown_as_zero": ndcg_known_qrels,
        "ndcg_fully_judged": ndcg_fully_judged,
        "mrr_lower": mrr_lower,
        "mrr_upper": mrr_upper,
        "returned": len(top),
        "unjudged": unknown,
        "known_positives": len(positive_keys),
        "hits": hits,
        "topk_fully_judged": fully_judged,
    }
