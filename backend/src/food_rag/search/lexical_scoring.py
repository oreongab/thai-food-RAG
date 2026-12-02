"""Combine BM25 scores at recipe level."""

from collections import defaultdict


def body_weight(setting, ingredient_count):
    if setting == "adaptive":
        return 1 if ingredient_count >= 2 else 2
    return float(setting)


def normalize_scores(scores):
    """Scale each field independently before summing field scores."""
    positive = scores.clip(min=0)
    return positive / (positive.max() or 1)


def best_chunk_scores(chunks, scores):
    """Use the strongest chunk as the recipe's body score."""
    best = defaultdict(float)
    for chunk, score in zip(chunks, scores, strict=True):
        key = chunk["recipe_key"]
        best[key] = max(best[key], score)
    return best


def weighted_sum(keys, chunks, titles, ingredients, bodies, body_factor):
    title_scores = normalize_scores(titles)
    ingredient_scores = normalize_scores(ingredients)
    body_scores = best_chunk_scores(chunks, normalize_scores(bodies))
    return {
        key: 2 * title + ingredient + body_factor * body_scores[key]
        for key, title, ingredient in zip(keys, title_scores, ingredient_scores, strict=True)
    }


def weighted_rrf(keys, channels, k):
    """Fuse ranks so fields need not have the same BM25 score scale."""
    fused = defaultdict(float)
    for weight, scores in channels:
        positive = [(key, float(score)) for key, score in zip(keys, scores, strict=True)
                    if score > 0]
        positive.sort(key=lambda item: (-item[1], item[0]))
        for rank, (key, _) in enumerate(positive, 1):
            fused[key] += weight * (k + 1) / (k + rank)
    return fused
