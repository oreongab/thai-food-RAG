"""True rank-1 hybrid fusion and structural simplicity ranking."""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from functools import lru_cache

from ..api.intent_patterns import RECIPE_REQUEST, SIMPLE_ACTION
from ..chat import conversation
from . import constraints, verifier
from .catalog import RecipeCatalog
from .sections import recipe_meal_type

logger = logging.getLogger("uvicorn.error")


def is_broad_health_recipe_request(question: str) -> bool:
    return bool(
        RECIPE_REQUEST.search(question)
        and conversation.HEALTH_CONTEXT.search(question)
        and not conversation.MEDICAL_LIMIT.search(question)
    )


def hybrid_search(
    engine,
    question: str,
    *,
    category: str | None = None,
    meal_type: str | None = None,
    query_vector=None,
    simple: bool = False,
    local: bool = False,
) -> list[str]:
    """Fuse lexical and dense rankings with RRF starting from rank 1."""
    started = time.perf_counter()
    baseline = engine.retrieve_latest_recipes(question, category=category)
    logger.info("chat_timing stage=lexical duration_ms=%.0f", (time.perf_counter() - started) * 1000)
    base = [row["recipe_key"] for row in baseline]
    health_candidates: list[str] = []
    if not base and not simple and not is_broad_health_recipe_request(question):
        return []

    intent = constraints.interpret(question)
    if is_broad_health_recipe_request(question):
        health_candidates = engine.health_food_lookup(question, 20)
    direct = engine.quick_recipe_lookup(question, 100)
    if (not simple and intent.exact_title) or intent.pair_with or (
        direct and direct[0] == "exact_title"
    ):
        return base

    started = time.perf_counter()
    cold_embedding = query_vector is None and getattr(engine, "embedding_model", None) is None
    vector = query_vector if query_vector is not None else engine.encode_query(question)
    logger.info(
        "chat_timing stage=query_embedding duration_ms=%.0f cold_start=%s",
        (time.perf_counter() - started) * 1000,
        cold_embedding,
    )
    started = time.perf_counter()
    dense = engine.search_dense(vector, local=local, limit=100)
    logger.info("chat_timing stage=qdrant duration_ms=%.0f", (time.perf_counter() - started) * 1000)

    dense = engine._apply_latest_constraints(question, dense)
    request = verifier.request_profile(question, intent)
    excluded = verifier.effective_exclusions(intent, request)
    budget = conversation.TIME_LIMIT.search(question)
    dense = [
        row
        for row in dense
        if (not category or engine.documents_by_key[row["recipe_key"]]["category"] == category)
        and (not meal_type or recipe_meal_type(engine.documents_by_key[row["recipe_key"]]) == meal_type)
        and not engine.evidence_by_key[row["recipe_key"]].violations(excluded)
        and (
            not budget
            or conversation.fits_time(engine.documents_by_key[row["recipe_key"]]["body"], budget)
        )
    ]

    base = list(dict.fromkeys([*health_candidates, *base]))
    dense_keys = [row["recipe_key"] for row in dense][:100]
    base_position = {key: rank for rank, key in enumerate(base, 1)}
    dense_position = {key: rank for rank, key in enumerate(dense_keys, 1)}
    candidates = list(dict.fromkeys([*base, *dense_keys]))

    def fusion_key(key: str):
        lexical_rrf = 1 / (60 + base_position[key]) if key in base_position else 0.0
        semantic_rrf = 1 / (60 + dense_position[key]) if key in dense_position else 0.0
        return (-(lexical_rrf + semantic_rrf), base_position.get(key, 10000), key)

    candidates.sort(key=fusion_key)
    return candidates[:100]


@lru_cache(maxsize=4)
def _cached_ingredient_statistics(catalog_id: int, doc_count: int, build_id: str, engine):
    """Count ingredient terms across recipes, using only the active corpus."""
    frequency: Counter = Counter()
    profiles: dict[str, tuple[list[str], list[set[str]]]] = {}
    for doc in engine.documents:
        ingredients, method = engine.recipe_sections(doc)
        items = [
            line.strip()[1:].strip()
            for line in ingredients.splitlines()
            if line.strip().startswith(("-", "*", "•"))
        ]
        if len(items) < 2 or not method.strip():
            continue
        terms = [
            {
                token
                for token in engine.lexical_tokens(line.split("(")[0])
                if len(token) > 1 and not token.isnumeric()
            }
            for line in items
        ]
        frequency.update(set().union(*terms))
        profiles[doc["recipe_key"]] = (items, terms)
    return frequency, profiles


def ingredient_statistics(engine):
    """Return cached ingredient frequency and per-recipe token profiles."""
    return _cached_ingredient_statistics(
        id(engine.documents), len(engine.documents), engine.manifest["build_id"], engine
    )


def recipe_complexity(engine, document: dict) -> tuple[int, int, int] | None:
    """Use source-visible ingredient rows and action verbs, with text length as a guard."""
    ingredients, instructions = engine.recipe_sections(document)
    ingredient_count = sum(
        line.strip().startswith(("-", "*", "•")) for line in ingredients.splitlines() if line.strip()
    )
    action_count = len(list(SIMPLE_ACTION.finditer(instructions)))
    instruction_length = len("".join(instructions.split()))
    if not ingredient_count or not action_count or not instruction_length:
        return None
    return ingredient_count, action_count, instruction_length


def is_structurally_simpler(engine, document: dict, baseline: tuple[int, int, int]) -> bool:
    complexity = recipe_complexity(engine, document)
    return bool(
        complexity
        and complexity[0] <= baseline[0]
        and complexity[1] <= baseline[1]
        and complexity[2] <= baseline[2]
        and (complexity[0] < baseline[0] or complexity[1] < baseline[1])
    )


def simple_recipe_candidates(
    engine,
    category: str | None,
    meal_type: str | None,
    request: verifier.Request | None = None,
    simpler_than: tuple[int, int, int] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Rank by source-visible ingredient rows, cooking actions, then text length."""
    frequency, profiles = ingredient_statistics(engine)
    candidates = []
    for doc in engine.documents:
        if (category and doc["category"] != category) or (
            meal_type is not None and recipe_meal_type(doc) != meal_type
        ):
            continue
        if request and verifier.explicit_support_mismatches(
            request, engine.evidence_by_key[doc["recipe_key"]]
        ):
            continue
        profile = profiles.get(doc["recipe_key"])
        if not profile:
            continue
        items, terms = profile
        complexity = recipe_complexity(engine, doc)
        if not complexity or (simpler_than and not is_structurally_simpler(engine, doc, simpler_than)):
            continue
        prevalence = sum(
            max((math.log1p(frequency[token]) for token in entry), default=0.0) for entry in terms
        ) / len(items)
        candidates.append((complexity[0], complexity[1], complexity[2], -prevalence, doc["recipe_key"]))
    candidates.sort()
    return tuple((key, "simple_structure_candidates") for _, _, _, _, key in candidates[:100])
