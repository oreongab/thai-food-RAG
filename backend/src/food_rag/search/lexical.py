"""Lexical BM25, BM25F, and field-evidence ranking for Thai recipes."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import numpy as np
from rank_bm25 import BM25Okapi

from ..chat import conversation
from . import constraints, lexical_scoring, verifier
from .catalog import RecipeCatalog
from .sections import recipe_meal_type, sha256_file
from .tokenization import character_ngrams, lexical_tokens, query_terms

BM25F_FIELD_WEIGHTS = (2.0, 1.0, 1.0)
BM25F_K1 = 1.5
BM25F_B = 0.75
RRF_K = 60


def accepts_document(
    document: dict,
    *,
    category: str | None = None,
    meal_type: str | None = None,
    time_budget=None,
) -> bool:
    """Return whether a document satisfies active category, meal type, and time filters."""
    doc_meal_type = recipe_meal_type(document)
    return (
        (category is None or document["category"] == category)
        and (meal_type is None or doc_meal_type == meal_type)
        and (time_budget is None or conversation.fits_time(document["body"], time_budget))
    )


def collapse_chunks(
    catalog: RecipeCatalog,
    hits: list[dict],
    *,
    limit: int | None = None,
    category: str | None = None,
    meal_type: str | None = None,
    time_budget=None,
) -> list[dict]:
    """Keep the highest-scoring chunk per recipe_key."""
    seen: set[str] = set()
    recipes: list[dict] = []
    for hit in hits:
        key = hit["recipe_key"]
        if key in seen:
            continue
        document = catalog.documents_by_key[key]
        if accepts_document(
            document, category=category, meal_type=meal_type, time_budget=time_budget
        ):
            seen.add(key)
            recipes.append(hit)
    return recipes if limit is None else recipes[:limit]


def _notebook_source_sha256(path: Path) -> str:
    if path.suffix != ".ipynb":
        return sha256_file(path)
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for cell in notebook["cells"]:
        metadata = {k: v for k, v in cell.get("metadata", {}).items() if k != "execution"}
        item = {"cell_type": cell["cell_type"], "metadata": metadata, "source": cell.get("source", [])}
        for key in ("id", "attachments"):
            if key in cell:
                item[key] = cell[key]
        cells.append(item)
    stable = {
        "nbformat": notebook["nbformat"],
        "nbformat_minor": notebook["nbformat_minor"],
        "metadata": notebook.get("metadata", {}),
        "cells": cells,
    }
    raw = json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def build_bm25f_in_memory(catalog: RecipeCatalog) -> tuple[tuple[str, ...], dict]:
    """Build recipe-level BM25F postings in memory from the active catalog."""
    keys = catalog.field_keys
    docs: list[list[Counter]] = []
    lengths: list[list[int]] = [[], [], []]
    df: Counter = Counter()
    for key in keys:
        doc = catalog.documents_by_key[key]
        fields = (doc["title"], catalog.sections_by_key[key][0], doc["body"])
        tokens = [lexical_tokens(field) for field in fields]
        freqs = [Counter(field) for field in tokens]
        for idx, field_tokens in enumerate(tokens):
            lengths[idx].append(len(field_tokens))
        df.update(set().union(*(freq.keys() for freq in freqs)))
        docs.append(freqs)

    means = [sum(field) / len(field) or 1 for field in lengths]
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for doc_id, freqs in enumerate(docs):
        terms = set().union(*(freq.keys() for freq in freqs))
        for term in terms:
            tf = sum(
                BM25F_FIELD_WEIGHTS[i]
                * freqs[i].get(term, 0)
                / (1 - BM25F_B + BM25F_B * lengths[i][doc_id] / means[i])
                for i in range(3)
            )
            idf = math.log1p((len(keys) - df[term] + 0.5) / (df[term] + 0.5))
            postings[term].append((doc_id, idf * tf * (BM25F_K1 + 1) / (BM25F_K1 + tf)))
    return keys, dict(postings)


@dataclass
class LexicalIndex:
    """In-memory BM25 indexes and optional lazy char/BM25F indexes."""

    catalog: RecipeCatalog
    title_alias_search: bool = True
    bm25: BM25Okapi = field(init=False)
    title_bm25: BM25Okapi = field(init=False)
    ingredient_bm25: BM25Okapi = field(init=False)
    title_char_bm25: BM25Okapi | None = field(default=None, init=False)
    ingredient_char_bm25: BM25Okapi | None = field(default=None, init=False)
    body_char_bm25: BM25Okapi | None = field(default=None, init=False)
    _bm25f_cache: tuple[tuple[str, ...], dict] | None = field(default=None, init=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        cat = self.catalog
        lexical_artifact = cat.manifest["artifacts"].get("lexical")
        lexical_path = cat.work_dir / lexical_artifact["file"] if lexical_artifact else None
        if lexical_path is not None and lexical_path.is_file():
            if sha256_file(lexical_path) != lexical_artifact["sha256"]:
                raise ValueError("lexical index ไม่ตรงกับ manifest")
            lexical = json.loads(lexical_path.read_text(encoding="utf-8"))
            if lexical["build_id"] != cat.manifest["build_id"] or lexical["chunk_ids"] != [
                c["chunk_id"] for c in cat.chunks
            ]:
                raise ValueError("BM25 กับ dense index ใช้ chunks คนละชุด")
            for name in ("pythainlp", "rank-bm25"):
                if version(name) != cat.manifest["packages"][name]:
                    raise ValueError(f"รุ่น {name} ต่างจากตอนสร้าง lexical index")
        else:
            chunk_tokens = [
                lexical_tokens(chunk["title"] + "\n" + chunk["text"]) for chunk in cat.chunks
            ]
            lexical = {
                "tokens": chunk_tokens,
                "k1": cat.lexical_config["k1"],
                "b": cat.lexical_config["b"],
            }

        self.bm25 = BM25Okapi(lexical["tokens"], k1=lexical["k1"], b=lexical["b"])
        normalizer = self.title_normalizer()
        self.title_bm25 = BM25Okapi(
            [lexical_tokens(normalizer(cat.documents_by_key[k]["title"])) for k in cat.field_keys]
        )
        self.ingredient_bm25 = BM25Okapi(
            [lexical_tokens(cat.sections_by_key[k][0]) for k in cat.field_keys]
        )

    def title_normalizer(self):
        return constraints.normalize_title if self.title_alias_search else constraints.normalize

    def ensure_character_indexes(self) -> None:
        if self.title_char_bm25 is not None:
            return
        with self._lock:
            if self.title_char_bm25 is None:
                cat = self.catalog
                normalizer = self.title_normalizer()
                self.title_char_bm25 = BM25Okapi(
                    [
                        character_ngrams(lexical_tokens(normalizer(cat.documents_by_key[k]["title"])))
                        for k in cat.field_keys
                    ]
                )
                self.ingredient_char_bm25 = BM25Okapi(
                    [character_ngrams(lexical_tokens(cat.sections_by_key[k][0])) for k in cat.field_keys]
                )
                self.body_char_bm25 = BM25Okapi(
                    [character_ngrams(lexical_tokens(chunk["text"])) for chunk in cat.chunks]
                )

    def load_bm25f_index(self, *, strict_disk: bool = False) -> tuple[tuple[str, ...], dict]:
        if self._bm25f_cache is not None:
            return self._bm25f_cache
        with self._lock:
            if self._bm25f_cache is not None:
                return self._bm25f_cache
            cat = self.catalog
            path = cat.root / "data" / "indexes" / "recipe_bm25f.json.gz"
            if path.is_file():
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    payload = json.load(stream)
                if payload.get("keys") == list(cat.field_keys) and not cat.prepared_only:
                    self._bm25f_cache = (tuple(payload["keys"]), payload["postings"])
                    return self._bm25f_cache
                if strict_disk:
                    raise RuntimeError(
                        "BM25F index เก่ากว่า corpus หรือโค้ดปัจจุบัน ให้รัน Notebook 02_build_indexes.ipynb ใหม่"
                    )
            elif strict_disk:
                raise RuntimeError("ไม่พบ BM25F index ให้รัน Notebook 02_build_indexes.ipynb ก่อน")
            self._bm25f_cache = build_bm25f_in_memory(cat)
            return self._bm25f_cache


def search_bm25(
    catalog: RecipeCatalog,
    lex_index: LexicalIndex,
    question: str,
    *,
    limit: int | None = None,
    chunk_pool: int | None = None,
    category: str | None = None,
    meal_type: str | None = None,
    time_budget=None,
) -> list[dict]:
    tokens = lexical_tokens(question)
    if not tokens:
        return []
    pool = min(chunk_pool or 200, len(catalog.chunks))
    scores = lex_index.bm25.get_scores(tokens)
    order = sorted(
        (
            i
            for i, chunk in enumerate(catalog.chunks)
            if accepts_document(
                catalog.documents_by_key[chunk["recipe_key"]],
                category=category,
                meal_type=meal_type,
                time_budget=time_budget,
            )
        ),
        key=lambda i: (-float(scores[i]), catalog.chunks[i]["chunk_id"]),
    )[:pool]
    hits = [
        {"recipe_key": catalog.chunks[i]["recipe_key"], "score": float(scores[i]), "chunk_id": catalog.chunks[i]["chunk_id"]}
        for i in order
        if scores[i] > 0
    ]
    return collapse_chunks(
        catalog,
        hits,
        limit=limit,
        category=category,
        meal_type=meal_type,
        time_budget=time_budget,
    )


def lexical_field_scores(
    lex_index: LexicalIndex,
    tokens: list[str],
    required_ingredients: frozenset[str],
    *,
    fusion: str = "weighted_sum",
    body_weight_setting: str = "1",
    sqlite_scores_fn=None,
    local_backend: str = "memory",
) -> dict[str, float]:
    """Combine field scores at recipe level before applying recipe constraints."""
    cat = lex_index.catalog
    if local_backend == "memory":
        title_scores, ingredient_scores, chunk_scores = (
            index.get_scores(tokens)
            for index in (lex_index.title_bm25, lex_index.ingredient_bm25, lex_index.bm25)
        )
    elif local_backend == "sqlite" and sqlite_scores_fn is not None:
        title_scores, ingredient_scores, chunk_scores = sqlite_scores_fn(tokens)
    else:
        raise ValueError("RETRIEVAL_LOCAL_INDEX ต้องเป็น memory หรือ sqlite")

    fusion_mode = fusion.strip().lower()
    if fusion_mode == "weighted_sum":
        return lexical_scoring.weighted_sum(
            cat.field_keys,
            cat.chunks,
            title_scores,
            ingredient_scores,
            chunk_scores,
            lexical_scoring.body_weight(body_weight_setting, len(required_ingredients)),
        )
    if fusion_mode not in {"weighted_rrf", "weighted_rrf_char"}:
        raise ValueError(
            "RETRIEVAL_LEXICAL_FUSION ต้องเป็น weighted_sum, weighted_rrf หรือ weighted_rrf_char"
        )

    def body_scores_by_recipe(scores):
        best = lexical_scoring.best_chunk_scores(cat.chunks, scores.clip(min=0))
        return [best[key] for key in cat.field_keys]

    channels = [
        (2.0, title_scores),
        (1.0, ingredient_scores),
        (1.0, body_scores_by_recipe(chunk_scores)),
    ]
    if fusion_mode == "weighted_rrf_char":
        lex_index.ensure_character_indexes()
        char_terms = character_ngrams(tokens)
        if char_terms:
            channels.extend(
                [
                    (0.5, lex_index.title_char_bm25.get_scores(char_terms)),
                    (0.5, lex_index.ingredient_char_bm25.get_scores(char_terms)),
                    (0.5, body_scores_by_recipe(lex_index.body_char_bm25.get_scores(char_terms))),
                ]
            )
    return lexical_scoring.weighted_rrf(cat.field_keys, channels, RRF_K)


def rank_lexical_candidates(
    catalog: RecipeCatalog,
    lex_index: LexicalIndex,
    question: str,
    intent: constraints.Intent,
    profile: verifier.Request,
    excluded: frozenset[str],
    tokens: list[str],
    lexical_scores: dict[str, float],
    *,
    fetch_k: int,
    rerank_k: int,
    category: str | None = None,
    meal_type: str | None = None,
    time_budget=None,
) -> list[dict]:
    """Add source evidence, apply exclusions, and rerank the candidate pool."""
    ranked = []
    for idx, key in enumerate(catalog.field_keys):
        evidence = catalog.evidence_by_key[key]
        if profile.kind in {"ซุป", "ข้าวต้ม"} and "ของหวาน" in evidence.kinds:
            continue
        lexical_score = lexical_scores[key]
        match = constraints.evidence_score(intent, evidence)
        if (
            profile.kind not in {None, "อาหารคาว"}
            and profile.kind not in intent.kinds
            and profile.kind in evidence.kinds
        ):
            match += 2
        if profile.region and profile.region in evidence.regions:
            match += 2
        if intent.pair_with and evidence.serves_with(intent.pair_with):
            match += 2
        if not lexical_score and not match:
            continue
        if (
            not accepts_document(
                catalog.documents_by_key[key],
                category=category,
                meal_type=meal_type,
                time_budget=time_budget,
            )
            or evidence.violations(excluded)
        ):
            continue
        if not (
            intent.ingredients
            or intent.kinds
            or intent.methods
            or intent.pair_with
            or (profile.explicit_kind and profile.kind != "อาหารคาว")
            or profile.qualities
            or profile.region
            or intent.excluded
        ):
            field_terms = [
                term
                for term in tokens
                if any(
                    term in lex_index.title_bm25.doc_freqs[doc_idx]
                    or term in lex_index.ingredient_bm25.doc_freqs[doc_idx]
                    for doc_idx in range(len(catalog.field_keys))
                )
            ]
            matched = sum(
                term in lex_index.title_bm25.doc_freqs[idx]
                or term in lex_index.ingredient_bm25.doc_freqs[idx]
                for term in field_terms
            )
            if not field_terms or matched * 2 < len(field_terms):
                continue
        title = catalog.normalized_title_by_key[key]
        anchor = bool(intent.exact_title and title.startswith(intent.exact_title))
        ranked.append(
            {
                "recipe_key": key,
                "score": float(lexical_score + match),
                "origin": "lexical_evidence",
                "title_lookup": anchor,
                "paired_serving": bool(intent.pair_with and evidence.serves_with(intent.pair_with)),
            }
        )

    ranked.sort(
        key=lambda row: (
            not row["title_lookup"],
            bool(intent.pair_with) and not row["paired_serving"],
            -row["score"],
            row["recipe_key"],
        )
    )
    verified = verifier.verify_ranking(
        question,
        intent,
        ranked[:fetch_k],
        catalog.evidence_by_key,
        catalog.sections_by_key,
    )
    return verifier.prioritize_explicit_support(
        question, intent, verified, catalog.evidence_by_key, catalog.sections_by_key
    )[:rerank_k]


def search_standard_evidence(
    catalog: RecipeCatalog,
    lex_index: LexicalIndex,
    question: str,
    *,
    fetch_k: int,
    rerank_k: int,
    fusion: str | None = None,
    body_weight: str | None = None,
    local_backend: str | None = None,
    sqlite_scores_fn=None,
    category: str | None = None,
    meal_type: str | None = None,
    time_budget=None,
) -> list[dict]:
    """Score the ordinary lexical fields and verify recipe evidence."""
    intent = constraints.interpret(question)
    profile = verifier.request_profile(question, intent)
    excluded = verifier.effective_exclusions(intent, profile)
    tokens = query_terms(lex_index.title_normalizer()(intent.lexical_query))
    if not tokens:
        return []
    lexical_scores = lexical_field_scores(
        lex_index,
        tokens,
        profile.required_ingredients,
        fusion=fusion or os.getenv("RETRIEVAL_LEXICAL_FUSION", "weighted_sum"),
        body_weight_setting=body_weight or os.getenv("RETRIEVAL_EXPERIMENT_BODY_WEIGHT", "1"),
        local_backend=local_backend or os.getenv("RETRIEVAL_LOCAL_INDEX", "memory"),
        sqlite_scores_fn=sqlite_scores_fn,
    )
    return rank_lexical_candidates(
        catalog,
        lex_index,
        question,
        intent,
        profile,
        excluded,
        tokens,
        lexical_scores,
        fetch_k=fetch_k,
        rerank_k=rerank_k,
        category=category,
        meal_type=meal_type,
        time_budget=time_budget,
    )


def search_bm25f(
    catalog: RecipeCatalog,
    lex_index: LexicalIndex,
    question: str,
    *,
    fetch_k: int,
    rerank_k: int,
    category: str | None = None,
    meal_type: str | None = None,
    time_budget=None,
    standard_hits: list[dict] | None = None,
) -> list[dict]:
    """Search the title, ingredient, and recipe-body BM25F fields."""
    keys, postings = lex_index.load_bm25f_index()
    lexical = (
        standard_hits
        if standard_hits is not None
        else search_standard_evidence(
            catalog,
            lex_index,
            question,
            fetch_k=fetch_k,
            rerank_k=rerank_k,
            category=category,
            meal_type=meal_type,
            time_budget=time_budget,
        )
    )
    intent = constraints.interpret(question)
    if intent.pair_with or any(row.get("title_lookup") for row in lexical):
        return lexical
    profile = verifier.request_profile(question, intent)
    excluded = verifier.effective_exclusions(intent, profile)
    tokens = query_terms(lex_index.title_normalizer()(intent.lexical_query))
    if not tokens:
        return lexical

    scores = np.zeros(len(keys))
    for token in tokens:
        for doc_id, value in postings.get(token, ()):
            scores[doc_id] += value
    scores /= scores.max() or 1

    ranked = []
    for index, key in enumerate(keys):
        evidence = catalog.evidence_by_key[key]
        if (
            not accepts_document(
                catalog.documents_by_key[key],
                category=category,
                meal_type=meal_type,
                time_budget=time_budget,
            )
            or evidence.violations(excluded)
        ):
            continue
        if profile.kind in {"ซุป", "ข้าวต้ม"} and "ของหวาน" in evidence.kinds:
            continue
        match = constraints.evidence_score(intent, evidence)
        if (
            profile.kind not in {None, "อาหารคาว"}
            and profile.kind not in intent.kinds
            and profile.kind in evidence.kinds
        ):
            match += 2
        if profile.region and profile.region in evidence.regions:
            match += 2
        if not scores[index] and not match:
            continue
        ranked.append(
            {
                "recipe_key": key,
                "score": float(4 * scores[index] + match),
                "origin": "bm25f",
                "title_lookup": False,
            }
        )
    ranked.sort(key=lambda row: (-row["score"], row["recipe_key"]))
    verified = verifier.verify_ranking(
        question,
        intent,
        ranked[:fetch_k],
        catalog.evidence_by_key,
        catalog.sections_by_key,
    )
    return verifier.prioritize_explicit_support(
        question, intent, verified, catalog.evidence_by_key, catalog.sections_by_key
    )[:rerank_k]


def search_bm25f_rrf(
    catalog: RecipeCatalog,
    lex_index: LexicalIndex,
    question: str,
    *,
    fetch_k: int,
    rerank_k: int,
    category: str | None = None,
    meal_type: str | None = None,
    time_budget=None,
    standard_hits: list[dict] | None = None,
) -> list[dict]:
    """Fuse standard lexical evidence and indexed BM25F ranks."""
    lexical = (
        standard_hits
        if standard_hits is not None
        else search_standard_evidence(
            catalog,
            lex_index,
            question,
            fetch_k=fetch_k,
            rerank_k=rerank_k,
            category=category,
            meal_type=meal_type,
            time_budget=time_budget,
        )
    )
    intent = constraints.interpret(question)
    if intent.pair_with or any(row.get("title_lookup") for row in lexical):
        return lexical
    field_ranked = search_bm25f(
        catalog,
        lex_index,
        question,
        fetch_k=fetch_k,
        rerank_k=rerank_k,
        category=category,
        meal_type=meal_type,
        time_budget=time_budget,
        standard_hits=lexical,
    )
    scores: dict[str, float] = defaultdict(float)
    for channel in (lexical, field_ranked):
        for rank, row in enumerate(channel, 1):
            scores[row["recipe_key"]] += 1 / (RRF_K + rank)
    keys = sorted(scores, key=lambda key: (-scores[key], key))[:rerank_k]
    return [{"recipe_key": key, "score": scores[key], "origin": "bm25f_rrf"} for key in keys]
