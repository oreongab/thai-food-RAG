"""Shared retrieval facade for the web API, notebooks, and local evaluation."""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from contextvars import ContextVar
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean
from threading import Lock, RLock

import numpy as np
from dotenv import load_dotenv

from ..chat import conversation, preferences
from ..storage import qdrant_index, sqlite_postings
from . import constraints, focused, lexical, lexical_scoring, verifier
from .catalog import MANIFEST_PATH, ROOT, WORK, RecipeCatalog, get_catalog, reset_catalog_cache
from .embeddings import (
    BGE_REVISION,
    BGE_SPEC,
    BGE_WEIGHTS_FILE,
    BGE_WEIGHTS_REPO,
    BGEEncoder,
)
from .sections import recipe_sections, sha256_file
from .tokenization import REQUEST_WORDS, character_ngrams, lexical_tokens, query_terms

load_dotenv(ROOT / ".env", override=False)
os.environ.setdefault("HF_MODULES_CACHE", str(WORK / "model_cache" / "modules"))

BGE_CACHE = Path(os.getenv("BGE_MODEL_CACHE") or WORK / "model_cache").expanduser()
BGE_BATCH_SIZE = int(os.getenv("BGE_BATCH_SIZE", "8"))
if BGE_BATCH_SIZE < 1:
    raise ValueError("BGE_BATCH_SIZE ต้องเป็นจำนวนเต็มบวก")

FETCH_K = int(os.getenv("RETRIEVAL_FETCH_K", "40"))
RERANK_K = int(os.getenv("RETRIEVAL_RERANK_K", "20"))
TOP_K = 5
CHUNK_POOL = 200
RRF_K = 60
SEARCH_METHOD = "anchored_constraint_filtered"
TITLE_ALIAS_SEARCH = os.getenv("RETRIEVAL_TITLE_ALIASES", "1").strip() == "1"

LATEST_FUSION_HEAD = 20
LATEST_FETCH_K = 200
LATEST_RERANK_K = 100
LATEST_PERSIST = 0.75
LATEST_BROAD_WEIGHT = 0.5
LATEST_ANCHOR_WEIGHT = 0.25
LATEST_ANCHOR_POLICY = "uniform_broad"
LATEST_TAIL_MODE = "union"
LATEST_FUSION_CHANNELS = ("shortcut_field_rrf", "adaptive_body", "bm25f", "shortcut_augmentation")

if not TOP_K <= RERANK_K <= FETCH_K:
    raise ValueError("RETRIEVAL_RERANK_K ต้องอยู่ระหว่าง TOP_K และ FETCH_K")

_category: ContextVar[str | None] = ContextVar("recipe_category", default=None)
_meal_type: ContextVar[str | None] = ContextVar("recipe_meal_type", default=None)
_time_budget: ContextVar = ContextVar("recipe_time_budget", default=None)
_candidate_limits: ContextVar[tuple[int, int] | None] = ContextVar("recipe_candidate_limits", default=None)
_search_mode_override: ContextVar[str | None] = ContextVar("recipe_search_mode_override", default=None)
_body_weight_override: ContextVar[str | None] = ContextVar("recipe_body_weight_override", default=None)
_lexical_fusion_override: ContextVar[str | None] = ContextVar("recipe_lexical_fusion_override", default=None)
_local_index_override: ContextVar[str | None] = ContextVar("recipe_local_index_override", default=None)
_lexical_channel: ContextVar[str] = ContextVar("recipe_lexical_channel", default="standard")
_search_was_called: ContextVar[bool] = ContextVar("recipe_search_was_called", default=False)

_MODEL_LOCK = Lock()
_LEXICAL_LOCK = Lock()
_ANCHORED_LOCK = RLock()

_LEXICAL_INDEX: lexical.LexicalIndex | None = None
embedding_model: BGEEncoder | None = None
qdrant = None
document_vectors = None

UNRESOLVED_INGREDIENT_PAIR = re.compile(
    r"(?:มี|ใช้|ใส่)\s*[^.!?。；;]{1,50}?(?:กับ|และ|[,，])[^.!?。；;]{1,50}"
)
RECIPE_DOMAIN_REQUEST = re.compile(r"เมนู|อาหาร|กับข้าว|สูตร|มื้อ|กิน|ทาน|รับประทาน")


def get_lexical() -> lexical.LexicalIndex:
    """Return the singleton LexicalIndex, building it lazily on first access."""
    global _LEXICAL_INDEX
    if _LEXICAL_INDEX is None:
        with _LEXICAL_LOCK:
            if _LEXICAL_INDEX is None:
                _LEXICAL_INDEX = lexical.LexicalIndex(
                    get_catalog(), title_alias_search=TITLE_ALIAS_SEARCH
                )
    return _LEXICAL_INDEX


def reset_caches() -> None:
    """Reset lazy catalog and lexical singletons."""
    global _LEXICAL_INDEX, document_vectors
    with _LEXICAL_LOCK:
        _LEXICAL_INDEX = None
        document_vectors = None
    reset_catalog_cache()


_CATALOG_ATTRS = {
    "manifest",
    "prepared_only",
    "documents",
    "chunks",
    "documents_by_key",
    "chunks_by_id",
    "sections_by_key",
    "evidence_by_key",
    "title_by_key",
    "normalized_title_by_key",
    "keys_by_title",
    "field_keys",
    "collection_name",
}
_LEXICAL_ATTRS = {"bm25", "title_bm25", "ingredient_bm25"}


def __getattr__(name: str):
    if name in _CATALOG_ATTRS:
        return getattr(get_catalog(), name)
    if name in _LEXICAL_ATTRS:
        return getattr(get_lexical(), name)
    if name == "title_normalizer":
        return get_lexical().title_normalizer()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def current_retrieval_config() -> dict:
    return {
        "method": SEARCH_METHOD,
        "retrieval_mode": "lexical",
        "index_backend": "memory",
        "bm25f_index": "data/indexes/recipe_bm25f.json.gz",
        "fetch_k": LATEST_FETCH_K,
        "rerank_k": LATEST_RERANK_K,
        "top_k": TOP_K,
        "fusion_channels": list(LATEST_FUSION_CHANNELS),
        "fusion_head": LATEST_FUSION_HEAD,
        "fusion_persistence": LATEST_PERSIST,
        "broad_channel_weight": LATEST_BROAD_WEIGHT,
        "anchor_weight": LATEST_ANCHOR_WEIGHT,
        "anchor_policy": LATEST_ANCHOR_POLICY,
        "tail_mode": LATEST_TAIL_MODE,
        "constraints_sha256": sha256_file(constraints.__file__),
        "chat_preferences_sha256": sha256_file(preferences.__file__),
        "category_filter": _category.get(),
        "meal_type_filter": _meal_type.get(),
    }


def accepts(document: dict) -> bool:
    return lexical.accepts_document(
        document,
        category=_category.get(),
        meal_type=_meal_type.get(),
        time_budget=_time_budget.get(),
    )


def fetch_limit() -> int:
    limits = _candidate_limits.get()
    return limits[0] if limits else FETCH_K


def rerank_limit() -> int:
    limits = _candidate_limits.get()
    return limits[1] if limits else RERANK_K


def collapse_chunks(hits: list[dict], limit: int | None = None) -> list[dict]:
    return lexical.collapse_chunks(
        get_catalog(),
        hits,
        limit=FETCH_K if limit is None else limit,
        category=_category.get(),
        meal_type=_meal_type.get(),
        time_budget=_time_budget.get(),
    )


def search_bm25(question: str, *, limit: int | None = None) -> list[dict]:
    return lexical.search_bm25(
        get_catalog(),
        get_lexical(),
        question,
        limit=FETCH_K if limit is None else limit,
        chunk_pool=CHUNK_POOL,
        category=_category.get(),
        meal_type=_meal_type.get(),
        time_budget=_time_budget.get(),
    )


@lru_cache(maxsize=1)
def check_neural_index() -> None:
    cat = get_catalog()
    if cat.prepared_only:
        raise RuntimeError("โหมด neural ต้องสร้างดัชนีด้วย Notebook 02 ก่อน")
    for name in ("torch", "onnxruntime", "transformers", "huggingface-hub", "numpy", "qdrant-client"):
        if version(name) != cat.manifest["packages"][name]:
            raise ValueError(f"รุ่น {name} ต่างจากตอนสร้าง dense index")


def load_embedding_model() -> BGEEncoder:
    check_neural_index()
    return BGEEncoder(BGE_CACHE, local_only=True)


def encode_query(question: str) -> list[float]:
    global embedding_model
    text = question.strip()
    if not text:
        raise ValueError("กรุณาระบุคำถาม")
    with _MODEL_LOCK:
        if embedding_model is None:
            embedding_model = load_embedding_model()
    return embedding_model.encode([text])[0].tolist()


def get_qdrant():
    """Open the configured vector store once per process."""
    global qdrant
    cat = get_catalog()
    if qdrant is None:
        qdrant = qdrant_index.connect(cat.manifest["index"], BGE_SPEC["dimension"], len(cat.chunks))
    return qdrant


def load_document_vectors():
    cat = get_catalog()
    artifact = cat.manifest["artifacts"]["vectors"]
    path = cat.work_dir / artifact["file"]
    if sha256_file(path) != artifact["sha256"]:
        raise ValueError("ไฟล์ document vectors ไม่ตรงกับ manifest")
    vecs = np.load(path)
    if vecs.shape != (len(cat.chunks), BGE_SPEC["dimension"]):
        raise ValueError("ขนาด document vectors ไม่ตรงกับ chunks")
    if not np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-5):
        raise ValueError("document vectors ต้อง normalized เพื่อคำนวณ cosine")
    return vecs


def dense_backend() -> str:
    backend = os.getenv("RETRIEVAL_DENSE_BACKEND", "local").strip().lower()
    if backend not in {"local", "qdrant"}:
        raise ValueError("RETRIEVAL_DENSE_BACKEND ต้องเป็น local หรือ qdrant")
    return backend


def search_dense(query_vector, *, local: bool = False, limit: int | None = None) -> list[dict]:
    global document_vectors
    cat = get_catalog()
    pool = min(CHUNK_POOL, len(cat.chunks))
    if local:
        if document_vectors is None:
            document_vectors = load_document_vectors()
        vector = np.asarray(query_vector, dtype=np.float32)
        length = float(np.linalg.norm(vector))
        if vector.shape != (BGE_SPEC["dimension"],) or not math.isfinite(length) or length == 0:
            raise ValueError("query vector ไม่ถูกต้อง")
        scores = document_vectors @ (vector / length)
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), cat.chunks[i]["chunk_id"]))[
            :pool
        ]
        hits = [
            {"recipe_key": cat.chunks[i]["recipe_key"], "chunk_id": cat.chunks[i]["chunk_id"], "score": float(scores[i])}
            for i in order
        ]
    else:
        if not cat.collection_name:
            raise RuntimeError("manifest ยังไม่ระบุ Qdrant collection")
        points = get_qdrant().query_points(
            collection_name=cat.collection_name,
            query=query_vector,
            limit=pool,
            with_payload=False,
            with_vectors=False,
        ).points
        hits = []
        for point in points:
            chunk_id = str(point.id)
            chunk = cat.chunks_by_id.get(chunk_id)
            if chunk is None:
                raise ValueError("Qdrant คืน chunk ID ที่ไม่มีใน local chunks")
            hits.append({"recipe_key": chunk["recipe_key"], "score": float(point.score), "chunk_id": chunk_id})
        hits.sort(key=lambda row: (-row["score"], row["chunk_id"]))
    return collapse_chunks(hits, limit)


def fuse_rankings(dense: list[dict], lexical_hits: list[dict], *, limit: int | None = None) -> list[dict]:
    scores: dict[str, float] = defaultdict(float)
    evidence: dict[str, str] = {}
    for ranking in (dense, lexical_hits):
        for rank, row in enumerate(ranking, 1):
            key = row["recipe_key"]
            scores[key] += 1.0 / (RRF_K + rank)
            evidence.setdefault(key, row["chunk_id"])
    ordered = sorted(scores, key=lambda key: (-scores[key], key))[: FETCH_K if limit is None else limit]
    return [
        {
            "recipe_key": key,
            "score": scores[key],
            "candidate_rrf_score": scores[key],
            "chunk_id": evidence[key],
            "candidate_rank": rank,
        }
        for rank, key in enumerate(ordered, 1)
    ]


def search_mode() -> str:
    """Auto mode never downloads weights to serve a search request."""
    mode = (_search_mode_override.get() or os.getenv("RETRIEVAL_MODE", "auto")).strip().lower()
    if mode in {"lexical", "neural"}:
        return mode
    if mode != "auto":
        raise ValueError("RETRIEVAL_MODE ต้องเป็น auto, lexical หรือ neural")
    cat = get_catalog()
    if cat.prepared_only:
        return "lexical"
    snapshot = BGE_CACHE / ("models--" + BGE_WEIGHTS_REPO.replace("/", "--")) / "snapshots" / BGE_REVISION
    if not (snapshot / BGE_WEIGHTS_FILE).is_file():
        return "lexical"
    try:
        check_neural_index()
    except (PackageNotFoundError, ValueError):
        return "lexical"
    return "neural"


def _sqlite_scores(tokens: list[str]):
    import sys

    return sqlite_postings.scores(sys.modules[__name__], tokens)


def bm25_field_scores(tokens: list[str]):
    backend = (_local_index_override.get() or os.getenv("RETRIEVAL_LOCAL_INDEX", "memory")).strip().lower()
    lex = get_lexical()
    if backend == "memory":
        return [index.get_scores(tokens) for index in (lex.title_bm25, lex.ingredient_bm25, lex.bm25)]
    if backend == "sqlite":
        return _sqlite_scores(tokens)
    raise ValueError("RETRIEVAL_LOCAL_INDEX ต้องเป็น memory หรือ sqlite")


def lexical_field_scores(tokens: list[str], required_ingredients: frozenset[str]) -> dict[str, float]:
    return lexical.lexical_field_scores(
        get_lexical(),
        tokens,
        required_ingredients,
        fusion=_lexical_fusion_override.get() or os.getenv("RETRIEVAL_LEXICAL_FUSION", "weighted_sum"),
        body_weight_setting=_body_weight_override.get()
        or os.getenv("RETRIEVAL_EXPERIMENT_BODY_WEIGHT", "1"),
        local_backend=_local_index_override.get() or os.getenv("RETRIEVAL_LOCAL_INDEX", "memory"),
        sqlite_scores_fn=_sqlite_scores,
    )


def load_bm25f_index(*, strict_disk: bool = False) -> tuple[tuple[str, ...], dict]:
    return get_lexical().load_bm25f_index(strict_disk=strict_disk)


def _search_standard_evidence(question: str) -> list[dict]:
    return lexical.search_standard_evidence(
        get_catalog(),
        get_lexical(),
        question,
        fetch_k=fetch_limit(),
        rerank_k=rerank_limit(),
        fusion=_lexical_fusion_override.get(),
        body_weight=_body_weight_override.get(),
        local_backend=_local_index_override.get(),
        sqlite_scores_fn=_sqlite_scores,
        category=_category.get(),
        meal_type=_meal_type.get(),
        time_budget=_time_budget.get(),
    )


def search_bm25f(question: str) -> list[dict]:
    return lexical.search_bm25f(
        get_catalog(),
        get_lexical(),
        question,
        fetch_k=fetch_limit(),
        rerank_k=rerank_limit(),
        category=_category.get(),
        meal_type=_meal_type.get(),
        time_budget=_time_budget.get(),
        standard_hits=_search_standard_evidence(question),
    )


def search_bm25f_rrf(question: str) -> list[dict]:
    return lexical.search_bm25f_rrf(
        get_catalog(),
        get_lexical(),
        question,
        fetch_k=fetch_limit(),
        rerank_k=rerank_limit(),
        category=_category.get(),
        meal_type=_meal_type.get(),
        time_budget=_time_budget.get(),
        standard_hits=_search_standard_evidence(question),
    )


def search_local_evidence(question: str) -> list[dict]:
    _search_was_called.set(True)
    channel = _lexical_channel.get()
    if channel == "bm25f":
        return search_bm25f(question)
    if channel == "bm25f_rrf":
        return search_bm25f_rrf(question)
    return _search_standard_evidence(question)


def health_food_lookup(question: str, limit: int) -> list[str]:
    """Select recipe types by explicit food preference, with source-based exclusions."""
    cat = get_catalog()
    text = conversation.tidy(question)
    family = conversation.food_family(text)
    families = (family,) if family else conversation.MILD_FAMILIES
    intent = constraints.interpret(text)
    excluded = intent.excluded
    if re.search(r"ไม่ใส่|ไม่กิน|ไม่เอา|ไม่ใช้|งด|แพ้|ห้าม", text) and not excluded:
        return []
    if re.search(r"โซเดียม|โพแทสเซียม|ระดับ\s*[0-9๐-๙]|มิลลิกรัม", text) or "แพ้" in text:
        return []
    targets = intent.ingredients - excluded
    rows = []
    for key, doc in cat.documents_by_key.items():
        if not accepts(doc):
            continue
        title = cat.normalized_title_by_key[key]
        group = next((i for i, name in enumerate(families) if title.startswith(name)), None)
        if group is None or "แห้ง" in title or title.startswith("ข้าวต้มน้ำวุ้น"):
            continue
        evidence = cat.evidence_by_key[key]
        ingredients, method = cat.sections_by_key.get(key) or recipe_sections(doc)
        if not (ingredients.strip() and method.strip()) or evidence.violations(excluded):
            continue
        if not targets <= evidence.ingredient_support or conversation.CHILI_SEASONING.search(ingredients):
            continue
        rows.append((group, len(title), key))
    rows.sort()
    if family is None:
        first = {}
        for row in rows:
            first.setdefault(row[0], row)
        rows = list(first.values())
    return [row[2] for row in rows[:limit]]


def quick_recipe_lookup(question: str, limit: int):
    cat = get_catalog()
    topic, count = conversation.lookup_topic(question)
    limit = min(limit, count) if count else limit
    exact = [key for key in cat.keys_by_title.get(topic, ()) if accepts(cat.documents_by_key[key])]
    if exact:
        return "exact_title", exact[:limit]

    items = conversation.pantry_items(question)
    if len(items) >= 2:
        matches = []
        for key, doc in cat.documents_by_key.items():
            if not accepts(doc) or not conversation.uses_items(cat.sections_by_key[key][0], items):
                continue
            ingredients, method = cat.sections_by_key[key]
            if not method.strip():
                continue
            evidence = cat.evidence_by_key[key]
            named = sum(
                bool(re.search(constraints.INGREDIENTS.get(item, re.escape(item)), evidence.title))
                for item in items
            )
            primary = sum(item in evidence.primary_ingredients for item in items)
            matches.append((-named, -primary, len(ingredients.splitlines()), key))
        return "pantry_evidence", [row[-1] for row in sorted(matches)[:limit]]

    if topic in conversation.MILD_FAMILIES:
        return "meal_type_evidence", health_food_lookup(topic, limit)
    if topic not in constraints.INGREDIENTS:
        return None

    matches = []
    for key, doc in cat.documents_by_key.items():
        evidence = cat.evidence_by_key[key]
        if not accepts(doc) or topic not in evidence.ingredient_support:
            continue
        if topic not in evidence.primary_ingredients and topic not in constraints.matches(
            evidence.title, {topic: constraints.INGREDIENTS[topic]}
        ):
            continue
        ingredients, method = cat.sections_by_key.get(key) or recipe_sections(doc)
        if not ingredients.strip() or not method.strip():
            continue
        matches.append(
            (topic not in evidence.primary_ingredients, not evidence.title.startswith(topic), len(evidence.title), key)
        )
    if not matches:
        return None
    matches.sort()
    return "ingredient_evidence", [row[-1] for row in matches[:limit]]


def _retrieve_standard(
    question: str, query_vector=None, *, local: bool = True, category: str | None = None, bypass_shortcuts: bool = False
) -> list[dict]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("กรุณาระบุคำถาม")
    token = _category.set(category)
    budget = conversation.TIME_LIMIT.search(question)
    time_token = _time_budget.set(budget)
    try:
        if budget:
            question = conversation.TIME_LIMIT.sub("", question).strip() or "อาหาร"
        quick = None if bypass_shortcuts else quick_recipe_lookup(question, rerank_limit())
        if quick is not None:
            origin, keys = quick
            return [{"recipe_key": key, "score": 1 / rank, "origin": origin} for rank, key in enumerate(keys, 1)]
        return search_local_evidence(question)
    finally:
        _time_budget.reset(time_token)
        _category.reset(token)


def _retrieve_channel(question: str, name: str, *, category: str | None = None) -> list[dict]:
    body_weight = "adaptive" if name in {"shortcut_field_rrf", "adaptive_body"} else "1"
    channel = "bm25f_rrf" if name == "shortcut_field_rrf" else "bm25f" if name == "bm25f" else "standard"
    previous_called = _search_was_called.set(False)
    channel_token = _lexical_channel.set(channel)
    body_token = _body_weight_override.set(body_weight)
    fusion_token = _lexical_fusion_override.set("weighted_sum")
    index_token = _local_index_override.set("memory")
    try:
        if name == "shortcut_augmentation":
            initial = _retrieve_standard(question, category=category)
            called = _search_was_called.get()
            if called and len(initial) >= LATEST_RERANK_K:
                return initial
            supplemental = _retrieve_standard(question, category=category, bypass_shortcuts=True)
            seen = {row["recipe_key"] for row in initial}
            return (initial + [row for row in supplemental if row["recipe_key"] not in seen])[:LATEST_RERANK_K]

        shortcut = _retrieve_standard(question, category=category)
        called = _search_was_called.get()
        if name != "shortcut_field_rrf" or called or (shortcut and shortcut[0].get("origin") == "exact_title"):
            return shortcut
        general = _retrieve_standard(question, category=category, bypass_shortcuts=True)
        scores: dict[str, float] = defaultdict(float)
        for channel_rows in (shortcut, general):
            for rank, row in enumerate(channel_rows, 1):
                scores[row["recipe_key"]] += 1 / (RRF_K + rank)
        keys = sorted(scores, key=lambda key: (-scores[key], key))
        rows_by_key = {row["recipe_key"]: row for row in [*general, *shortcut]}
        return [
            {**rows_by_key[key], "score": scores[key], "origin": "shortcut_field_rrf"}
            for key in keys[:LATEST_RERANK_K]
        ]
    finally:
        _local_index_override.reset(index_token)
        _lexical_fusion_override.reset(fusion_token)
        _body_weight_override.reset(body_token)
        _lexical_channel.reset(channel_token)
        _search_was_called.reset(previous_called)


def _latest_source_support(recipe_keys: set[str], intent: constraints.Intent, request: verifier.Request) -> dict[str, float]:
    cat = get_catalog()
    required = request.required_ingredients or request.available_ingredients or intent.ingredients
    scores = {}
    for key in recipe_keys:
        recipe = cat.evidence_by_key[key]
        signals = []
        if required:
            signals.append(len(required & recipe.ingredients) / len(required))
        if intent.methods:
            signals.append(len(intent.methods & recipe.methods) / len(intent.methods))
        if request.explicit_kind and request.kind:
            signals.append(float(request.kind in recipe.kinds))
        if request.region:
            signals.append(float(request.region in recipe.regions))
        scores[key] = mean(signals) if signals else 0.0
    return scores


def _latest_fuse_head(channels: list[list[str]], support: dict[str, float]) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for channel_index, channel in enumerate(channels):
        prefix = channel[:LATEST_FUSION_HEAD]
        if not prefix:
            continue
        channel_weight = LATEST_BROAD_WEIGHT if channel_index == 0 else 1.0
        discounts = [1 / math.log2(rank + 1) for rank in range(1, len(prefix) + 1)]
        channel_weight *= (
            1
            + sum(discount * support[key] for key, discount in zip(prefix, discounts, strict=True))
            / sum(discounts)
        )
        for rank, key in enumerate(prefix, 1):
            scores[key] += LATEST_PERSIST ** (rank - 1) * channel_weight * (1 + support[key])
    return sorted(scores, key=lambda key: (-scores[key], key))[:LATEST_FUSION_HEAD]


def _latest_fuse_recipe_head(profile, rankings: dict[str, list[str]]) -> list[str]:
    cat = get_catalog()
    intent, request, excluded, preserve_order = profile
    broad = rankings["shortcut_field_rrf"]
    if preserve_order:
        return broad[:LATEST_RERANK_K]
    candidate_keys = set().union(*(rankings[name] for name in LATEST_FUSION_CHANNELS))
    eligible = {key for key in candidate_keys if not cat.evidence_by_key[key].violations(excluded)}
    channels = [
        [key for key in rankings[name] if key in eligible]
        for name in ("shortcut_field_rrf", "adaptive_body", "bm25f")
    ]
    support = _latest_source_support(
        set().union(*(channel[:LATEST_FUSION_HEAD] for channel in channels)),
        intent,
        request,
    )
    head = _latest_fuse_head(channels, support)
    augmented = [key for key in rankings["shortcut_augmentation"] if key in eligible]
    if LATEST_TAIL_MODE == "union":
        tail = list(dict.fromkeys([*channels[0], *augmented]))
    else:
        raise ValueError(f"ไม่รองรับ fusion tail mode {LATEST_TAIL_MODE!r}")
    return list(dict.fromkeys([*head, *tail]))[:LATEST_RERANK_K]


def retrieve_latest_recipes(
    question: str, query_vector=None, *, local: bool = True, category: str | None = None
) -> list[dict]:
    """Run local multi-channel lexical fusion and apply user constraints."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("กรุณาระบุคำถาม")
    cat = get_catalog()
    with _ANCHORED_LOCK:
        limits_token = _candidate_limits.set((LATEST_FETCH_K, LATEST_RERANK_K))
        mode_token = _search_mode_override.set("lexical")
        category_token = _category.set(category)
        budget = conversation.TIME_LIMIT.search(question)
        budget_token = _time_budget.set(budget)
        try:
            search_question = conversation.TIME_LIMIT.sub("", question).strip() if budget else question
            search_question = search_question or "อาหาร"
            declared_pantry = conversation.pantry_items(search_question)
            if declared_pantry:
                search_question = f"มี {' กับ '.join(declared_pantry)} ทำอะไรได้บ้าง"

            rankings = {
                name: [row["recipe_key"] for row in _retrieve_channel(search_question, name, category=category)]
                for name in LATEST_FUSION_CHANNELS
            }
            intent = constraints.interpret(search_question)
            request = verifier.request_profile(search_question, intent)
            excluded = verifier.effective_exclusions(intent, request)
            direct = quick_recipe_lookup(search_question, LATEST_RERANK_K)
            preserve_order = bool(intent.pair_with or (direct and direct[0] == "exact_title"))

            broad = rankings["shortcut_field_rrf"]
            unresolved_pair_match = UNRESOLVED_INGREDIENT_PAIR.search(search_question)
            explicit_unparsed_pair = False
            if (
                unresolved_pair_match
                and not intent.ingredients
                and not request.available_ingredients
                and not request.required_ingredients
                and not (direct and direct[0] in {"exact_title", "pantry_evidence"})
            ):
                lex = get_lexical()
                pair_tokens = query_terms(lex.title_normalizer()(unresolved_pair_match.group(0)))
                vocab = set(lex.title_bm25.idf) | set(lex.ingredient_bm25.idf) | set(lex.bm25.idf)
                # Only reject an unresolved pair when it contains out-of-vocabulary terms
                # (e.g., fictional items) rather than real corpus ingredients absent from
                # the small structured regex table.
                explicit_unparsed_pair = bool(pair_tokens) and any(
                    tok not in vocab for tok in pair_tokens
                )
            has_intent = bool(
                intent.ingredients
                or intent.kinds
                or intent.methods
                or intent.pair_with
                or intent.exact_title
                or request.explicit_kind
                or request.region
                or request.qualities
            )
            if explicit_unparsed_pair or (
                not has_intent
                and not rankings["shortcut_augmentation"]
                and not RECIPE_DOMAIN_REQUEST.search(search_question)
            ):
                final: list[str] = []
            elif preserve_order or (not has_intent and RECIPE_DOMAIN_REQUEST.search(search_question)):
                final = broad[:LATEST_RERANK_K]
            else:
                final = _latest_fuse_recipe_head((intent, request, excluded, preserve_order), rankings)
                reranked = set(final)
                seed = [key for key in rankings["shortcut_field_rrf"] if key in reranked][:LATEST_FUSION_HEAD]
                refined = final[:LATEST_FUSION_HEAD]
                base_scores = {key: LATEST_PERSIST ** index for index, key in enumerate(seed)}
                refined_scores = {key: LATEST_PERSIST ** index for index, key in enumerate(refined)}
                keys = list(dict.fromkeys([*seed, *refined]))
                keys.sort(
                    key=lambda key: -(
                        (1 - LATEST_ANCHOR_WEIGHT) * base_scores.get(key, 0)
                        + LATEST_ANCHOR_WEIGHT * refined_scores.get(key, 0)
                    )
                )
                final = list(dict.fromkeys([*keys[:LATEST_FUSION_HEAD], *final]))[:LATEST_RERANK_K]

            if final and not preserve_order:
                verified = verifier.verify_ranking(
                    search_question,
                    intent,
                    [{"recipe_key": key} for key in final],
                    cat.evidence_by_key,
                    cat.sections_by_key,
                    window=LATEST_FUSION_HEAD,
                )
                final = [row["recipe_key"] for row in verified]

            if direct and direct[0] in {"exact_title", "pantry_evidence"} and direct[1]:
                direct_keys = list(direct[1])
                _, requested_count = conversation.lookup_topic(search_question)
                requested_count = focused.extract_requested_count(search_question) or requested_count
                if requested_count:
                    final = direct_keys[:requested_count]
                else:
                    final = list(dict.fromkeys([*direct_keys, *final]))[:LATEST_RERANK_K]
            return _apply_latest_constraints(question, final)
        finally:
            _time_budget.reset(budget_token)
            _category.reset(category_token)
            _search_mode_override.reset(mode_token)
            _candidate_limits.reset(limits_token)


def _apply_latest_constraints(question: str, rows: list) -> list[dict]:
    import sys

    cat = get_catalog()
    _, avoid, allergens, unknown = preferences.food_terms(question, preferences.ChatContext())
    context = preferences.ChatContext(
        avoid=avoid,
        allergens=allergens,
        unknown_allergy=unknown,
        avoid_spicy=bool(conversation.AVOID_SPICY.search(question)),
    )
    if unknown:
        return []
    filtered = []
    for rank, row in enumerate(rows, 1):
        key = row["recipe_key"] if isinstance(row, dict) else row
        document = cat.documents_by_key[key]
        if not accepts(document) or preferences.conflicts(sys.modules[__name__], document, context):
            continue
        filtered.append(
            {
                "recipe_key": key,
                "score": float(row.get("score", 1 / rank)) if isinstance(row, dict) else 1 / rank,
                "origin": row.get("origin", SEARCH_METHOD) if isinstance(row, dict) else SEARCH_METHOD,
            }
        )
    return filtered


def retrieve_recipes(question: str, query_vector=None, *, local: bool = True, category: str | None = None) -> list[dict]:
    """Use the same locally evaluated retrieval method in the API and notebooks."""
    return retrieve_latest_recipes(question, query_vector=query_vector, local=local, category=category)
