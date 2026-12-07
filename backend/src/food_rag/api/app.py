"""Serve the recipe frontend, retrieval endpoints, and grounded chat."""

from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import logging
import math
import os
import re
import time
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

# Support IDEs that execute this file by path (for example, “Run Python File”).
# In that mode Python does not know this module's package, so relative imports
# below need the source root and an explicit package name.
if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "food_rag.api"

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..chat import preferences, conversation
from . import messages
from .intent_patterns import MEAL_FORM_REQUEST, NUTRITION_QUESTION, RECIPE_REQUEST, SIMPLE_ACTION
from ..llm.prompts import (
    ALLERGENS_LABEL,
    AVOIDED_INGREDIENTS_LABEL,
    AVOID_SPICY_CONTEXT,
    add_previous_recipes_for_comparison,
    recipe_followup_question,
    recipe_question_with_constraints,
)
from ..llm.grounded_chat import (
    ChatError,
    MissingRecipeCitation,
    TyphoonChat,
    answer_from_recipes,
    conversational_recipe_answer,
    compare_cards,
    plan_conversation,
    review_general_route,
    route_or_answer_general,
)
from ..search.constraints import HEADING
from ..search.focused import parse_focused_request
from ..search import constraints as rules

ROOT = Path(__file__).resolve().parents[4]
FRONTEND = ROOT / "frontend" / "src"
load_dotenv(ROOT / ".env", override=False)
SEARCH_LOCK = Lock()
logger = logging.getLogger("uvicorn.error")
HYBRID_METHOD = "guarded_qdrant_hybrid"


def is_broad_health_recipe_request(question):
    return bool(
        RECIPE_REQUEST.search(question)
        and conversation.HEALTH_CONTEXT.search(question)
        and not conversation.MEDICAL_LIMIT.search(question)
    )


def mentions_catalog_recipe(engine, question):
    """Match an explicitly named recipe against normalized catalog titles."""
    normalized_question = rules.normalize_title(question)
    matching_titles = (
        title for title in engine.keys_by_title
        if len(title.replace(" ", "")) >= 4 and title in normalized_question
    )
    return max(matching_titles, key=len, default=None)


def named_recipe_nutrition_search(question, decision=None):
    """Use RAG for an exact recipe nutrition question if LLM routing fails."""
    if not NUTRITION_QUESTION.search(question):
        return None
    engine, _ = catalog()
    if not mentions_catalog_recipe(engine, question):
        return None
    result = {
        **(decision or {}),
        "route": "search",
        "query": question,
        "needs_nutrition": True,
        "needs_adaptation": False,
        "exclude_previous": False,
    }
    result.setdefault("context_mode", "new")
    result.setdefault("search_type", "standard")
    return result


def web_retrieval_mode():
    mode = os.getenv("RETRIEVAL_WEB_MODE", "guarded_hybrid").strip().lower()
    if mode not in {"guarded_hybrid", "lexical"}:
        raise ValueError("RETRIEVAL_WEB_MODE ต้องเป็น guarded_hybrid หรือ lexical")
    return mode


def guarded_hybrid(engine, question, *, category=None, query_vector=None, simple=False, local=False):
    """ใช้ผล lexical สิบอันดับแรก แล้วผสาน Qdrant ตามการทดลองบน dev."""
    started = time.perf_counter()
    baseline = engine.retrieve_latest_recipes(question, category=category)
    logger.info("chat_timing stage=lexical duration_ms=%.0f", (time.perf_counter() - started) * 1000)
    base = [row["recipe_key"] for row in baseline]
    health_candidates = []
    if not base and not simple and not is_broad_health_recipe_request(question):
        return []
    intent = engine.constraints.interpret(question)
    category_token = engine._category.set(category)
    try:
        if is_broad_health_recipe_request(question):
            health_candidates = engine.health_food_lookup(question, 20)
        direct = engine.quick_recipe_lookup(question, 100)
        if (not simple and intent.exact_title) or intent.pair_with or (direct and direct[0] == "exact_title"):
            return base
        started = time.perf_counter()
        cold_embedding = query_vector is None and getattr(engine, "embedding_model", None) is None
        vector = query_vector if query_vector is not None else engine.encode_query(question)
        logger.info("chat_timing stage=query_embedding duration_ms=%.0f cold_start=%s",
                    (time.perf_counter() - started) * 1000, cold_embedding)
        started = time.perf_counter()
        dense = engine.search_dense(vector, local=local, limit=100)
        logger.info("chat_timing stage=qdrant duration_ms=%.0f", (time.perf_counter() - started) * 1000)
        dense = engine._apply_latest_constraints(question, dense)
        request = engine.verifier.request_profile(question, intent)
        excluded = engine.verifier.effective_exclusions(intent, request)
        budget = engine.conversation.TIME_LIMIT.search(question)
        dense = [row for row in dense
                 if (not category or engine.documents_by_key[row["recipe_key"]]["category"] == category)
                 and not engine.evidence_by_key[row["recipe_key"]].violations(excluded)
                 and (not budget or engine.conversation.fits_time(
                     engine.documents_by_key[row["recipe_key"]]["body"], budget))]
    finally:
        engine._category.reset(category_token)

    base = list(dict.fromkeys([*health_candidates, *base]))
    dense_keys = [row["recipe_key"] for row in dense][:(100 if simple else 20)]
    base_position = {key: rank for rank, key in enumerate(base, 1)}
    dense_position = {key: rank for rank, key in enumerate(dense_keys, 1)}
    protected = [] if simple else base[:10]
    protected_set = set(protected)
    candidates = [key for key in dict.fromkeys([*base[len(protected):], *dense_keys]) if key not in protected_set]

    def fusion_key(key):
        lexical = 1 / (60 + base_position[key]) if key in base_position else 0
        semantic = 1 / (60 + dense_position[key]) if key in dense_position else 0
        return (-(lexical + semantic), base_position.get(key, 10000), key)

    candidates.sort(key=fusion_key)
    return [*protected, *candidates][:100]

def warm_retrieval():
    """Prepare retrieval before the web server accepts its first request."""
    started = time.perf_counter()
    engine, _ = catalog()
    if web_retrieval_mode() == "guarded_hybrid":
        engine.load_bm25f_index()
        engine.encode_query("อาหาร")
        engine.get_qdrant()
    logger.info("chat_timing stage=retrieval_startup duration_ms=%.0f",
                (time.perf_counter() - started) * 1000)


@asynccontextmanager
async def lifespan(app):
    try:
        await run_in_threadpool(warm_retrieval)
    except Exception as exc:
        raise RuntimeError("เตรียมระบบค้นไม่สำเร็จ ตรวจดัชนี โมเดล BGE-M3 และการเชื่อม Qdrant") from exc
    yield


app = FastAPI(title="Thai Food RAG", lifespan=lifespan)


@app.middleware("http")
async def log_chat_duration(request, call_next):
    if request.url.path != "/api/chat":
        return await call_next(request)
    started = time.perf_counter()
    try:
        return await call_next(request)
    finally:
        logger.info("chat_timing stage=total duration_ms=%.0f", (time.perf_counter() - started) * 1000)


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


class ChatTurn(BaseModel):
    question: str = Field(max_length=1500)
    answer: str = Field(max_length=2000)


class ChatInput(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    recipe_id: str | None = Field(default=None, max_length=64)
    previous_recipe_ids: list[Annotated[str, Field(max_length=64)]] = Field(default_factory=list, max_length=5)
    pending: Literal["meal", "recipe", "goal", "relax_time", "pantry"] | None = None
    category: str | None = Field(default=None, max_length=100)
    meal_type: Literal["อาหารคาว", "ของหวาน", "เครื่องเคียง", "เครื่องดื่ม", "ของทานเล่น"] | None = None
    context: preferences.ChatContext = Field(default_factory=preferences.ChatContext)
    history: list[ChatTurn] = Field(default_factory=list, max_length=6)


@dataclass(frozen=True)
class ChatTurnState:
    """Values parsed once from the current message and saved chat context."""

    request: ChatInput
    question: str
    text: str
    search_text: str
    prior: preferences.ChatContext
    context: preferences.ChatContext
    avoid: list[str]
    allergens: list[str]
    unknown_allergy: bool
    avoid_spicy: bool
    more: bool
    reference: bool
    family: str | None
    new_constraint: bool


# Catalog and recipe cards

def recipe_id(document):
    return hashlib.sha256(document["recipe_key"].encode("utf-8")).hexdigest()


def document_card(engine, document):
    ingredients, methods = engine.recipe_sections(document)
    body = document["body"]
    headings = list(HEADING.finditer(body))
    intro = ""
    for index, heading in enumerate(headings):
        if heading[1].strip() == "เกริ่นนำ":
            end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
            intro = body[heading.end():end].strip()
            break
    return {
        "id": recipe_id(document), "recipe_key": document["recipe_key"], "recipe_name": document["title"],
        "category": document["category"], "meal_type": recipe_meal_type(document),
        "intro": intro, "ingredients": ingredients.strip(), "instructions": methods.strip(),
        "source": document["path"], "source_url": f"/api/recipes/{recipe_id(document)}/source",
    }


def recipe_meal_type(document):
    return document.get("meal_type") or rules.BOOK_MEAL_TYPES.get(document.get("source_section"))


def matches_meal_type(document, meal_type):
    return meal_type is None or recipe_meal_type(document) == meal_type


def response_source_limit(question):
    """Give the model several candidates to compare, even when one answer is requested."""
    _, requested = conversation.lookup_topic(question)
    return min(max(requested or 1, 3), 5)


def health_recipe_search(turn):
    """Keep broad patient-menu requests on the recipe-grounded path."""
    if not is_broad_health_recipe_request(turn.text):
        return None
    return {
        "route": "search", "query": turn.question, "needs_nutrition": False,
        "needs_adaptation": False, "exclude_previous": False,
        "search_type": "standard", "context_mode": "new", "retain_type": False,
    }


def health_recipe_followup_search(turn):
    """Carry a broad health-menu request through a meal-format refinement."""
    if (turn.prior.meal not in {"mild", "soft"}
            or not MEAL_FORM_REQUEST.search(turn.text)
            or conversation.MEDICAL_LIMIT.search(turn.text)):
        return None
    recent_health_request = any(
        is_broad_health_recipe_request(previous.question)
        for previous in turn.request.history[-6:]
    )
    if not recent_health_request:
        return None
    return {
        "route": "search", "query": turn.question, "needs_nutrition": False,
        "needs_adaptation": False, "exclude_previous": False,
        "search_type": "standard", "context_mode": "continue", "retain_type": True,
        "preserve_health_context": True,
    }


def matching_recipe_titles(engine, question, category=None, meal_type=None):
    """Find whole titles, including a title with an omitted cooking verb."""
    topic, _ = conversation.lookup_topic(question)
    if len(topic.replace(" ", "")) < 4:
        return []
    keys = list(engine.keys_by_title.get(topic, ()))
    if not keys:
        for method in ("ผัด", "ต้ม", "ทอด", "ย่าง", "นึ่ง", "อบ"):
            keys.extend(engine.keys_by_title.get(method + topic, ()))
    return [engine.documents_by_key[key] for key in keys
            if key in engine.documents_by_key
            and (not category or engine.documents_by_key[key]["category"] == category)
            and matches_meal_type(engine.documents_by_key[key], meal_type)]


@lru_cache(maxsize=1)
def load_catalog():
    started = time.perf_counter()
    from ..search import engine as retrieval_engine

    logger.info("chat_timing stage=catalog_load duration_ms=%.0f", (time.perf_counter() - started) * 1000)
    return retrieval_engine, {recipe_id(doc): doc for doc in retrieval_engine.documents}


def catalog():
    try:
        return load_catalog()
    except (OSError, ValueError, RuntimeError):
        raise HTTPException(503, messages.RECIPE_CONTEXT_UNAVAILABLE) from None


@lru_cache(maxsize=128)
def retrieve_cached(engine, question, category, local, mode, meal_type=None, search_type="standard"):
    with SEARCH_LOCK:
        token = engine._meal_type.set(meal_type)
        category_token = engine._category.set(category)
        try:
            if mode == "guarded_hybrid":
                return tuple((key, HYBRID_METHOD) for key in guarded_hybrid(
                    engine, question, category=category, simple=search_type == "simple"))
            ranks = engine.retrieve_recipes(question, local=local, category=category)
            results = [(hit["recipe_key"], hit.get("origin") or engine.SEARCH_METHOD) for hit in ranks]
            if is_broad_health_recipe_request(question):
                candidates = engine.health_food_lookup(question, 20)
                results = list(dict.fromkeys([*((key, "health_food_evidence") for key in candidates), *results]))
            return tuple(results)
        finally:
            engine._category.reset(category_token)
            engine._meal_type.reset(token)


@lru_cache(maxsize=1)
def ingredient_statistics(engine):
    """Count ingredient terms across recipes, using only the current corpus."""
    frequency = Counter()
    profiles = {}
    for doc in engine.documents:
        ingredients, method = engine.recipe_sections(doc)
        items = [line.strip()[1:].strip() for line in ingredients.splitlines()
                 if line.strip().startswith(('-', '*', '•'))]
        if len(items) < 2 or not method.strip():
            continue
        terms = [set(token for token in engine.lexical_tokens(line.split('(')[0])
                     if len(token) > 1 and not token.isnumeric()) for line in items]
        frequency.update(set().union(*terms))
        profiles[doc["recipe_key"]] = (items, terms)
    return frequency, profiles


def recipe_complexity(engine, document):
    """Use source-visible ingredient rows and action verbs, with text length as a guard."""
    ingredients, instructions = engine.recipe_sections(document)
    ingredient_count = sum(
        line.strip().startswith(("-", "*", "•"))
        for line in ingredients.splitlines() if line.strip()
    )
    action_count = len(list(SIMPLE_ACTION.finditer(instructions)))
    instruction_length = len("".join(instructions.split()))
    if not ingredient_count or not action_count or not instruction_length:
        return None
    return ingredient_count, action_count, instruction_length


def is_structurally_simpler(engine, document, baseline):
    complexity = recipe_complexity(engine, document)
    return bool(complexity and complexity[0] <= baseline[0] and complexity[1] <= baseline[1]
                and complexity[2] <= baseline[2]
                and (complexity[0] < baseline[0] or complexity[1] < baseline[1]))


def simple_recipe_candidates(engine, category, meal_type, request=None, simpler_than=None):
    """Rank by source-visible ingredient rows, cooking actions, then text length."""
    frequency, profiles = ingredient_statistics(engine)
    candidates = []
    for doc in engine.documents:
        if (category and doc["category"] != category) or not matches_meal_type(doc, meal_type):
            continue
        if request and engine.verifier.explicit_support_mismatches(request, engine.evidence_by_key[doc["recipe_key"]]):
            continue
        profile = profiles.get(doc["recipe_key"])
        if not profile:
            continue
        items, terms = profile
        complexity = recipe_complexity(engine, doc)
        if not complexity or (simpler_than and not is_structurally_simpler(engine, doc, simpler_than)):
            continue
        prevalence = sum(max((math.log1p(frequency[token]) for token in entry), default=0)
                         for entry in terms) / len(items)
        candidates.append((complexity[0], complexity[1], complexity[2], -prevalence, doc["recipe_key"]))
    candidates.sort()
    return tuple((key, "simple_structure_candidates") for _, _, _, _, key in candidates[:100])


def find_documents(engine, question, category=None, top_k=5, meal_type=None, search_type="standard",
                   simpler_than=None):
    try:
        use_local_vectors = engine.dense_backend() == "local"
        results = retrieve_cached(
            engine, question, category, use_local_vectors,
            web_retrieval_mode(), meal_type, search_type,
        )
        if search_type == "standard" and not simpler_than:
            titles = matching_recipe_titles(engine, question, category, meal_type)
            title_keys = {doc["recipe_key"] for doc in titles}
            results = tuple((doc["recipe_key"], "matched_title") for doc in titles) + tuple(
                (key, origin) for key, origin in results if key not in title_keys
            )
        intent = rules.interpret(question)
        if search_type == "simple" and not (intent.ingredients or intent.methods or intent.excluded):
            request = engine.verifier.request_profile(question, intent)
            structural = simple_recipe_candidates(engine, category, meal_type, request, simpler_than)
            scores = {}
            origins = {}
            for channel in (results, structural):
                for rank, (key, origin) in enumerate(channel, 1):
                    scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
                    origins.setdefault(key, origin)
            results = tuple((key, origins[key]) for key in sorted(scores, key=lambda key: (-scores[key], key)))
        if simpler_than:
            results = tuple((key, origin) for key, origin in results
                            if key in engine.documents_by_key
                            and is_structurally_simpler(engine, engine.documents_by_key[key], simpler_than))
        results = tuple(
            (key, origin) for key, origin in results
            if key in engine.documents_by_key
            and (not category or engine.documents_by_key[key]["category"] == category)
            and matches_meal_type(engine.documents_by_key[key], meal_type)
        )
    except Exception as exc:
        logger.error("Recipe retrieval failed: %s", type(exc).__name__)
        raise HTTPException(503, messages.RECIPE_SEARCH_FAILED) from None
    return results[:top_k]


def clean_question(value):
    question = value.strip()
    if not question:
        raise HTTPException(422, messages.QUESTION_REQUIRED)
    return question


def first_turn_recipe_search(turn):
    """Recognize an explicit ingredient request without rewriting the question."""
    request, question = turn.request, turn.question
    if (request.history or request.pending or request.recipe_id or request.previous_recipe_ids
            or (turn.prior.model_fields_set - {"available_ingredients"}) or turn.unknown_allergy
            or turn.avoid or turn.allergens or turn.avoid_spicy):
        return None
    if (not RECIPE_REQUEST.search(question) or NUTRITION_QUESTION.search(question)
            or conversation.SYNTHESIS.search(question) or conversation.TIME_LIMIT.search(question)
            or conversation.HEALTH_CONTEXT.search(question) or conversation.MEDICAL_LIMIT.search(question)
            or re.search(r"ง่าย|ซับซ้อน|วัตถุดิบน้อย|ส่วนผสมน้อย|เครื่องปรุงน้อย", question)):
        return None
    items = conversation.pantry_items(question)
    if not items or any(not any(re.fullmatch(pattern, item, re.IGNORECASE)
                                for pattern in rules.INGREDIENTS.values()) for item in items):
        return None
    intent = rules.interpret(question)
    if not intent.ingredients or intent.excluded:
        return None
    return {"route": "search", "query": question, "needs_nutrition": False,
            "needs_adaptation": False, "exclude_previous": False,
            "search_type": "standard", "context_mode": "new"}


def prepare_chat_turn(request):
    """Normalize one message and resolve constraints saved from earlier turns."""
    question = clean_question(request.question)
    text = conversation.chat_search_text(question)
    prior = request.context

    if request.pending == "relax_time" and text in {"ได้", "ได้เลย", "ตกลง", "เอา", "ดู", "โอเค"}:
        text = conversation.TIME_LIMIT.sub("", prior.topic).strip()
    if request.pending == "meal" and not prior.model_fields_set:
        prior = prior.model_copy(update={"meal": "mild"})

    if preferences.RESET_TOPIC.search(text):
        prior = preferences.ChatContext(allergens=prior.allergens, unknown_allergy=prior.unknown_allergy)
        text = preferences.RESET_TOPIC.sub("", text)
        request = request.model_copy(update={"recipe_id": None, "previous_recipe_ids": [], "context": prior})
    if preferences.HEALED.search(text):
        prior = preferences.ChatContext(
            allergens=prior.allergens,
            unknown_allergy=prior.unknown_allergy,
            available_ingredients=prior.available_ingredients,
        )
        text = preferences.HEALED.sub("", text).strip()
    declared_ingredients = conversation.pantry_items(question)
    if declared_ingredients:
        prior = prior.model_copy(update={"available_ingredients": declared_ingredients[:18]})
    if prior.unknown_allergy and request.pending == "meal" and text in preferences.ALLERGY_ALIASES:
        text = "แพ้" + text

    search_text, avoid, allergens, unknown_allergy = preferences.food_terms(text, prior)
    avoid_spicy = prior.avoid_spicy or bool(conversation.AVOID_SPICY.search(search_text))
    search_text = conversation.AVOID_SPICY.sub(" ", search_text).strip()
    more = bool(preferences.MORE.fullmatch(search_text))
    reference = conversation.is_recipe_reference(search_text) or bool(
        (request.recipe_id or prior.last_recipe_ids or request.previous_recipe_ids)
        and conversation.RELATIVE_DETAIL.fullmatch(search_text)
    )
    family = preferences.family_in(search_text)
    new_constraint = (
        avoid != prior.avoid
        or allergens != prior.allergens
        or avoid_spicy != prior.avoid_spicy
    )
    context = prior.model_copy(
        update={
            "avoid": avoid[:18],
            "avoid_spicy": avoid_spicy,
            "allergens": allergens[:18],
            "unknown_allergy": unknown_allergy,
        }
    )
    return ChatTurnState(
        request=request,
        question=question,
        text=text,
        search_text=search_text,
        prior=prior,
        context=context,
        avoid=avoid,
        allergens=allergens,
        unknown_allergy=unknown_allergy,
        avoid_spicy=avoid_spicy,
        more=more,
        reference=reference,
        family=family,
        new_constraint=new_constraint,
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health():
    engine, docs = catalog()
    mode = web_retrieval_mode()
    return {"status": "ok", "recipe_count": len(docs), "build_id": engine.manifest["build_id"],
            "retrieval_method": HYBRID_METHOD if mode == "guarded_hybrid" else engine.SEARCH_METHOD,
            "retrieval_mode": mode,
            "dense_backend": "qdrant" if mode == "guarded_hybrid" else None,
            "lexical_index": "memory",
            "dense_connection_checked": False,
            "chat_configured": bool(os.getenv("OPENTYPHOON_API_KEY", "").strip())}


@app.get("/api/filters")
def filter_options(category: str | None = Query(None, max_length=100)):
    """Report available meal types from the current recipe catalog."""
    engine, _ = catalog()
    documents = [doc for doc in engine.documents if not category or doc["category"] == category]
    counts = Counter(recipe_meal_type(doc) for doc in documents if recipe_meal_type(doc))
    meal_types = ("อาหารคาว", "ของหวาน", "เครื่องเคียง", "เครื่องดื่ม", "ของทานเล่น")
    return {"total": len(documents), "meal_type_counts": {kind: counts[kind] for kind in meal_types}}


@app.get("/api/search")
def search(q: str = Query(min_length=1, max_length=500),
           top_k: int = Query(5, ge=1, le=20),
           category: str | None = Query(None, max_length=100),
           meal_type: Literal["อาหารคาว", "ของหวาน", "เครื่องเคียง", "เครื่องดื่ม", "ของทานเล่น"] | None = None,
           search_type: Literal["standard", "simple"] = "standard"):
    question = clean_question(q)
    engine, _ = catalog()
    hits = find_documents(engine, question, category, top_k, meal_type, search_type)
    return {"results": [
        {**document_card(engine, engine.documents_by_key[key]), "retrieval": origin}
        for key, origin in hits
    ]}


@app.get("/api/recipes/{identifier}/source", response_class=PlainTextResponse)
def recipe_source(identifier: str):
    _, docs = catalog()
    doc = docs.get(identifier)
    if not doc:
        raise HTTPException(404, messages.RECIPE_NOT_FOUND)
    return f"{doc['title']}\n{doc['path']}\n\n{doc['body'].strip()}\n"


# Conversation context and source selection

def recipe_sources(request, docs, text, engine=None):
    ids = request.previous_recipe_ids or request.context.last_recipe_ids
    previous = [
        docs[key] for key in dict.fromkeys(ids)
        if key in docs and matches_meal_type(docs[key], request.meal_type)
    ]
    position = conversation.reference_number(text)
    if position:
        return [previous[position - 1]] if position <= len(previous) else []
    if engine:
        named = matching_recipe_titles(engine, text, request.category, request.meal_type)
        if named:
            return named
    if request.recipe_id in docs and matches_meal_type(docs[request.recipe_id], request.meal_type):
        return [docs[request.recipe_id]]
    return previous if len(previous) == 1 else []


def adaptation(document, description):
    return {"id": recipe_id(document), "recipe_name": document["title"], "description": description}


def remembered_reply(context, answer, *, kind="clarify", model=None, pending=None, choices=(),
                     citations=(), adaptations=(), alternatives=()):
    answer = re.sub(r"\[S\d+\]", "", answer).strip()
    shown = list(dict.fromkeys([*context.shown, *(row["id"] for row in citations),
                                *(row["id"] for row in adaptations), *(row["id"] for row in alternatives)]))
    latest = [row["id"] for row in citations] or [row["id"] for row in adaptations]
    update = {"shown": shown[-30:], "last_recipe_ids": latest or context.last_recipe_ids}
    if pending != "recipe":
        update["detail_question"] = ""
    return {
        "kind": kind, "answer": answer, "model": model, "pending": pending, "choices": list(choices),
        "citations": list(citations), "adaptations": list(adaptations), "alternatives": list(alternatives),
        "context": context.model_copy(update=update),
    }


def cards_for(engine, documents):
    return [{"label": f"S{i}", **document_card(engine, document)}
            for i, document in enumerate(documents, 1)]


def recipe_details_text(cards):
    """Render selected source recipes in the existing title/ingredients/method style."""
    recipes = []
    for card in cards:
        sections = [card["recipe_name"]]
        if card["ingredients"]:
            sections.append("วัตถุดิบ\n" + card["ingredients"])
        if card["instructions"]:
            sections.append("วิธีทำ\n" + card["instructions"])
        if len(sections) == 1 and card["intro"]:
            sections.append(card["intro"])
        recipes.append("\n\n".join(sections))
    return "\n\n".join(recipes)


def display_ingredients(text):
    text = re.sub(r"\s*[（(]\s*ไม่ระบุปริมาณ\s*[）)]", "", text)
    return re.sub(r"\s*[;；,]\s*ไม่ระบุปริมาณ", "", text).strip()


def pantry_reply(context, cards, items):
    recipe = cards[0]
    lines = [line.strip().lstrip("- ") for line in recipe["ingredients"].splitlines() if line.strip()]
    unchecked = [line for line in lines if not any(re.search(rules.INGREDIENTS.get(item, re.escape(item)),
                                                              rules.normalize(line)) for item in items)]
    answer = (f"จากของที่บอกว่ามี สูตร{recipe['recipe_name']}ยังมีรายการที่ต้องเช็กครับ\n" + "\n".join(unchecked)
              if unchecked else messages.PANTRY_MATCH_SUMMARY)
    if not lines:
        answer = messages.NO_INGREDIENTS_TO_COMPARE
    return remembered_reply(context, answer, kind="answer", citations=cards)


def answer_with_meal_options(engine, question, search_text, request, context, limit, more):
    options = preferences.meal_options(engine, context.family, search_text, context, request.category)
    if more and context.family:
        options.extend(item for item in preferences.meal_options(
            engine, None, search_text, context, request.category) if item not in options)
    direct, adapted = [], []
    for key, changes in options:
        doc = engine.documents_by_key[key]
        if not matches_meal_type(doc, request.meal_type):
            continue
        if more and recipe_id(doc) in context.shown:
            continue
        if changes:
            if context.allergens:
                continue
            description = "งด " + " และ ".join(changes) + " ที่ใช้ปรุงรสหรือโรยตอนเสิร์ฟ"
            if context.meal == "soft":
                description += " แล้วพักให้อุ่นก่อนกิน"
            adapted.append(adaptation(doc, description))
        else:
            direct.append(doc)
        if len(direct) + len(adapted) == limit:
            break

    if not direct and not adapted:
        answer = messages.NO_ADDITIONAL_RECIPES
        if context.allergens:
            answer += " " + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer, pending="meal",
                                choices=messages.SOFT_MEAL_CHOICES if not context.allergens else [])

    cards = cards_for(engine, direct)
    answer = conversation.direct_answer(question, cards) if cards else messages.ADAPTATION_AVAILABLE
    if context.meal == "soft":
        answer = "ลองทำ" + cards[0]["recipe_name"] + "ดูครับ" if cards else messages.SOFT_MEAL_ADAPTATION
        if messages.CRISPY_PORK_TERM in context.avoid:
            answer += messages.CRISPY_PORK_REMOVAL_NOTE
    if adapted:
        answer += messages.ADAPTATION_ATTACHED
    if context.allergens:
        answer += " " + preferences.ALLERGY_DISCLOSURE
    return remembered_reply(context, answer, kind="answer", citations=cards, adaptations=adapted)


def answer_adaptation(engine, docs, request, context, question, text, search_text, avoid, allergens):
    """Use the selected recipe to handle an ingredient swap request."""
    source = recipe_sources(request, docs, search_text, engine)
    if not source:
        title_keys = [key for title, keys in engine.keys_by_title.items() if len(title) >= 4 and title in text
                      for key in keys]
        if title_keys:
            selected = max(title_keys, key=lambda key: len(engine.documents_by_key[key]["title"]))
            source = [engine.documents_by_key[selected]]
    if source and not context.meal and not context.avoid_spicy:
        suggestion = preferences.substitution(engine, source[0], text, context)
        if suggestion:
            answer = messages.ADAPTATION_SUGGESTION_FOUND
            if allergens:
                answer += " " + preferences.ALLERGY_DISCLOSURE
            return remembered_reply(context, answer, kind="answer", adaptations=[adaptation(source[0], suggestion)])
    if allergens or context.meal or context.avoid_spicy:
        answer = (messages.RECIPE_FOUND_BUT_NOT_ADAPTABLE)
        return remembered_reply(context, answer, pending="recipe")
    if not source:
        return remembered_reply(context, messages.ASK_FOR_RECIPE_TO_ADAPT, pending="recipe")
    if not any(preferences.conflicts(engine, doc, context) for doc in source) and not avoid:
        swap = preferences.requested_swap(text)
        if not swap:
            return remembered_reply(context, messages.ASK_WHICH_INGREDIENT_TO_SWAP,
                                    pending="recipe", citations=cards_for(engine, source[:1]))
        ingredients = rules.normalize(engine.recipe_sections(source[0])[0])
        if rules.normalize(swap[0]) not in ingredients:
            return remembered_reply(context, f"ในส่วนผสมของ {source[0]['title']} ไม่พบ {swap[0]} ครับ "
                                    "หมายถึงวัตถุดิบตัวไหนในสูตรด้านล่าง?",
                                    pending="recipe", citations=cards_for(engine, source[:1]))
        try:
            suggestion = answer_from_recipes(question, source[:1], TyphoonChat.from_env(), swap=swap)
        except MissingRecipeCitation:
            return remembered_reply(context, messages.ASK_FOR_SWAP_DETAILS, pending="recipe")
        except ChatError:
            return remembered_reply(context, messages.NO_SUPPORTED_SWAP,
                                    pending="goal", citations=cards_for(engine, source[:1]))
        if suggestion["sources"]:
            return remembered_reply(context, messages.ADAPTATION_SUGGESTION_INTRO, kind="answer",
                                    model=suggestion["model"],
                                    adaptations=[adaptation(source[0], suggestion["text"])])

    return None


def conversational_reply(request, context, question, provider, decision=None):
    """Resolve intent with history, then ground recipe answers in retrieved documents."""
    decision = decision or plan_conversation(question, request.history, provider)
    if decision["route"] == "general":
        return remembered_reply(context, decision["answer"][:2000], model=decision["model"], kind="answer")

    engine, docs = catalog()
    query = (question if request.history and decision.get("context_mode") == "new"
             else decision["query"])
    current_pantry = conversation.pantry_items(question)
    if (context.available_ingredients and not current_pantry
            and decision.get("context_mode") != "new"
            and (decision.get("exclude_previous")
                 or preferences.MORE.fullmatch(conversation.chat_search_text(question)))):
        query = f"มี {' กับ '.join(context.available_ingredients)} ทำอะไรได้บ้าง"
    if request.history and decision.get("context_mode") != "new":
        previous_health_request = next(
            (turn.question for turn in reversed(request.history)
             if is_broad_health_recipe_request(turn.question)),
            None,
        )
        if previous_health_request and not conversation.HEALTH_CONTEXT.search(query):
            query = f"{previous_health_request} {query}"
    search_new = decision["route"] == "search"
    if decision["route"] == "followup":
        sources = recipe_sources(request, docs, question, engine)
        if not sources:
            ids = request.previous_recipe_ids or context.last_recipe_ids
            sources = [
                docs[key] for key in dict.fromkeys(ids)
                if key in docs and matches_meal_type(docs[key], request.meal_type)
            ]
        if not sources and not conversation.is_recipe_reference(question):
            # A first-turn question can contain a recipe even when the model
            # called it a follow-up. Keep the original text so ingredients and
            # constraints are not lost in an incomplete rewrite.
            search_new = True
            query = decision["query"] if request.history else question
        if decision["needs_adaptation"] and not context.allergens:
            for document in sources:
                suggestion = preferences.substitution(engine, document, question, context)
                if suggestion:
                    return remembered_reply(context, suggestion, kind="answer",
                                            citations=cards_for(engine, [document]))
    if search_new:
        if not request.history and not context.topic and decision.get("search_type", "standard") == "standard":
            # The user's first message is the most complete source of constraints.
            query = question
        more = decision["exclude_previous"] or bool(
            preferences.MORE.fullmatch(conversation.chat_search_text(question))
        )
        # Retrieve a wider pool, then apply the user's constraints before the
        # 20-candidate limit. A conflicting early hit should not hide a valid one.
        search_options = {}
        simpler_than = None
        inferred_meal_type = None
        previous_ids = request.previous_recipe_ids or context.last_recipe_ids
        previous_types = {recipe_meal_type(docs[key]) for key in previous_ids if key in docs}
        if more and decision.get("retain_type") and not request.meal_type:
            same_known_type = (
                previous_ids
                and all(key in docs for key in previous_ids)
                and None not in previous_types
                and len(previous_types) == 1
            )
            if same_known_type:
                inferred_meal_type = previous_types.pop()
        wants_simpler_alternative = (
            more and decision.get("search_type") == "simple"
            and decision.get("context_mode") != "new" and decision.get("retain_type")
            and bool(previous_ids)
            and not (request.meal_type and previous_types and request.meal_type not in previous_types)
        )
        if wants_simpler_alternative:
            previous_docs = [docs[key] for key in previous_ids if key in docs]
            previous_complexities = [recipe_complexity(engine, doc) for doc in previous_docs]
            known_complexities = [value for value in previous_complexities if value]
            if not known_complexities:
                return remembered_reply(
                    context,
                    messages.PREVIOUS_RECIPE_NOT_COMPARABLE,
                )
            simpler_than = tuple(min(value[index] for value in known_complexities) for index in range(3))
            search_options["simpler_than"] = simpler_than
        effective_meal_type = request.meal_type or inferred_meal_type
        if effective_meal_type:
            search_options["meal_type"] = effective_meal_type
        if decision.get("search_type") == "simple":
            search_options["search_type"] = "simple"
        hits = find_documents(engine, query, request.category, 100, **search_options)
        sources = [engine.documents_by_key[key] for key, _ in hits]
        if more:
            sources = [doc for doc in sources if recipe_id(doc) not in context.shown]
        if wants_simpler_alternative and simpler_than and not sources:
            return remembered_reply(
                context,
                messages.NO_SIMPLER_RECIPE_FOUND
            )
        context = context.model_copy(update={"topic": query})

    source_meal_type = effective_meal_type if search_new else request.meal_type
    sources = [
        doc for doc in sources
        if matches_meal_type(doc, source_meal_type)
        and not preferences.conflicts(engine, doc, context)
        and (not request.category or doc["category"] == request.category)
    ][:20]
    if search_new:
        limit = conversation.TIME_LIMIT.search(query)
        if limit:
            sources = [doc for doc in sources if conversation.fits_time(doc["body"], limit)]
            if not sources:
                return remembered_reply(context, messages.NO_VERIFIED_TIME_MATCH,
                                        pending="relax_time")
    named_recipe = mentions_catalog_recipe(engine, question) if decision["needs_nutrition"] else None
    named_sources = [doc for doc in sources if named_recipe and rules.normalize_title(doc["title"]) == named_recipe]
    if named_recipe and not named_sources:
        named_sources = [
            engine.documents_by_key[key] for key in engine.keys_by_title.get(named_recipe, ())
            if key in engine.documents_by_key
            and matches_meal_type(engine.documents_by_key[key], source_meal_type)
            and not preferences.conflicts(engine, engine.documents_by_key[key], context)
            and (not request.category or engine.documents_by_key[key]["category"] == request.category)
        ]
    if named_sources:
        sources = named_sources
    factual_detail = (conversation.ASK_METHOD.search(question) or conversation.ASK_INGREDIENTS.search(question))
    if (not search_new and len(sources) == 1 and factual_detail and not decision["needs_adaptation"]
            and not conversation.SYNTHESIS.search(question) and not context.available_ingredients):
        cards = cards_for(engine, sources)
        cards[0]["ingredients"] = display_ingredients(cards[0]["ingredients"])
        answer = conversation.direct_answer(question, cards)
        if context.allergens:
            answer += "\n\n" + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer[:2000], kind="answer", citations=cards)
    constraints = []
    if context.avoid:
        constraints.append(AVOIDED_INGREDIENTS_LABEL + ", ".join(context.avoid))
    if context.allergens:
        constraints.append(ALLERGENS_LABEL + ", ".join(context.allergens))
    if context.avoid_spicy:
        constraints.append(AVOID_SPICY_CONTEXT)
    prompt = recipe_question_with_constraints(question, constraints)
    recommendation_count = None
    detail_request = any(pattern.search(question) for pattern in (
        conversation.ASK_METHOD, conversation.ASK_INGREDIENTS,
        conversation.ASK_TIME, conversation.ASK_SERVINGS, conversation.ASK_AMOUNT,
    ))
    if search_new and not detail_request:
        _, requested_count = conversation.lookup_topic(question)
        recommendation_count = min(requested_count or 1, 5)
    if search_new and more and decision.get("search_type") == "simple" and decision.get("context_mode") != "new":
        previous_ids = request.previous_recipe_ids or context.last_recipe_ids
        previous = [docs[key] for key in dict.fromkeys(previous_ids) if key in docs][:2]
        prompt = add_previous_recipes_for_comparison(prompt, previous)
    try:
        answer = conversational_recipe_answer(
            prompt,
            request.history,
            sources[:response_source_limit(question)],
            provider,
            adaptation=decision["needs_adaptation"],
            require_evidence=search_new,
            require_source=bool(named_sources),
            health_sensitive=bool(
                conversation.HEALTH_CONTEXT.search(question)
                or context.meal in {"medical", "swallowing"}
                or any(conversation.HEALTH_CONTEXT.search(turn.question)
                       for turn in request.history[-6:])
            ),
            allergy_sensitive=bool(context.allergens),
            allergen_patterns=[
                preferences.ALLERGENS[name]
                for name in context.allergens
                if name in preferences.ALLERGENS
            ],
            source_only=(decision.get("source_only", False) or recommendation_count is not None)
            and not context.available_ingredients,
            recommendation_count=recommendation_count,
            available_ingredients=context.available_ingredients,
        )
    except ChatError as error:
        if (not sources or not search_new or decision.get("needs_nutrition")
                or decision.get("needs_adaptation")):
            raise
        logger.warning("Grounded answer generation failed; using retrieved titles only: %s", error)
        if recommendation_count is not None:
            if context.available_ingredients:
                cards = []
                text = messages.NO_EVIDENCE_FOR_REQUEST
            else:
                cards = cards_for(engine, sources[:1])
                text = messages.RECOMMENDATION_FALLBACK + "\n\n" + recipe_details_text(cards)
        else:
            cards = cards_for(engine, sources[:response_source_limit(question)])
            text = messages.RECIPE_EVIDENCE_LIST_TITLE + "\n" + "\n".join(
                f"- {card['recipe_name']}" for card in cards
            )
        if context.allergens:
            text += "\n\n" + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, text, kind="answer", citations=cards)
    cards = [{"label": label, **document_card(engine, doc)} for label, doc in answer["sources"]]
    if search_new and not cards:
        text = messages.NO_EVIDENCE_FOR_REQUEST
    elif not search_new and not sources:
        text = messages.RECIPE_NAME_NEEDED
    elif recommendation_count is not None:
        text = answer["text"] if context.available_ingredients else recipe_details_text(cards)
    elif decision.get("source_only") and not context.available_ingredients:
        text = "\n\n".join(
            card["intro"] if card["intro"].startswith(card["recipe_name"])
            else card["recipe_name"] + ("\n" + card["intro"] if card["intro"] else "")
            for card in cards
        )
    else:
        text = answer["text"]
    if context.allergens and cards and preferences.ALLERGY_DISCLOSURE not in text:
        text += "\n\n" + preferences.ALLERGY_DISCLOSURE
    return remembered_reply(context, text[:2000], kind="answer", model=answer["model"], citations=cards)


@app.post("/api/chat")
def chat(request: ChatInput):
    # Prepare the message before routing or searching.
    turn = prepare_chat_turn(request)
    request = turn.request
    question = turn.question
    text = turn.text
    search_text = turn.search_text
    prior = turn.prior
    context = turn.context
    avoid = turn.avoid
    allergens = turn.allergens
    unknown = turn.unknown_allergy
    avoid_spicy = turn.avoid_spicy
    more = turn.more
    reference = turn.reference
    family = turn.family
    new_constraint = turn.new_constraint
    # Resolve health constraints and clarifying questions before searching.
    if preferences.EMERGENCY.search(text):
        return remembered_reply(context.model_copy(update={"meal": "swallowing"}),
                                messages.EMERGENCY_GUIDANCE)
    # A direct request for one named recipe's source detail needs no model call.
    if (not unknown and not prior.meal and not prior.family
            and not (avoid or allergens or avoid_spicy)
            and not conversation.SYNTHESIS.search(question)
            and (conversation.ASK_METHOD.search(question) or conversation.ASK_INGREDIENTS.search(question))):
        engine, _ = catalog()
        named = matching_recipe_titles(engine, question, request.category, request.meal_type)
        if len(named) == 1:
            cards = cards_for(engine, named)
            answer = conversation.direct_answer(question, cards)
            return remembered_reply(context, answer[:2000], kind="answer", citations=cards)
    try:
        provider = TyphoonChat.from_env()
    except ChatError:
        provider = None
    decision = first_turn_recipe_search(turn) if provider else None
    if provider:
        try:
            decision = decision or plan_conversation(question, request.history, provider)
        except ChatError as error:
            logger.warning("Conversation routing failed: %s", error)
            decision = (named_recipe_nutrition_search(question) or health_recipe_search(turn)
                        or health_recipe_followup_search(turn))
            if decision is None:
                return remembered_reply(context, messages.CHAT_REPLY_FAILED,
                                        kind="answer")
        health_override = health_recipe_followup_search(turn) or health_recipe_search(turn)
        if health_override:
            decision = {**health_override, "model": decision.get("model")}
        # An exact title in the recipe catalog is stronger evidence than a
        # general nutrition route: evaluate the named recipe from its source.
        if decision["route"] == "general":
            decision = named_recipe_nutrition_search(question, decision) or decision
        # A general route bypasses retrieval, so check ambiguous food requests
        # once more before answering without evidence.
        if decision["route"] == "general":
            decision = health_recipe_search(turn) or decision
            if decision["route"] == "general":
                try:
                    review = review_general_route(question, request.history, provider)
                except ChatError as error:
                    logger.warning("Conversation route review failed: %s", error)
                    return remembered_reply(context, messages.CHAT_REPLY_FAILED,
                                            kind="answer")
                if review["route"] == "search":
                    reference = conversation.is_recipe_reference(search_text)
                    decision = {**decision, "route": "followup" if reference else "search",
                                "query": review.get("query", question), "needs_adaptation": False,
                                "needs_nutrition": review.get("needs_nutrition", False),
                                "exclude_previous": review.get("exclude_previous", False),
                                "search_type": review.get("search_type", "standard"),
                                "context_mode": decision.get("context_mode", review.get("context_mode", "continue"))}
                else:
                    decision = {**decision, "answer": review["answer"],
                                "model": review.get("model") or decision["model"]}
        current_health_request = (conversation.SWALLOWING.search(conversation.NEGATED_SWALLOWING.sub("", text))
                                  or conversation.MEDICAL_LIMIT.search(text))
        if decision.get("context_mode") == "new" and request.history:
            current_pantry = conversation.pantry_items(question)
            prior = preferences.ChatContext(
                allergens=prior.allergens,
                unknown_allergy=prior.unknown_allergy,
                available_ingredients=current_pantry[:18],
            )
            search_text, avoid, allergens, unknown = preferences.food_terms(text, prior)
            avoid_spicy = bool(conversation.AVOID_SPICY.search(search_text))
            search_text = conversation.AVOID_SPICY.sub(" ", search_text).strip()
            context = prior.model_copy(update={"avoid": avoid[:18], "avoid_spicy": avoid_spicy,
                                               "allergens": allergens[:18], "unknown_allergy": unknown})
        if decision["route"] == "general" and not current_health_request:
            return remembered_reply(context, decision["answer"][:2000], model=decision["model"], kind="answer")
    if prior.meal == "swallowing" and not conversation.NEGATED_SWALLOWING.search(text):
        return remembered_reply(context, messages.SWALLOWING_GUIDANCE)
    if conversation.SWALLOWING.search(conversation.NEGATED_SWALLOWING.sub("", text)):
        context = context.model_copy(update={"meal": "swallowing"})
    elif conversation.MEDICAL_LIMIT.search(text):
        context = context.model_copy(update={"meal": "medical"})
    elif preferences.SOFT.search(search_text):
        context = context.model_copy(update={"meal": "soft", "family": family})
    elif conversation.MILD_REQUEST.search(search_text) or conversation.HEALTH_CONTEXT.search(search_text):
        context = context.model_copy(update={"meal": prior.meal or "mild", "family": family})
    elif decision and decision.get("preserve_health_context"):
        context = context.model_copy(update={"meal": prior.meal, "family": family})
    elif prior.meal and family:
        context = context.model_copy(update={"family": family})
    elif not (more or reference or new_constraint):
        context = context.model_copy(update={"meal": None, "family": None})

    if unknown:
        return remembered_reply(context, messages.ASK_FOR_ALLERGEN,
                                pending="meal")
    if context.meal == "swallowing":
        return remembered_reply(context, messages.SWALLOWING_GUIDANCE)
    if context.meal == "medical":
        return remembered_reply(context, messages.ASK_FOR_MEDICAL_DIET_LIMITS,
                                pending="meal")
    if (context.meal or allergens) and preferences.UNPARSED_EXCLUSION.search(search_text):
        return remembered_reply(context, messages.ASK_FOR_EXCLUDED_INGREDIENTS,
                                pending="meal")

    # With a configured provider, use conversation history for intent and answers.
    # Recipe candidates still come from the same guarded hybrid retrieval path.
    if provider:
        try:
            return conversational_reply(request, context, question, provider, decision)
        except ChatError as error:
            logger.warning("Conversation failed validation: %s", error)
            return remembered_reply(context, messages.CHAT_REPLY_FAILED,
                                    kind="answer")

    if text.startswith("ขอบคุณ"):
        return remembered_reply(prior, messages.GREETINGS_ACKNOWLEDGEMENT, kind="answer")
    if conversation.CAPABILITIES.fullmatch(text):
        return remembered_reply(prior, messages.HELP_INTRO, kind="answer", pending=request.pending)
    continuing_recipe = bool(
        request.recipe_id
        or request.pending in {"recipe", "pantry"}
        or (prior.last_recipe_ids and (reference or more or new_constraint
                                       or conversation.REFINEMENT.match(text)))
    )
    parsed_food_intent = rules.interpret(search_text)
    named_recipe_comparison = False
    if conversation.COMPARE.fullmatch(conversation.tidy(search_text)) and conversation.SYNTHESIS.search(search_text):
        comparison_engine, _ = catalog()
        named_recipe_comparison = bool(conversation.explicit_comparison(comparison_engine, search_text))
    needs_recipe_flow = bool(
        RECIPE_REQUEST.search(text)
        or named_recipe_comparison
        or parsed_food_intent.kinds
        or parsed_food_intent.methods
        or (parsed_food_intent.ingredients and (avoid or allergens or avoid_spicy or context.meal))
        or avoid or allergens or avoid_spicy
    )
    if not needs_recipe_flow and not continuing_recipe:
        try:
            provider = TyphoonChat.from_env()
        except ChatError:
            provider = None
        direct_recipe_detail = (conversation.is_recipe_reference(text)
                                or conversation.ASK_INGREDIENTS.search(text)
                                or conversation.ASK_METHOD.search(text))
        if provider is None and not direct_recipe_detail:
            return remembered_reply(context, messages.CHAT_NOT_CONFIGURED,
                                    kind="clarify")
        if provider:
            try:
                general = route_or_answer_general(question, request.history, provider)
            except ChatError:
                return remembered_reply(context, messages.GENERAL_CHAT_FAILED,
                                        kind="answer")
            if general is not None:
                reset_topic = context.model_copy(update={
                    "topic": "", "shown": [], "last_recipe_ids": [], "detail_question": "",
                })
                return remembered_reply(reset_topic, general["text"], model=general["model"], kind="answer")
    if more and not (prior.topic or context.meal):
        return remembered_reply(context, messages.ASK_FOR_DIFFERENT_INGREDIENTS,
                                pending="goal")
    if context.meal == "mild" and not (family or conversation.MILD_REQUEST.search(search_text)
                                        or more or new_constraint):
        return remembered_reply(context, messages.ASK_FOR_FOOD_STYLE,
                                pending="meal", choices=messages.MILD_MEAL_CHOICES)
    only_constraint = re.fullmatch(r"(?:ขอแบบ|เอาแบบ|แล้ว|ด้วย|นะ|ได้|ไหม|มั้ย|ล่ะ|\s)*", search_text)
    refining = bool(prior.topic and (conversation.REFINEMENT.match(text) or (new_constraint and only_constraint)))
    if not refining and (not search_text or conversation.GENERIC_REQUEST.fullmatch(search_text)
                         or search_text in {"สวัสดี", "หวัดดี", "hello", "hi"}):
        if not context.meal:
            return remembered_reply(context, messages.ASK_WHAT_TO_COOK,
                                    pending="goal")

    # Resolve named recipes and follow-up references from the catalog.
    engine, docs = catalog()
    named_detail = re.fullmatch(r"(.+?)(?:ต้อง)?(?:ใช้|เตรียม|มีส่วนผสม)อะไรบ้าง", search_text)
    if named_detail and engine.keys_by_title.get(conversation.lookup_topic(named_detail[1])[0]):
        search_text = named_detail[1]
        reference = False
    comparison = conversation.explicit_comparison(engine, search_text)
    comparing_previous = False
    if (
        not comparison
        and conversation.COMPARE_PREVIOUS.search(search_text)
        and not conversation.COMPARE.fullmatch(search_text)
    ):
        previous = [docs[key] for key in (request.previous_recipe_ids or prior.last_recipe_ids) if key in docs]
        if len(previous) != 2:
            return remembered_reply(context, messages.ASK_WHICH_RECIPES_TO_COMPARE, pending="recipe")
        comparison = previous
        comparing_previous = True
        reference = False
    if request.pending == "recipe" and prior.detail_question:
        position = re.fullmatch(r"(?:ที่)?\s*" + conversation.COUNT, search_text)
        if position:
            search_text = "สูตรที่" + position["count"]
        selected = conversation.reference_number(search_text)
        named = engine.keys_by_title.get(conversation.lookup_topic(search_text)[0], ())
        if selected or named:
            question = prior.detail_question
            if named:
                request = request.model_copy(update={"recipe_id": recipe_id(engine.documents_by_key[named[0]])})
            reference = True
    if request.pending == "pantry" and not (new_constraint or reference or more or context.meal):
        selected = recipe_sources(request, docs, text, engine)
        if selected and not preferences.conflicts(engine, selected[0], context):
            items = conversation.pantry_items(text) or [term.strip() for term in re.split(
                r"กับ|และ|[,、]|\s+", text.removeprefix("มี")) if term.strip()]
            if items and not any(word in text for word in ("ขอสูตร", "วิธีทำ", "อยาก", "เปลี่ยนเรื่อง")):
                return pantry_reply(context, cards_for(engine, selected[:1]), items)
    query = prior.topic if more else search_text
    if refining and not reference:
        query = prior.topic if only_constraint else (prior.topic + " " + search_text).strip()
        if len(query) > 500:
            return remembered_reply(context, messages.ASK_FOR_INGREDIENTS, pending="goal")
    focused = parse_focused_request(query)
    count = 1 if more else (focused.count if focused else conversation.lookup_topic(query)[1]) or 1
    if not (more or reference or comparing_previous):
        context = context.model_copy(update={"shown": [], "last_recipe_ids": [], "topic": query})
    elif not context.topic and query:
        context = context.model_copy(update={"topic": query})

    search_for_adaptation = re.sub(r"แทน(?:การ|เอาไป|ที่จะ|ไป)", "", search_text)
    wants_adaptation = any(term in search_for_adaptation for term in ("แทน", "ปรับสูตร", "ดัดแปลง", "เปลี่ยนส่วนผสม"))
    if wants_adaptation:
        reply = answer_adaptation(
            engine, docs, request, context, question, text, search_text, avoid, allergens
        )
        if reply is not None:
            return reply

    if context.meal:
        if reference:
            eligible = {key for key, changes in preferences.meal_options(engine, None, "", context,
                                                                         request.category) if not changes}
            selected = [doc for doc in recipe_sources(request, docs, search_text, engine)
                        if doc["recipe_key"] in eligible]
            if selected:
                cards = cards_for(engine, selected)
                answer = conversation.direct_answer(question, cards)
                if allergens:
                    answer += " " + preferences.ALLERGY_DISCLOSURE
                return remembered_reply(context, answer, kind="answer", citations=cards)
        meal_query = prior.topic if more else search_text
        return answer_with_meal_options(engine, question, meal_query, request, context, count, more)

    if reference:
        sources = recipe_sources(request, docs, search_text, engine)
        if not sources:
            previous = [docs[key] for key in (request.previous_recipe_ids or prior.last_recipe_ids) if key in docs]
            context = context.model_copy(update={"detail_question": question})
            return remembered_reply(context, messages.ASK_WHICH_RECIPE,
                                    pending="recipe", choices=[f"ขอวิธีทำ{doc['title']}" for doc in previous])
    else:
        sources = comparison
        if sources:
            count = len(sources)
        if not sources:
            if not query:
                return remembered_reply(context, messages.ASK_FOR_RECIPE_STYLE,
                                        pending="goal")
            hits = (find_documents(engine, query, request.category, 20, meal_type=request.meal_type)
                    if request.meal_type else find_documents(engine, query, request.category, 20))
            sources = [engine.documents_by_key[key] for key, _ in hits]
            limit = conversation.TIME_LIMIT.search(query)
            if limit:
                sources = [doc for doc in sources if conversation.fits_time(doc["body"], limit)]
                if not sources:
                    return remembered_reply(context, messages.NO_VERIFIED_TIME_MATCH,
                                            pending="relax_time")
            terms = conversation.pantry_items(query)
            if terms:
                sources = [
                    doc for doc in sources
                    if conversation.uses_items(
                        engine.sections_by_key[doc["recipe_key"]][0], terms
                    )
                ]
    blocked_sources = [doc for doc in sources if preferences.conflicts(engine, doc, context)]
    sources = [
        doc for doc in sources
        if doc not in blocked_sources
        and matches_meal_type(doc, request.meal_type)
        and (not request.category or doc["category"] == request.category)
        and (not more or recipe_id(doc) not in prior.shown)
    ]
    sources = sources[:count]
    if not sources:
        answer = messages.NO_MATCHING_RECIPE
        if more:
            answer = messages.NO_MORE_MATCHING_RECIPES
        items = conversation.pantry_items(query)
        if len(items) > 1:
            answer = f"ยังไม่พบสูตรที่ใช้{'กับ'.join(items)}ด้วยกันครับ อยากให้ผมหาสูตรที่ใช้ตัวไหนก่อน?"
        if blocked_sources:
            answer = messages.RECIPE_CONFLICTS_WITH_LIMITS
        if allergens:
            answer += " " + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer, pending="goal")

    if comparison:
        if len(sources) != 2:
            return remembered_reply(
                context,
                messages.SELECTED_RECIPES_CONFLICT,
                pending="recipe",
            )
        cards = cards_for(engine, sources)
        try:
            provider = TyphoonChat.from_env()
        except ChatError:
            provider = None
        answer, model = compare_cards(question, cards, provider)
        if allergens:
            answer += "\n" + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer, model=model, kind="answer", citations=cards)
    if conversation.ASK_MISSING.search(text) and len(sources) == 1:
        cards = cards_for(engine, sources)
        items = conversation.pantry_items(prior.topic)
        if not items:
            return remembered_reply(context, messages.ASK_FOR_PANTRY,
                                    pending="pantry", citations=cards)
        return pantry_reply(context, cards, items)
    if conversation.ASK_WHY.fullmatch(text) and len(sources) == 1:
        cards = cards_for(engine, sources)
        doc = sources[0]
        terms = conversation.pantry_items(prior.topic)
        ingredients = engine.sections_by_key[doc["recipe_key"]][0]
        matches = [item for item in terms if conversation.uses_items(ingredients, [item])]
        if matches:
            reason = f"เพราะสูตร{doc['title']}ใช้{'กับ'.join(matches)}ที่คุณบอกว่ามีครับ"
        else:
            reason = f"ผมเลือก{doc['title']}จากคำขอก่อนหน้าครับ " + cards[0]["intro"]
        return remembered_reply(context, reason, kind="answer", citations=cards)
    if not conversation.SYNTHESIS.search(search_for_adaptation) or allergens or avoid or context.avoid_spicy:
        cards = cards_for(engine, sources)
        answer = conversation.direct_answer(question, cards)
        if focused and focused.count and len(cards) < focused.count:
            answer += f" พบสูตรที่ตรงครบ {len(cards)} สูตรครับ"
        if allergens:
            answer += " " + preferences.ALLERGY_DISCLOSURE
        # For an ordinary recommendation, let the configured model explain the
        # selected recipes using their actual text. Direct factual lookups and
        # restricted diets keep their source-based handling above.
        detail_request = any(pattern.search(question) for pattern in (
            conversation.ASK_METHOD, conversation.ASK_INGREDIENTS,
            conversation.ASK_TIME, conversation.ASK_SERVINGS, conversation.ASK_AMOUNT,
        ))
        if not reference and not detail_request and not (allergens or avoid or context.avoid_spicy):
            try:
                grounded = answer_from_recipes(question, sources, TyphoonChat.from_env(), recommendation=True)
                return remembered_reply(context, grounded["text"], model=grounded["model"],
                                        kind="answer", citations=cards)
            except ChatError:
                pass
        return remembered_reply(context, answer, kind="answer", citations=cards)
    try:
        prompt = recipe_followup_question(prior.topic, question) if reference else question
        answer = answer_from_recipes(prompt, sources, TyphoonChat.from_env())
    except MissingRecipeCitation:
        return remembered_reply(context, messages.ASK_FOR_SUPPORTED_RECIPE_DETAIL,
                                pending="recipe", choices=[f"ขอวิธีทำ{doc['title']}" for doc in sources[:3]])
    except ChatError:
        cards = cards_for(engine, sources)
        return remembered_reply(context, messages.ASK_FOR_RECIPE_DETAIL,
                                pending="recipe", citations=cards)
    return remembered_reply(context, answer["text"], kind="answer", model=answer["model"],
                            citations=[{"label": label, **document_card(engine, doc)}
                                       for label, doc in answer["sources"]])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
