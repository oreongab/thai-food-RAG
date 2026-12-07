"""Serve the recipe frontend, retrieval endpoints, and grounded chat."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..chat import conversation, orchestrator, preferences
from ..chat.orchestrator import (
    answer_adaptation,
    answer_with_meal_options,
    conversational_reply,
    display_ingredients,
    first_turn_recipe_search,
    health_recipe_followup_search,
    health_recipe_search,
    mentions_catalog_recipe,
    named_recipe_nutrition_search,
    prepare_chat_turn,
    recipe_sources,
    remembered_reply,
)
from ..llm.grounded_chat import (
    TyphoonChat,
    answer_from_recipes,
    compare_cards,
    conversational_recipe_answer,
    plan_conversation,
    review_general_route,
)
from ..search import constraints as rules
from ..search import hybrid
from ..search.sections import HEADING, recipe_meal_type
from . import messages

ROOT = Path(__file__).resolve().parents[4]
FRONTEND = ROOT / "frontend" / "src"
load_dotenv(ROOT / ".env", override=False)
SEARCH_LOCK = Lock()
logger = logging.getLogger("uvicorn.error")
HYBRID_METHOD = "guarded_qdrant_hybrid"


def web_retrieval_mode() -> str:
    mode = os.getenv("RETRIEVAL_WEB_MODE", "guarded_hybrid").strip().lower()
    if mode not in {"guarded_hybrid", "lexical"}:
        raise ValueError("RETRIEVAL_WEB_MODE ต้องเป็น guarded_hybrid หรือ lexical")
    return mode


def guarded_hybrid(engine, question: str, *, category=None, query_vector=None, simple=False, local=False):
    """Run true rank-1 RRF hybrid search across lexical and dense results."""
    return hybrid.hybrid_search(
        engine,
        question,
        category=category,
        query_vector=query_vector,
        simple=simple,
        local=local,
    )


def warm_retrieval() -> None:
    """Prepare retrieval before the web server accepts its first request."""
    started = time.perf_counter()
    engine, _ = catalog()
    if web_retrieval_mode() == "guarded_hybrid":
        engine.load_bm25f_index()
        engine.encode_query("อาหาร")
        engine.get_qdrant()
    logger.info("chat_timing stage=retrieval_startup duration_ms=%.0f", (time.perf_counter() - started) * 1000)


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


def recipe_id(document: dict) -> str:
    return hashlib.sha256(document["recipe_key"].encode("utf-8")).hexdigest()


def document_card(engine, document: dict) -> dict:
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
        "id": recipe_id(document),
        "recipe_key": document["recipe_key"],
        "recipe_name": document["title"],
        "category": document["category"],
        "meal_type": recipe_meal_type(document),
        "intro": intro,
        "ingredients": ingredients.strip(),
        "instructions": methods.strip(),
        "source": document["path"],
        "source_url": f"/api/recipes/{recipe_id(document)}/source",
    }


def matches_meal_type(document: dict, meal_type: str | None) -> bool:
    return meal_type is None or recipe_meal_type(document) == meal_type


def response_source_limit(question: str) -> int:
    """Give the model several candidates to compare, even when one answer is requested."""
    _, requested = conversation.lookup_topic(question)
    return min(max(requested or 1, 3), 5)


def matching_recipe_titles(engine, question: str, category=None, meal_type=None) -> list[dict]:
    """Find whole titles, including a title with an omitted cooking verb."""
    topic, _ = conversation.lookup_topic(question)
    if len(topic.replace(" ", "")) < 4:
        return []
    keys = list(engine.keys_by_title.get(topic, ()))
    if not keys:
        for method in ("ผัด", "ต้ม", "ทอด", "ย่าง", "นึ่ง", "อบ"):
            keys.extend(engine.keys_by_title.get(method + topic, ()))
    return [
        engine.documents_by_key[key]
        for key in keys
        if key in engine.documents_by_key
        and (not category or engine.documents_by_key[key]["category"] == category)
        and matches_meal_type(engine.documents_by_key[key], meal_type)
    ]


@lru_cache(maxsize=1)
def load_catalog():
    started = time.perf_counter()
    from ..search import engine as retrieval_engine

    docs = {recipe_id(doc): doc for doc in retrieval_engine.documents}
    logger.info("chat_timing stage=catalog_load duration_ms=%.0f", (time.perf_counter() - started) * 1000)
    return retrieval_engine, docs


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
                return tuple(
                    (key, HYBRID_METHOD)
                    for key in guarded_hybrid(
                        engine, question, category=category, simple=search_type == "simple"
                    )
                )
            ranks = engine.retrieve_recipes(question, local=local, category=category)
            results = [(hit["recipe_key"], hit.get("origin") or engine.SEARCH_METHOD) for hit in ranks]
            if hybrid.is_broad_health_recipe_request(question):
                candidates = engine.health_food_lookup(question, 20)
                results = list(
                    dict.fromkeys([*((key, "health_food_evidence") for key in candidates), *results])
                )
            return tuple(results)
        finally:
            engine._category.reset(category_token)
            engine._meal_type.reset(token)


def find_documents(
    engine,
    question: str,
    category: str | None = None,
    top_k: int = 5,
    meal_type: str | None = None,
    search_type: str = "standard",
    simpler_than=None,
):
    try:
        use_local_vectors = engine.dense_backend() == "local"
        results = retrieve_cached(
            engine,
            question,
            category,
            use_local_vectors,
            web_retrieval_mode(),
            meal_type,
            search_type,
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
            structural = hybrid.simple_recipe_candidates(
                engine, category, meal_type, request, simpler_than
            )
            scores: dict[str, float] = {}
            origins: dict[str, str] = {}
            for channel in (results, structural):
                for rank, (key, origin) in enumerate(channel, 1):
                    scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
                    origins.setdefault(key, origin)
            results = tuple(
                (key, origins[key]) for key in sorted(scores, key=lambda key: (-scores[key], key))
            )
        if simpler_than:
            results = tuple(
                (key, origin)
                for key, origin in results
                if key in engine.documents_by_key
                and hybrid.is_structurally_simpler(engine, engine.documents_by_key[key], simpler_than)
            )
        results = tuple(
            (key, origin)
            for key, origin in results
            if key in engine.documents_by_key
            and (not category or engine.documents_by_key[key]["category"] == category)
            and matches_meal_type(engine.documents_by_key[key], meal_type)
        )
    except Exception as exc:
        logger.error("Recipe retrieval failed: %s", type(exc).__name__)
        raise HTTPException(503, messages.RECIPE_SEARCH_FAILED) from None
    return results[:top_k]


def clean_question(value: str) -> str:
    question = value.strip()
    if not question:
        raise HTTPException(422, messages.QUESTION_REQUIRED)
    return question


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health():
    engine, docs = catalog()
    mode = web_retrieval_mode()
    return {
        "status": "ok",
        "recipe_count": len(docs),
        "build_id": engine.manifest["build_id"],
        "retrieval_method": HYBRID_METHOD if mode == "guarded_hybrid" else engine.SEARCH_METHOD,
        "retrieval_mode": mode,
        "dense_backend": "qdrant" if mode == "guarded_hybrid" else None,
        "lexical_index": "memory",
        "dense_connection_checked": False,
        "chat_configured": bool(os.getenv("OPENTYPHOON_API_KEY", "").strip()),
    }


@app.get("/api/filters")
def filter_options(category: str | None = Query(None, max_length=100)):
    """Report available meal types from the current recipe catalog."""
    engine, _ = catalog()
    documents = [doc for doc in engine.documents if not category or doc["category"] == category]
    counts = Counter(recipe_meal_type(doc) for doc in documents if recipe_meal_type(doc))
    meal_types = ("อาหารคาว", "ของหวาน", "เครื่องเคียง", "เครื่องดื่ม", "ของทานเล่น")
    return {"total": len(documents), "meal_type_counts": {kind: counts[kind] for kind in meal_types}}


@app.get("/api/search")
def search(
    q: str = Query(min_length=1, max_length=500),
    top_k: int = Query(5, ge=1, le=20),
    category: str | None = Query(None, max_length=100),
    meal_type: Literal["อาหารคาว", "ของหวาน", "เครื่องเคียง", "เครื่องดื่ม", "ของทานเล่น"] | None = None,
    search_type: Literal["standard", "simple"] = "standard",
):
    question = clean_question(q)
    engine, _ = catalog()
    hits = find_documents(engine, question, category, top_k, meal_type, search_type)
    return {
        "results": [
            {**document_card(engine, engine.documents_by_key[key]), "retrieval": origin}
            for key, origin in hits
        ]
    }


@app.get("/api/recipes/{identifier}/source", response_class=PlainTextResponse)
def recipe_source(identifier: str):
    _, docs = catalog()
    doc = docs.get(identifier)
    if not doc:
        raise HTTPException(404, messages.RECIPE_NOT_FOUND)
    return f"{doc['title']}\n{doc['path']}\n\n{doc['body'].strip()}\n"


@app.post("/api/chat")
def chat(request: ChatInput):
    return orchestrator.handle_chat(request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
