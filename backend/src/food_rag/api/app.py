"""Serve the recipe frontend, retrieval endpoints, and grounded chat."""

from functools import lru_cache
from collections import Counter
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

from ..chat import preferences, conversation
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
RECIPE_REQUEST = re.compile(
    r"สูตร|เมนู|ทำอาหาร|ทำกิน|กินอะไร|อยากกิน|อยากทำ|ทำอะไร(?:กิน)?ดี|"
    r"แนะนำอาหาร|แนะนำ.{0,30}(?:กิน|ทำ)|มี.{0,35}(?:ทำอะไร|ทำเมนู)|"
    r"\b(?:recipe|recipes|cook|cooking|meal|what should i eat|what can i cook)\b",
    re.IGNORECASE,
)
NUTRITION_QUESTION = re.compile(
    r"อ้วน|น้ำหนัก|แคลอรี|แคลอรี่|พลังงาน|โภชนาการ|สารอาหาร|โปรตีน|ไขมัน|น้ำตาล|คุมน้ำหนัก|ลดน้ำหนัก",
    re.IGNORECASE,
)


def mentions_catalog_recipe(engine, question):
    """Match an explicitly named recipe against normalized catalog titles."""
    normalized_question = rules.normalize_title(question)
    matching_titles = (
        title for title in engine.keys_by_title
        if len(title.replace(" ", "")) >= 4 and title in normalized_question
    )
    return max(matching_titles, key=len, default=None)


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
    if not base and not simple:
        return []
    intent = engine.constraints.interpret(question)
    category_token = engine._category.set(category)
    try:
        direct = engine.quick_recipe_lookup(question, 100)
        if (not simple and intent.exact_title) or intent.pair_with or (direct and direct[0] == "exact_title"):
            return base
        started = time.perf_counter()
        vector = query_vector if query_vector is not None else engine.encode_query(question)
        logger.info("chat_timing stage=query_embedding duration_ms=%.0f", (time.perf_counter() - started) * 1000)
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

app = FastAPI(title="Thai Food RAG")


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
        raise HTTPException(503, "ดัชนีสูตรยังไม่พร้อม ตรวจผลจาก Notebook 01 และ 02") from None


@lru_cache(maxsize=128)
def retrieve_cached(engine, question, category, local, mode, meal_type=None, search_type="standard"):
    with SEARCH_LOCK:
        token = engine._meal_type.set(meal_type)
        try:
            if mode == "guarded_hybrid":
                return tuple((key, HYBRID_METHOD) for key in guarded_hybrid(
                    engine, question, category=category, simple=search_type == "simple"))
            ranks = engine.retrieve_recipes(question, local=local, category=category)
            return tuple((hit["recipe_key"], hit.get("origin") or engine.SEARCH_METHOD) for hit in ranks)
        finally:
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


def simple_recipe_candidates(engine, category, meal_type, request=None):
    """Rank by source ingredient count, breaking ties using corpus term frequency."""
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
        prevalence = sum(max((math.log1p(frequency[token]) for token in entry), default=0)
                         for entry in terms) / len(items)
        candidates.append((len(items), -prevalence, doc["recipe_key"]))
    candidates.sort()
    return tuple((key, "simple_structure_candidates") for _, _, key in candidates[:100])


def find_documents(engine, question, category=None, top_k=5, meal_type=None, search_type="standard"):
    try:
        use_local_vectors = engine.dense_backend() == "local"
        results = retrieve_cached(engine, question, category, use_local_vectors, web_retrieval_mode(), meal_type, search_type)
        intent = rules.interpret(question)
        if search_type == "simple" and not (intent.ingredients or intent.methods or intent.excluded):
            request = engine.verifier.request_profile(question, intent)
            structural = simple_recipe_candidates(engine, category, meal_type, request)
            scores = {}
            origins = {}
            for channel in (results, structural):
                for rank, (key, origin) in enumerate(channel, 1):
                    scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
                    origins.setdefault(key, origin)
            results = tuple((key, origins[key]) for key in sorted(scores, key=lambda key: (-scores[key], key)))
    except Exception as exc:
        logger.error("Recipe retrieval failed: %s", type(exc).__name__)
        raise HTTPException(503, "ค้นหาสูตรไม่สำเร็จ กรุณาตรวจดัชนีและแคชโมเดล") from None
    return results[:top_k]


def clean_question(value):
    question = value.strip()
    if not question:
        raise HTTPException(422, "กรุณาระบุคำถาม")
    return question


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
        raise HTTPException(404, "ไม่พบสูตรนี้")
    return f"{doc['title']}\n{doc['path']}\n\n{doc['body'].strip()}\n"


# Conversation context and source selection

def recipe_sources(request, docs, text):
    ids = request.previous_recipe_ids or request.context.last_recipe_ids
    previous = [docs[key] for key in dict.fromkeys(ids) if key in docs and matches_meal_type(docs[key], request.meal_type)]
    position = conversation.reference_number(text)
    if position:
        return [previous[position - 1]] if position <= len(previous) else []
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


def display_ingredients(text):
    text = re.sub(r"\s*[（(]\s*ไม่ระบุปริมาณ\s*[）)]", "", text)
    return re.sub(r"\s*[;；,]\s*ไม่ระบุปริมาณ", "", text).strip()


def pantry_reply(context, cards, items):
    recipe = cards[0]
    lines = [line.strip().lstrip("- ") for line in recipe["ingredients"].splitlines() if line.strip()]
    unchecked = [line for line in lines if not any(re.search(rules.INGREDIENTS.get(item, re.escape(item)),
                                                              rules.normalize(line)) for item in items)]
    answer = (f"จากของที่บอกว่ามี สูตร{recipe['recipe_name']}ยังมีรายการที่ต้องเช็กครับ\n" + "\n".join(unchecked)
              if unchecked else "ชื่อวัตถุดิบที่บอกมาตรงกับรายการในสูตรครับ เช็กปริมาณตามสูตรอีกครั้ง")
    if not lines:
        answer = "สูตรนี้ไม่มีรายการส่วนผสมให้เทียบครับ"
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
        answer = "ยังไม่มีสูตรเพิ่มเติมที่ตรวจว่าตรงเงื่อนไขในชุดนี้ครับ อยากลองอาหารประเภทอื่นที่ยังคงข้อจำกัดเดิมไหม?"
        if context.allergens:
            answer += " " + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer, pending="meal",
                                choices=["ขอซุปเนื้อนุ่ม", "ขอโจ๊กรสอ่อน"] if not context.allergens else [])

    cards = cards_for(engine, direct)
    answer = conversation.direct_answer(question, cards) if cards else "มีวิธีดัดแปลงจากสูตรในคลังครับ"
    if context.meal == "soft":
        answer = "ลองทำ" + cards[0]["recipe_name"] + "ดูครับ" if cards else "มีวิธีปรับสูตรให้เนื้อนุ่มครับ"
        if "หมูกรอบ" in context.avoid:
            answer += " ผมตัดหมูกรอบออกแล้ว"
    if adapted:
        answer += " ผมแนบวิธีปรับสูตรไว้ให้ด้วย"
    if context.allergens:
        answer += " " + preferences.ALLERGY_DISCLOSURE
    return remembered_reply(context, answer, kind="answer", citations=cards, adaptations=adapted)


def answer_adaptation(engine, docs, request, context, question, text, search_text, avoid, allergens):
    """Use the selected recipe to handle an ingredient swap request."""
    source = recipe_sources(request, docs, search_text)
    if not source:
        title_keys = [key for title, keys in engine.keys_by_title.items() if len(title) >= 4 and title in text
                      for key in keys]
        if title_keys:
            selected = max(title_keys, key=lambda key: len(engine.documents_by_key[key]["title"]))
            source = [engine.documents_by_key[selected]]
    if source and not context.meal and not context.avoid_spicy:
        suggestion = preferences.substitution(engine, source[0], text, context)
        if suggestion:
            answer = "มีทางดัดแปลงจากสูตรนี้ครับ"
            if allergens:
                answer += " " + preferences.ALLERGY_DISCLOSURE
            return remembered_reply(context, answer, kind="answer", adaptations=[adaptation(source[0], suggestion)])
    if allergens or context.meal or context.avoid_spicy:
        answer = ("ตอนนี้ยังยืนยันของแทนจากสูตรนั้นไม่ได้ครับ บอกชื่อเมนูหรือวัตถุดิบที่จะเปลี่ยนได้ไหม "
                  "ผมจะหาสูตรอื่นที่เข้ากับข้อจำกัดให้ด้วย")
        return remembered_reply(context, answer, pending="recipe")
    if not source:
        return remembered_reply(context, "อยากปรับสูตรไหน และอยากเปลี่ยนวัตถุดิบอะไรครับ?", pending="recipe")
    if not any(preferences.conflicts(engine, doc, context) for doc in source) and not avoid:
        swap = preferences.requested_swap(text)
        if not swap:
            return remembered_reply(context, "อยากใช้วัตถุดิบอะไรแทนตัวไหนในสูตรนี้ครับ?",
                                    pending="recipe", citations=cards_for(engine, source[:1]))
        ingredients = rules.normalize(engine.recipe_sections(source[0])[0])
        if rules.normalize(swap[0]) not in ingredients:
            return remembered_reply(context, f"ในส่วนผสมของ {source[0]['title']} ไม่พบ {swap[0]} ครับ "
                                    "หมายถึงวัตถุดิบตัวไหนในสูตรด้านล่าง?",
                                    pending="recipe", citations=cards_for(engine, source[:1]))
        try:
            suggestion = answer_from_recipes(question, source[:1], TyphoonChat.from_env(), swap=swap)
        except MissingRecipeCitation:
            return remembered_reply(context, "อยากเปลี่ยนวัตถุดิบส่วนไหนของสูตรนี้ครับ?", pending="recipe")
        except ChatError:
            return remembered_reply(context, "ยังยืนยันของแทนจากสูตรนี้ไม่ได้ครับ อยากหาสูตรที่ใช้วัตถุดิบใหม่นี้ไหม?",
                                    pending="goal", citations=cards_for(engine, source[:1]))
        if suggestion["sources"]:
            return remembered_reply(context, "ลองใช้แนวทางปรับสูตรด้านล่างได้ครับ", kind="answer",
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
    search_new = decision["route"] == "search"
    if decision["route"] == "followup":
        sources = recipe_sources(request, docs, question)
        if not sources:
            ids = request.previous_recipe_ids or context.last_recipe_ids
            sources = [docs[key] for key in dict.fromkeys(ids) if key in docs and matches_meal_type(docs[key], request.meal_type)]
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
        more = decision["exclude_previous"] or bool(preferences.MORE.fullmatch(conversation.chat_search_text(question)))
        # Retrieve a wider pool, then apply the user's constraints before the
        # 20-candidate limit. A conflicting early hit should not hide a valid one.
        search_options = {}
        if request.meal_type:
            search_options["meal_type"] = request.meal_type
        if decision.get("search_type") == "simple":
            search_options["search_type"] = "simple"
        hits = find_documents(engine, query, request.category, 100, **search_options)
        sources = [engine.documents_by_key[key] for key, _ in hits]
        if more:
            sources = [doc for doc in sources if recipe_id(doc) not in context.shown]
        context = context.model_copy(update={"topic": query})

    sources = [doc for doc in sources if matches_meal_type(doc, request.meal_type) and not preferences.conflicts(engine, doc, context)
               and (not request.category or doc["category"] == request.category)][:20]
    if search_new:
        limit = conversation.TIME_LIMIT.search(query)
        if limit:
            sources = [doc for doc in sources if conversation.fits_time(doc["body"], limit)]
            if not sources:
                return remembered_reply(context, "ยังไม่พบสูตรที่ระบุเวลารวมและยืนยันว่าทำทันครับ ดูสูตรที่ไม่ระบุเวลารวมได้ไหม?",
                                        pending="relax_time")
    named_recipe = mentions_catalog_recipe(engine, question) if decision["needs_nutrition"] else None
    named_sources = [doc for doc in sources if named_recipe and rules.normalize_title(doc["title"]) == named_recipe]
    if named_sources:
        sources = named_sources
    factual_detail = (conversation.ASK_METHOD.search(question) or conversation.ASK_INGREDIENTS.search(question))
    if (not search_new and len(sources) == 1 and factual_detail and not decision["needs_adaptation"]
            and not conversation.SYNTHESIS.search(question)):
        cards = cards_for(engine, sources)
        cards[0]["ingredients"] = display_ingredients(cards[0]["ingredients"])
        answer = conversation.direct_answer(question, cards)
        if context.allergens:
            answer += "\n\n" + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer[:2000], kind="answer", citations=cards)
    constraints = []
    if context.avoid:
        constraints.append("วัตถุดิบที่ต้องเลี่ยง: " + ", ".join(context.avoid))
    if context.allergens:
        constraints.append("สารก่อภูมิแพ้ที่ผู้ใช้ระบุ: " + ", ".join(context.allergens))
    if context.avoid_spicy:
        constraints.append("ผู้ใช้ขอเลี่ยงรสเผ็ด")
    prompt = question + ("\nบริบทข้อจำกัดที่ยังใช้: " + "; ".join(constraints) if constraints else "")
    answer = conversational_recipe_answer(prompt, request.history, sources, provider,
                                           adaptation=decision["needs_adaptation"], require_evidence=search_new,
                                           require_source=bool(named_sources), allergy_sensitive=bool(context.allergens))
    cards = [{"label": label, **document_card(engine, doc)} for label, doc in answer["sources"]]
    if search_new and not cards:
        text = "ยังไม่พบสูตรที่มีหลักฐานเพียงพอตามคำขอครับ บอกวัตถุดิบหรือวิธีปรุงที่ต้องการเพิ่มเติมได้ไหม?"
    elif not search_new and not sources:
        text = "หมายถึงสูตรไหนครับ บอกชื่อเมนูหรือวัตถุดิบที่ต้องการปรับได้เลย"
    else:
        text = answer["text"]
    if context.allergens and cards and preferences.ALLERGY_DISCLOSURE not in text:
        text += "\n\n" + preferences.ALLERGY_DISCLOSURE
    return remembered_reply(context, text[:2000], kind="answer", model=answer["model"], citations=cards)


@app.post("/api/chat")
def chat(request: ChatInput):
    # Resolve the current message against the previous conversation.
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
        prior = preferences.ChatContext(allergens=prior.allergens, unknown_allergy=prior.unknown_allergy)
        text = preferences.HEALED.sub("", text).strip()
    if prior.unknown_allergy and request.pending == "meal" and text in preferences.ALLERGY_ALIASES:
        text = "แพ้" + text
    search_text, avoid, allergens, unknown = preferences.food_terms(text, prior)
    avoid_spicy = prior.avoid_spicy or bool(conversation.AVOID_SPICY.search(search_text))
    search_text = conversation.AVOID_SPICY.sub(" ", search_text).strip()
    more = bool(preferences.MORE.fullmatch(search_text))
    reference = conversation.is_recipe_reference(search_text) or bool(
        (request.recipe_id or prior.last_recipe_ids or request.previous_recipe_ids)
        and conversation.RELATIVE_DETAIL.fullmatch(search_text))
    family = preferences.family_in(search_text)
    new_constraint = (avoid != prior.avoid or allergens != prior.allergens
                      or avoid_spicy != prior.avoid_spicy)
    context = prior.model_copy(update={"avoid": avoid[:18], "avoid_spicy": avoid_spicy, "allergens": allergens[:18],
                                      "unknown_allergy": unknown})
    # Resolve health constraints and clarifying questions before searching.
    if preferences.EMERGENCY.search(text):
        return remembered_reply(context.model_copy(update={"meal": "swallowing"}),
                                "ถ้ากำลังหายใจลำบากหรือกลืนน้ำลายไม่ได้ ให้ขอความช่วยเหลือฉุกเฉินทันทีครับ")
    try:
        provider = TyphoonChat.from_env()
    except ChatError:
        provider = None
    decision = None
    if provider:
        try:
            decision = plan_conversation(question, request.history, provider)
        except ChatError as error:
            logger.warning("Conversation routing failed: %s", error)
            return remembered_reply(context, "ตอนนี้ผู้ช่วยตอบคำถามไม่สำเร็จครับ ลองส่งข้อความอีกครั้งได้ไหม",
                                    kind="answer")
        # An exact title in the recipe catalog is stronger evidence than a
        # general nutrition route: evaluate the named recipe from its source.
        if decision["route"] == "general" and NUTRITION_QUESTION.search(question):
            engine, _ = catalog()
            if mentions_catalog_recipe(engine, question):
                decision = {**decision, "route": "search", "query": question,
                            "needs_nutrition": True, "needs_adaptation": False,
                            "exclude_previous": False}
        # A general route bypasses retrieval, so check ambiguous food requests
        # once more before answering without evidence.
        if decision["route"] == "general":
            try:
                review = review_general_route(question, request.history, provider)
            except ChatError as error:
                logger.warning("Conversation route review failed: %s", error)
                return remembered_reply(context, "ตอนนี้ผู้ช่วยตอบคำถามไม่สำเร็จครับ ลองส่งข้อความอีกครั้งได้ไหม",
                                        kind="answer")
            if review["route"] == "search":
                reference = conversation.is_recipe_reference(search_text)
                decision = {**decision, "route": "followup" if reference else "search",
                            "query": review.get("query", question), "needs_adaptation": False,
                            "needs_nutrition": review.get("needs_nutrition", False), "exclude_previous": review.get("exclude_previous", False),
                            "search_type": review.get("search_type", "standard"),
                            "context_mode": decision.get("context_mode", review.get("context_mode", "continue"))}
            else:
                decision = {**decision, "answer": review["answer"],
                            "model": review.get("model") or decision["model"]}
        current_health_request = (conversation.SWALLOWING.search(conversation.NEGATED_SWALLOWING.sub("", text))
                                  or conversation.MEDICAL_LIMIT.search(text))
        if decision.get("context_mode") == "new" and request.history:
            prior = preferences.ChatContext(allergens=prior.allergens, unknown_allergy=prior.unknown_allergy)
            search_text, avoid, allergens, unknown = preferences.food_terms(text, prior)
            avoid_spicy = bool(conversation.AVOID_SPICY.search(search_text))
            search_text = conversation.AVOID_SPICY.sub(" ", search_text).strip()
            context = prior.model_copy(update={"avoid": avoid[:18], "avoid_spicy": avoid_spicy,
                                               "allergens": allergens[:18], "unknown_allergy": unknown})
        if decision["route"] == "general" and not current_health_request:
            return remembered_reply(context, decision["answer"][:2000], model=decision["model"], kind="answer")
    if prior.meal == "swallowing" and not conversation.NEGATED_SWALLOWING.search(text):
        return remembered_reply(context, "ถ้ากลืนลำบากหรือสำลักบ่อย ควรให้ทีมรักษาประเมินลักษณะอาหารที่เหมาะก่อนครับ")
    if conversation.SWALLOWING.search(conversation.NEGATED_SWALLOWING.sub("", text)):
        context = context.model_copy(update={"meal": "swallowing"})
    elif conversation.MEDICAL_LIMIT.search(text):
        context = context.model_copy(update={"meal": "medical"})
    elif preferences.SOFT.search(search_text):
        context = context.model_copy(update={"meal": "soft", "family": family})
    elif conversation.MILD_REQUEST.search(search_text) or conversation.HEALTH_CONTEXT.search(search_text):
        context = context.model_copy(update={"meal": prior.meal or "mild", "family": family})
    elif prior.meal and family:
        context = context.model_copy(update={"family": family})
    elif not (more or reference or new_constraint):
        context = context.model_copy(update={"meal": None, "family": None})

    if unknown:
        return remembered_reply(context, "แพ้อาหารชนิดไหนครับ พิมพ์ชื่อวัตถุดิบที่แพ้ให้ครบเพื่อให้ผมตรวจสูตรได้",
                                pending="meal")
    if context.meal == "swallowing":
        return remembered_reply(context, "ถ้ากลืนลำบากหรือสำลักบ่อย ควรให้ทีมรักษาประเมินลักษณะอาหารที่เหมาะก่อนครับ")
    if context.meal == "medical":
        return remembered_reply(context, "มีข้อกำหนดเรื่องอาหารจากทีมรักษาไหมครับ เช่น วัตถุดิบที่ต้องงด",
                                pending="meal")
    if (context.meal or allergens) and preferences.UNPARSED_EXCLUSION.search(search_text):
        return remembered_reply(context, "มีวัตถุดิบอะไรที่ต้องเลี่ยงบ้างครับ พิมพ์ชื่อทีละอย่างให้ผมเช็กจากสูตรได้เลย",
                                pending="meal")

    # With a configured provider, use conversation history for intent and answers.
    # Recipe candidates still come from the same guarded hybrid retrieval path.
    if provider:
        try:
            return conversational_reply(request, context, question, provider, decision)
        except ChatError as error:
            logger.warning("Conversation failed validation: %s", error)
            return remembered_reply(context, "ตอนนี้ผู้ช่วยตอบคำถามไม่สำเร็จครับ ลองส่งข้อความอีกครั้งได้ไหม",
                                    kind="answer")

    if text.startswith("ขอบคุณ"):
        return remembered_reply(prior, "ยินดีครับ", kind="answer")
    if conversation.CAPABILITIES.fullmatch(text):
        return remembered_reply(prior, "ผมช่วยหาเมนูจากวัตถุดิบที่มี ค้นสูตร บอกส่วนผสมและวิธีทำจากสูตรที่พบ รวมถึงช่วยหาเมนูอื่นตามเงื่อนไขที่คุณบอกได้ครับ", kind="answer", pending=request.pending)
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
            return remembered_reply(context, "ตอนนี้ยังไม่ได้ตั้งค่าผู้ช่วยสนทนาครับ หากต้องการค้นสูตรบอกชื่อเมนูหรือวัตถุดิบได้เลย",
                                    kind="clarify")
        if provider:
            try:
                general = route_or_answer_general(question, request.history, provider)
            except ChatError:
                return remembered_reply(context, "ตอนนี้เชื่อมต่อผู้ช่วยทั่วไปไม่สำเร็จ ลองส่งข้อความอีกครั้งได้ครับ",
                                        kind="answer")
            if general is not None:
                reset_topic = context.model_copy(update={
                    "topic": "", "shown": [], "last_recipe_ids": [], "detail_question": "",
                })
                return remembered_reply(reset_topic, general["text"], model=general["model"], kind="answer")
    if more and not (prior.topic or context.meal):
        return remembered_reply(context, "อยากได้เมนูอื่นแนวไหนครับ บอกวัตถุดิบหรือชื่อเมนูที่อยากได้ได้เลย",
                                pending="goal")
    if context.meal == "mild" and not (family or conversation.MILD_REQUEST.search(search_text)
                                        or more or new_constraint):
        return remembered_reply(context, "อยากได้อาหารลักษณะไหนครับ และมีวัตถุดิบที่ต้องงดไหม?",
                                pending="meal", choices=["ข้าวต้มรสอ่อน", "โจ๊ก", "แกงจืด"])
    only_constraint = re.fullmatch(r"(?:ขอแบบ|เอาแบบ|แล้ว|ด้วย|นะ|ได้|ไหม|มั้ย|ล่ะ|\s)*", search_text)
    refining = bool(prior.topic and (conversation.REFINEMENT.match(text) or (new_constraint and only_constraint)))
    if not refining and (not search_text or conversation.GENERIC_REQUEST.fullmatch(search_text)
                         or search_text in {"สวัสดี", "หวัดดี", "hello", "hi"}):
        if not context.meal:
            return remembered_reply(context, "อยากทำเมนูแบบไหนครับ บอกวัตถุดิบที่มีหรือชื่อเมนูที่อยากทำได้เลย",
                                    pending="goal")

    # Resolve named recipes and follow-up references from the catalog.
    engine, docs = catalog()
    named_detail = re.fullmatch(r"(.+?)(?:ต้อง)?(?:ใช้|เตรียม|มีส่วนผสม)อะไรบ้าง", search_text)
    if named_detail and engine.keys_by_title.get(conversation.lookup_topic(named_detail[1])[0]):
        search_text = named_detail[1]
        reference = False
    comparison = conversation.explicit_comparison(engine, search_text)
    comparing_previous = False
    if not comparison and conversation.COMPARE_PREVIOUS.search(search_text) and not conversation.COMPARE.fullmatch(search_text):
        previous = [docs[key] for key in (request.previous_recipe_ids or prior.last_recipe_ids) if key in docs]
        if len(previous) != 2:
            return remembered_reply(context, "อยากเทียบสูตรไหนกับสูตรไหนครับ?", pending="recipe")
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
        selected = recipe_sources(request, docs, text)
        if selected and not preferences.conflicts(engine, selected[0], context):
            items = conversation.pantry_items(text) or [term.strip() for term in re.split(
                r"กับ|และ|[,、]|\s+", text.removeprefix("มี")) if term.strip()]
            if items and not any(word in text for word in ("ขอสูตร", "วิธีทำ", "อยาก", "เปลี่ยนเรื่อง")):
                return pantry_reply(context, cards_for(engine, selected[:1]), items)
    query = prior.topic if more else search_text
    if refining and not reference:
        query = prior.topic if only_constraint else (prior.topic + " " + search_text).strip()
        if len(query) > 500:
            return remembered_reply(context, "ตอนนี้อยากใช้วัตถุดิบและวิธีปรุงอะไรบ้างครับ?", pending="goal")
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
            selected = [doc for doc in recipe_sources(request, docs, search_text) if doc["recipe_key"] in eligible]
            if selected:
                cards = cards_for(engine, selected)
                answer = conversation.direct_answer(question, cards)
                if allergens:
                    answer += " " + preferences.ALLERGY_DISCLOSURE
                return remembered_reply(context, answer, kind="answer", citations=cards)
        meal_query = prior.topic if more else search_text
        return answer_with_meal_options(engine, question, meal_query, request, context, count, more)

    if reference:
        sources = recipe_sources(request, docs, search_text)
        if not sources:
            previous = [docs[key] for key in (request.previous_recipe_ids or prior.last_recipe_ids) if key in docs]
            context = context.model_copy(update={"detail_question": question})
            return remembered_reply(context, "หมายถึงสูตรไหนครับ บอกชื่อหรือลำดับได้เลย",
                                    pending="recipe", choices=[f"ขอวิธีทำ{doc['title']}" for doc in previous])
    else:
        sources = comparison
        if sources:
            count = len(sources)
        if not sources:
            if not query:
                return remembered_reply(context, "อยากได้เมนูแบบไหนครับ บอกชื่อเมนูหรือวัตถุดิบที่มีได้เลย",
                                        pending="goal")
            hits = (find_documents(engine, query, request.category, 20, meal_type=request.meal_type)
                    if request.meal_type else find_documents(engine, query, request.category, 20))
            sources = [engine.documents_by_key[key] for key, _ in hits]
            limit = conversation.TIME_LIMIT.search(query)
            if limit:
                sources = [doc for doc in sources if conversation.fits_time(doc["body"], limit)]
                if not sources:
                    return remembered_reply(context, "ยังไม่พบสูตรที่ระบุเวลารวมและยืนยันว่าทำทันครับ ดูสูตรที่ไม่ระบุเวลารวมได้ไหม?",
                                            pending="relax_time")
            terms = conversation.pantry_items(query)
            if terms:
                sources = [doc for doc in sources if conversation.uses_items(engine.sections_by_key[doc["recipe_key"]][0], terms)]
    blocked_sources = [doc for doc in sources if preferences.conflicts(engine, doc, context)]
    sources = [doc for doc in sources if doc not in blocked_sources and matches_meal_type(doc, request.meal_type) and (not request.category or doc["category"] == request.category)
               and (not more or recipe_id(doc) not in prior.shown)]
    sources = sources[:count]
    if not sources:
        answer = "ยังไม่พบสูตรที่ตรงครับ มีเมนูหรือวัตถุดิบอะไรอีกที่อยากให้ผมลองหา?"
        if more:
            answer = "ยังไม่พบสูตรอื่นที่ตรงเงื่อนไขเดิมครับ อยากเปลี่ยนวัตถุดิบหรือวิธีปรุงอะไรบ้าง?"
        items = conversation.pantry_items(query)
        if len(items) > 1:
            answer = f"ยังไม่พบสูตรที่ใช้{'กับ'.join(items)}ด้วยกันครับ อยากให้ผมหาสูตรที่ใช้ตัวไหนก่อน?"
        if blocked_sources:
            answer = "สูตรที่พบมีส่วนผสมหรือวิธีปรุงที่คุณขอเลี่ยงครับ อยากให้ผมหาเมนูประเภทอื่นไหม?"
        if allergens:
            answer += " " + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer, pending="goal")

    if comparison:
        if len(sources) != 2:
            return remembered_reply(context, "สูตรที่เลือกมีรายการที่ขอเลี่ยงหรืออยู่คนละหมวดครับ อยากเทียบกับสูตรไหนแทน?",
                                    pending="recipe")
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
            return remembered_reply(context, "ตอนนี้มีวัตถุดิบอะไรอยู่บ้างครับ? ผมจะเทียบกับส่วนผสมของสูตรนี้ให้",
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
        prompt = f"คำขอก่อนหน้า: {prior.topic}\nคำถามต่อ: {question}" if reference and prior.topic else question
        answer = answer_from_recipes(prompt, sources, TyphoonChat.from_env())
    except MissingRecipeCitation:
        return remembered_reply(context, "รายละเอียดนี้ยังยืนยันจากสูตรที่พบไม่ได้ครับ อยากดูวิธีทำของสูตรไหน?",
                                pending="recipe", choices=[f"ขอวิธีทำ{doc['title']}" for doc in sources[:3]])
    except ChatError:
        cards = cards_for(engine, sources)
        return remembered_reply(context, "จากสูตรนี้ยังยืนยันรายละเอียดที่ถามไม่ได้ครับ อยากดูส่วนผสมหรือขั้นตอนไหน?",
                                pending="recipe", citations=cards)
    return remembered_reply(context, answer["text"], kind="answer", model=answer["model"],
                            citations=[{"label": label, **document_card(engine, doc)}
                                       for label, doc in answer["sources"]])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
