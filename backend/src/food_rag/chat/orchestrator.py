"""Conversation orchestration for recipe search, follow-ups, and grounded replies."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from ..api import messages
from ..api.intent_patterns import MEAL_FORM_REQUEST, NUTRITION_QUESTION, RECIPE_REQUEST
from ..llm.prompts import (
    ALLERGENS_LABEL,
    AVOID_SPICY_CONTEXT,
    AVOIDED_INGREDIENTS_LABEL,
    add_previous_recipes_for_comparison,
    recipe_followup_question,
    recipe_question_with_constraints,
)
from ..providers.typhoon import ChatError
from ..search import constraints as rules
from ..search import hybrid as hybrid_search
from . import conversation, preferences
from .offline import (
    answer_adaptation,
    answer_with_meal_options,
    display_ingredients,
    offline_chat_reply,
    pantry_reply,
)

logger = logging.getLogger("uvicorn.error")

_SIMPLE_INGREDIENT_PHRASE = re.compile(r"(?:วัตถุดิบ|ส่วนผสม|เครื่องปรุง)\s*(?:น้อย|ไม่เยอะ|ไม่มาก)")

__all__ = [
    "ChatTurnState",
    "adaptation",
    "answer_adaptation",
    "answer_with_meal_options",
    "cards_for",
    "conversational_reply",
    "display_ingredients",
    "first_turn_recipe_search",
    "handle_chat",
    "health_recipe_followup_search",
    "health_recipe_search",
    "mentions_catalog_recipe",
    "named_recipe_nutrition_search",
    "pantry_reply",
    "prepare_chat_turn",
    "recipe_details_text",
    "recipe_sources",
    "remembered_reply",
]


def _api():
    from ..api import app

    return app


@dataclass(frozen=True)
class ChatTurnState:
    """Values parsed once from the current message and saved chat context."""

    request: object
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


def mentions_catalog_recipe(engine, question: str) -> str | None:
    """Match an explicitly named recipe against normalized catalog titles."""
    normalized_question = rules.normalize_title(question)
    matching_titles = (
        title
        for title in engine.keys_by_title
        if len(title.replace(" ", "")) >= 4 and title in normalized_question
    )
    return max(matching_titles, key=len, default=None)


def named_recipe_nutrition_search(question: str, decision: dict | None = None) -> dict | None:
    """Use RAG for an exact recipe nutrition question if LLM routing fails."""
    if not NUTRITION_QUESTION.search(question):
        return None
    engine, _ = _api().catalog()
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


def health_recipe_search(turn: ChatTurnState) -> dict | None:
    """Keep broad patient-menu requests on the recipe-grounded path."""
    if not hybrid_search.is_broad_health_recipe_request(turn.text):
        return None
    return {
        "route": "search",
        "query": turn.question,
        "needs_nutrition": False,
        "needs_adaptation": False,
        "exclude_previous": False,
        "search_type": "standard",
        "context_mode": "new",
        "retain_type": False,
    }


def health_recipe_followup_search(turn: ChatTurnState) -> dict | None:
    """Carry a broad health-menu request through a meal-format refinement."""
    if (
        turn.prior.meal not in {"mild", "soft"}
        or not MEAL_FORM_REQUEST.search(turn.text)
        or conversation.MEDICAL_LIMIT.search(turn.text)
    ):
        return None
    recent_health_request = any(
        hybrid_search.is_broad_health_recipe_request(previous.question)
        for previous in turn.request.history[-6:]
    )
    if not recent_health_request:
        return None
    return {
        "route": "search",
        "query": turn.question,
        "needs_nutrition": False,
        "needs_adaptation": False,
        "exclude_previous": False,
        "search_type": "standard",
        "context_mode": "continue",
        "retain_type": True,
        "preserve_health_context": True,
    }


def first_turn_recipe_search(turn: ChatTurnState) -> dict | None:
    """Recognize an explicit ingredient request without rewriting the question."""
    request, question = turn.request, turn.question
    if (
        request.history
        or request.pending
        or request.recipe_id
        or request.previous_recipe_ids
        or (turn.prior.model_fields_set - {"available_ingredients"})
        or turn.unknown_allergy
        or turn.avoid
        or turn.allergens
        or turn.avoid_spicy
    ):
        return None
    if (
        not RECIPE_REQUEST.search(question)
        or NUTRITION_QUESTION.search(question)
        or conversation.SYNTHESIS.search(question)
        or conversation.TIME_LIMIT.search(question)
        or conversation.HEALTH_CONTEXT.search(question)
        or conversation.MEDICAL_LIMIT.search(question)
        or re.search(
            r"ง่าย|ซับซ้อน|วัตถุดิบน้อย|ส่วนผสมน้อย|เครื่องปรุงน้อย|แต่|เผ็ด|เปรี้ยว|หวาน|เค็ม|กรอบ|นุ่ม|นิ่ม",
            question,
        )
    ):
        return None
    items = conversation.pantry_items(question)
    if not items or any(
        not any(re.search(pattern, item, re.IGNORECASE) for pattern in rules.INGREDIENTS.values())
        for item in items
    ):
        return None
    intent = rules.interpret(question)
    if not intent.ingredients or intent.excluded:
        return None
    return {
        "route": "search",
        "query": question,
        "needs_nutrition": False,
        "needs_adaptation": False,
        "exclude_previous": False,
        "search_type": "standard",
        "context_mode": "new",
    }


def prepare_chat_turn(request) -> ChatTurnState:
    """Normalize one message and resolve constraints saved from earlier turns."""
    api = _api()
    question = api.clean_question(request.question)
    text = conversation.chat_search_text(question)
    prior = request.context

    if request.pending == "relax_time" and text in {"ได้", "ได้เลย", "ตกลง", "เอา", "ดู", "โอเค"}:
        text = conversation.TIME_LIMIT.sub("", prior.topic).strip()
    if request.pending == "meal" and not prior.model_fields_set:
        prior = prior.model_copy(update={"meal": "mild"})

    if preferences.RESET_TOPIC.search(text):
        prior = preferences.ChatContext(
            allergens=prior.allergens, unknown_allergy=prior.unknown_allergy
        )
        text = preferences.RESET_TOPIC.sub("", text)
        request = request.model_copy(
            update={"recipe_id": None, "previous_recipe_ids": [], "context": prior}
        )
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


def recipe_sources(request, docs: dict, text: str, engine=None) -> list[dict]:
    api = _api()
    ids = request.previous_recipe_ids or request.context.last_recipe_ids
    previous = [
        docs[key]
        for key in dict.fromkeys(ids)
        if key in docs and api.matches_meal_type(docs[key], request.meal_type)
    ]
    position = conversation.reference_number(text)
    if position:
        return [previous[position - 1]] if position <= len(previous) else []
    if engine:
        named = api.matching_recipe_titles(engine, text, request.category, request.meal_type)
        if named:
            return named
    if request.recipe_id in docs and api.matches_meal_type(docs[request.recipe_id], request.meal_type):
        return [docs[request.recipe_id]]
    return previous if len(previous) == 1 else []


def adaptation(document: dict, description: str) -> dict:
    return {
        "id": _api().recipe_id(document),
        "recipe_name": document["title"],
        "description": description,
    }


def remembered_reply(
    context,
    answer: str,
    *,
    kind: str = "clarify",
    model: str | None = None,
    pending: str | None = None,
    choices=(),
    citations=(),
    adaptations=(),
    alternatives=(),
) -> dict:
    answer = re.sub(r"\[S\d+\]", "", answer).strip()
    shown = list(
        dict.fromkeys(
            [
                *context.shown,
                *(row["id"] for row in citations),
                *(row["id"] for row in adaptations),
                *(row["id"] for row in alternatives),
            ]
        )
    )
    latest = [row["id"] for row in citations] or [row["id"] for row in adaptations]
    update = {"shown": shown[-30:], "last_recipe_ids": latest or context.last_recipe_ids}
    if pending != "recipe":
        update["detail_question"] = ""
    return {
        "kind": kind,
        "answer": answer,
        "model": model,
        "pending": pending,
        "choices": list(choices),
        "citations": list(citations),
        "adaptations": list(adaptations),
        "alternatives": list(alternatives),
        "context": context.model_copy(update=update),
    }


def cards_for(engine, documents: list[dict]) -> list[dict]:
    api = _api()
    return [
        {"label": f"S{i}", **api.document_card(engine, document)}
        for i, document in enumerate(documents, 1)
    ]


def recipe_details_text(cards: list[dict]) -> str:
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


def _is_detail_request(question: str, *, search_type: str = "standard") -> bool:
    """Detect whether the question asks for specific recipe details rather than a recommendation."""
    cleaned = _SIMPLE_INGREDIENT_PHRASE.sub("", question)
    patterns = (
        (
            conversation.ASK_METHOD,
            conversation.ASK_TIME,
            conversation.ASK_SERVINGS,
            conversation.ASK_AMOUNT,
        )
        if search_type == "simple"
        else (
            conversation.ASK_METHOD,
            conversation.ASK_INGREDIENTS,
            conversation.ASK_TIME,
            conversation.ASK_SERVINGS,
            conversation.ASK_AMOUNT,
        )
    )
    return any(pattern.search(cleaned) for pattern in patterns)


def _build_conversational_search(
    api, engine, docs, request, context, question: str, decision: dict, query: str
):
    """Run retrieval and apply follow-up/simpler/time constraints for a search turn."""
    if not request.history and not context.topic and decision.get("search_type", "standard") == "standard":
        query = question
    more = decision["exclude_previous"] or bool(
        preferences.MORE.fullmatch(conversation.chat_search_text(question))
    )
    search_options: dict = {}
    simpler_than = None
    inferred_meal_type = None
    previous_ids = request.previous_recipe_ids or context.last_recipe_ids
    previous_types = {api.recipe_meal_type(docs[key]) for key in previous_ids if key in docs}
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
        more
        and decision.get("search_type") == "simple"
        and decision.get("context_mode") != "new"
        and decision.get("retain_type")
        and bool(previous_ids)
        and not (request.meal_type and previous_types and request.meal_type not in previous_types)
    )
    if wants_simpler_alternative:
        previous_docs = [docs[key] for key in previous_ids if key in docs]
        known_complexities = [
            val for val in (hybrid_search.recipe_complexity(engine, doc) for doc in previous_docs) if val
        ]
        if not known_complexities:
            return (
                None,
                query,
                more,
                None,
                remembered_reply(context, messages.PREVIOUS_RECIPE_NOT_COMPARABLE),
            )
        simpler_than = tuple(min(val[i] for val in known_complexities) for i in range(3))
        search_options["simpler_than"] = simpler_than

    effective_meal_type = request.meal_type or inferred_meal_type
    if effective_meal_type:
        search_options["meal_type"] = effective_meal_type
    if decision.get("search_type") == "simple":
        search_options["search_type"] = "simple"

    hits = api.find_documents(engine, query, request.category, 100, **search_options)
    sources = [engine.documents_by_key[key] for key, _ in hits]
    if more:
        sources = [doc for doc in sources if api.recipe_id(doc) not in context.shown]
    if wants_simpler_alternative and simpler_than and not sources:
        return (
            None,
            query,
            more,
            effective_meal_type,
            remembered_reply(context, messages.NO_SIMPLER_RECIPE_FOUND),
        )
    context = context.model_copy(update={"topic": query})
    return sources, query, more, effective_meal_type, context


def conversational_reply(
    request, context, question: str, provider, decision: dict | None = None
) -> dict:
    """Resolve intent with history, then ground recipe answers in retrieved documents."""
    api = _api()
    decision = decision or api.plan_conversation(question, request.history, provider)
    if decision["route"] == "general":
        return remembered_reply(
            context, decision["answer"][:2000], model=decision["model"], kind="answer"
        )

    engine, docs = api.catalog()
    query = (
        question if request.history and decision.get("context_mode") == "new" else decision["query"]
    )
    current_pantry = conversation.pantry_items(question)
    if (
        context.available_ingredients
        and not current_pantry
        and decision.get("context_mode") != "new"
        and (
            decision.get("exclude_previous")
            or preferences.MORE.fullmatch(conversation.chat_search_text(question))
        )
    ):
        query = f"มี {' กับ '.join(context.available_ingredients)} ทำอะไรได้บ้าง"
    if request.history and decision.get("context_mode") != "new":
        previous_health_request = next(
            (
                turn.question
                for turn in reversed(request.history)
                if hybrid_search.is_broad_health_recipe_request(turn.question)
            ),
            None,
        )
        if previous_health_request and not conversation.HEALTH_CONTEXT.search(query):
            query = f"{previous_health_request} {query}"

    search_new = decision["route"] == "search"
    sources: list[dict] = []
    if decision["route"] == "followup":
        sources = recipe_sources(request, docs, question, engine)
        if not sources:
            ids = request.previous_recipe_ids or context.last_recipe_ids
            sources = [
                docs[key]
                for key in dict.fromkeys(ids)
                if key in docs and api.matches_meal_type(docs[key], request.meal_type)
            ]
        if not sources and not conversation.is_recipe_reference(question):
            search_new = True
            query = decision["query"] if request.history else question
        if decision["needs_adaptation"] and not context.allergens:
            for document in sources:
                suggestion = preferences.substitution(engine, document, question, context)
                if suggestion:
                    return remembered_reply(
                        context, suggestion, kind="answer", citations=cards_for(engine, [document])
                    )

    more = False
    effective_meal_type = None
    if search_new:
        built, query, more, effective_meal_type, outcome = _build_conversational_search(
            api, engine, docs, request, context, question, decision, query
        )
        if built is None:
            return outcome
        sources = built
        context = outcome

    source_meal_type = effective_meal_type if search_new else request.meal_type
    sources = [
        doc
        for doc in sources
        if api.matches_meal_type(doc, source_meal_type)
        and not preferences.conflicts(engine, doc, context)
        and (not request.category or doc["category"] == request.category)
    ][:20]
    if search_new:
        limit = conversation.TIME_LIMIT.search(query)
        if limit:
            sources = [doc for doc in sources if conversation.fits_time(doc["body"], limit)]
            if not sources:
                return remembered_reply(
                    context, messages.NO_VERIFIED_TIME_MATCH, pending="relax_time"
                )

    named_recipe = mentions_catalog_recipe(engine, question) if decision["needs_nutrition"] else None
    named_sources = [
        doc for doc in sources if named_recipe and rules.normalize_title(doc["title"]) == named_recipe
    ]
    if named_recipe and not named_sources:
        named_sources = [
            engine.documents_by_key[key]
            for key in engine.keys_by_title.get(named_recipe, ())
            if key in engine.documents_by_key
            and api.matches_meal_type(engine.documents_by_key[key], source_meal_type)
            and not preferences.conflicts(engine, engine.documents_by_key[key], context)
            and (
                not request.category
                or engine.documents_by_key[key]["category"] == request.category
            )
        ]
    if named_sources:
        sources = named_sources

    factual_detail = conversation.ASK_METHOD.search(question) or conversation.ASK_INGREDIENTS.search(
        question
    )
    if (
        not search_new
        and len(sources) == 1
        and factual_detail
        and not decision["needs_adaptation"]
        and not conversation.SYNTHESIS.search(question)
    ):
        cards = cards_for(engine, sources)
        cards[0]["ingredients"] = display_ingredients(cards[0]["ingredients"])
        answer = conversation.direct_answer(question, cards)
        if context.allergens:
            answer += "\n\n" + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, answer[:2000], kind="answer", citations=cards)

    constraints_list = []
    if context.avoid:
        constraints_list.append(AVOIDED_INGREDIENTS_LABEL + ", ".join(context.avoid))
    if context.allergens:
        constraints_list.append(ALLERGENS_LABEL + ", ".join(context.allergens))
    if context.avoid_spicy:
        constraints_list.append(AVOID_SPICY_CONTEXT)
    prompt = recipe_question_with_constraints(question, constraints_list)

    recommendation_count = None
    detail_request = _is_detail_request(
        question, search_type=decision.get("search_type", "standard")
    )
    if (
        search_new
        and not detail_request
        and not decision.get("needs_nutrition")
        and not conversation.SYNTHESIS.search(question)
    ):
        _, requested_count = conversation.lookup_topic(question)
        recommendation_count = min(requested_count or 1, 5)
    if (
        search_new
        and more
        and decision.get("search_type") == "simple"
        and decision.get("context_mode") != "new"
    ):
        previous_ids = request.previous_recipe_ids or context.last_recipe_ids
        previous = [docs[key] for key in dict.fromkeys(previous_ids) if key in docs][:2]
        prompt = add_previous_recipes_for_comparison(prompt, previous)

    try:
        answer = api.conversational_recipe_answer(
            prompt,
            request.history,
            sources[: api.response_source_limit(question)],
            provider,
            adaptation=decision["needs_adaptation"],
            require_evidence=search_new,
            require_source=bool(named_sources),
            health_sensitive=bool(
                conversation.HEALTH_CONTEXT.search(question)
                or context.meal in {"medical", "swallowing"}
                or any(conversation.HEALTH_CONTEXT.search(t.question) for t in request.history[-6:])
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
        if (
            not sources
            or not search_new
            or decision.get("needs_nutrition")
            or decision.get("needs_adaptation")
        ):
            raise
        logger.warning("Grounded answer generation failed; returning no unranked recipe: %s", error)
        if recommendation_count is not None:
            cards = []
            text = messages.RECOMMENDATION_FALLBACK
        else:
            cards = cards_for(engine, sources[: api.response_source_limit(question)])
            text = messages.RECIPE_EVIDENCE_LIST_TITLE + "\n" + "\n".join(
                f"- {card['recipe_name']}" for card in cards
            )
        if context.allergens:
            text += "\n\n" + preferences.ALLERGY_DISCLOSURE
        return remembered_reply(context, text, kind="answer", citations=cards)

    cards = [{"label": label, **api.document_card(engine, doc)} for label, doc in answer["sources"]]
    if search_new and not cards:
        text = messages.NO_EVIDENCE_FOR_REQUEST
    elif not search_new and not sources:
        text = messages.RECIPE_NAME_NEEDED
    elif recommendation_count is not None:
        text = answer["text"] if context.available_ingredients else recipe_details_text(cards)
    elif decision.get("source_only") and not context.available_ingredients:
        text = "\n\n".join(
            card["intro"]
            if card["intro"].startswith(card["recipe_name"])
            else card["recipe_name"] + ("\n" + card["intro"] if card["intro"] else "")
            for card in cards
        )
    else:
        text = answer["text"]
    if context.allergens and cards and preferences.ALLERGY_DISCLOSURE not in text:
        text += "\n\n" + preferences.ALLERGY_DISCLOSURE
    return remembered_reply(
        context, text[:2000], kind="answer", model=answer["model"], citations=cards
    )


def _resolve_provider_routing(api, turn: ChatTurnState, provider):
    """Run LLM routing and general-route review, updating context on topic switches."""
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

    decision = api.first_turn_recipe_search(turn)
    try:
        decision = decision or api.plan_conversation(question, request.history, provider)
    except ChatError as error:
        logger.warning("Conversation routing failed: %s", error)
        decision = (
            named_recipe_nutrition_search(question)
            or health_recipe_search(turn)
            or health_recipe_followup_search(turn)
        )
        if decision is None:
            return None, None, None, None, remembered_reply(
                context, messages.CHAT_REPLY_FAILED, kind="answer"
            )

    health_override = health_recipe_followup_search(turn) or health_recipe_search(turn)
    if health_override:
        decision = {**health_override, "model": decision.get("model")}
    if decision["route"] == "general":
        decision = named_recipe_nutrition_search(question, decision) or decision
    if decision["route"] == "general":
        decision = health_recipe_search(turn) or decision
        if decision["route"] == "general":
            try:
                review = api.review_general_route(question, request.history, provider)
            except ChatError as error:
                logger.warning("Conversation route review failed: %s", error)
                return None, None, None, None, remembered_reply(
                    context, messages.CHAT_REPLY_FAILED, kind="answer"
                )
            if review["route"] == "search":
                reference = conversation.is_recipe_reference(search_text)
                decision = {
                    **decision,
                    "route": "followup" if reference else "search",
                    "query": review.get("query", question),
                    "needs_adaptation": False,
                    "needs_nutrition": review.get("needs_nutrition", False),
                    "exclude_previous": review.get("exclude_previous", False),
                    "search_type": review.get("search_type", "standard"),
                    "context_mode": decision.get(
                        "context_mode", review.get("context_mode", "continue")
                    ),
                }
            else:
                decision = {
                    **decision,
                    "answer": review["answer"],
                    "model": review.get("model") or decision["model"],
                }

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
        context = prior.model_copy(
            update={
                "avoid": avoid[:18],
                "avoid_spicy": avoid_spicy,
                "allergens": allergens[:18],
                "unknown_allergy": unknown,
            }
        )

    current_health_request = (
        conversation.SWALLOWING.search(conversation.NEGATED_SWALLOWING.sub("", text))
        or conversation.MEDICAL_LIMIT.search(text)
    )
    if decision["route"] == "general" and not current_health_request:
        return None, None, None, None, remembered_reply(
            context, decision["answer"][:2000], model=decision["model"], kind="answer"
        )
    return decision, context, (search_text, avoid, allergens, unknown, avoid_spicy), prior, None


def _apply_health_context(turn: ChatTurnState, context, search_text: str, decision: dict | None):
    text = turn.text
    prior = turn.prior
    family = turn.family
    if prior.meal == "swallowing" and not conversation.NEGATED_SWALLOWING.search(text):
        return context, remembered_reply(context, messages.SWALLOWING_GUIDANCE)
    if conversation.SWALLOWING.search(conversation.NEGATED_SWALLOWING.sub("", text)):
        context = context.model_copy(update={"meal": "swallowing"})
    elif conversation.MEDICAL_LIMIT.search(text):
        context = context.model_copy(update={"meal": "medical"})
    elif preferences.SOFT.search(search_text):
        context = context.model_copy(update={"meal": "soft", "family": family})
    elif conversation.MILD_REQUEST.search(search_text) or conversation.HEALTH_CONTEXT.search(
        search_text
    ):
        context = context.model_copy(update={"meal": prior.meal or "mild", "family": family})
    elif decision and decision.get("preserve_health_context"):
        context = context.model_copy(update={"meal": prior.meal, "family": family})
    elif prior.meal and family:
        context = context.model_copy(update={"family": family})
    elif not (turn.more or turn.reference or turn.new_constraint):
        context = context.model_copy(update={"meal": None, "family": None})

    if context.unknown_allergy:
        return context, remembered_reply(context, messages.ASK_FOR_ALLERGEN, pending="meal")
    if context.meal == "swallowing":
        return context, remembered_reply(context, messages.SWALLOWING_GUIDANCE)
    if context.meal == "medical":
        return context, remembered_reply(
            context, messages.ASK_FOR_MEDICAL_DIET_LIMITS, pending="meal"
        )
    if (context.meal or context.allergens) and preferences.UNPARSED_EXCLUSION.search(search_text):
        return context, remembered_reply(
            context, messages.ASK_FOR_EXCLUDED_INGREDIENTS, pending="meal"
        )
    return context, None


def handle_chat(request) -> dict:
    """Main entry point for /api/chat orchestration."""
    api = _api()
    turn = prepare_chat_turn(request)
    if preferences.EMERGENCY.search(turn.text):
        return remembered_reply(
            turn.context.model_copy(update={"meal": "swallowing"}), messages.EMERGENCY_GUIDANCE
        )

    if (
        not turn.unknown_allergy
        and not turn.prior.meal
        and not turn.prior.family
        and not (turn.avoid or turn.allergens or turn.avoid_spicy)
        and not conversation.SYNTHESIS.search(turn.question)
        and (
            conversation.ASK_METHOD.search(turn.question)
            or conversation.ASK_INGREDIENTS.search(turn.question)
        )
    ):
        engine, _ = api.catalog()
        named = api.matching_recipe_titles(
            engine, turn.question, turn.request.category, turn.request.meal_type
        )
        if len(named) == 1:
            cards = cards_for(engine, named)
            answer = conversation.direct_answer(turn.question, cards)
            return remembered_reply(turn.context, answer[:2000], kind="answer", citations=cards)

    try:
        provider = api.TyphoonChat.from_env()
    except ChatError:
        provider = None

    decision = None
    context = turn.context
    prior = turn.prior
    search_text = turn.search_text
    avoid = turn.avoid
    allergens = turn.allergens
    avoid_spicy = turn.avoid_spicy

    if provider:
        decision, updated_ctx, parsed, updated_prior, early_reply = _resolve_provider_routing(
            api, turn, provider
        )
        if early_reply is not None:
            return early_reply
        context = updated_ctx
        prior = updated_prior
        search_text, avoid, allergens, _, avoid_spicy = parsed

    context, health_reply = _apply_health_context(turn, context, search_text, decision)
    if health_reply is not None:
        return health_reply

    if provider:
        try:
            return api.conversational_reply(turn.request, context, turn.question, provider, decision)
        except ChatError as error:
            logger.warning("Conversation failed validation: %s", error)
            return remembered_reply(context, messages.CHAT_REPLY_FAILED, kind="answer")

    return offline_chat_reply(
        api, turn, context, prior, search_text, avoid, allergens, avoid_spicy
    )
