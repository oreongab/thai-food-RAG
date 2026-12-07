"""Deterministic offline chat flow when no external LLM provider is configured."""

from __future__ import annotations

import re

from ..api import messages
from ..api.intent_patterns import RECIPE_REQUEST
from ..providers.typhoon import ChatError, MissingRecipeCitation
from ..search import constraints as rules
from ..search import focused as focused_utils
from . import conversation, preferences


def _orchestrator():
    from . import orchestrator

    return orchestrator


def display_ingredients(text: str) -> str:
    text = re.sub(r"\s*[（(]\s*ไม่ระบุปริมาณ\s*[）)]", "", text)
    return re.sub(r"\s*[;；,]\s*ไม่ระบุปริมาณ", "", text).strip()


def pantry_reply(context, cards: list[dict], items: list[str]) -> dict:
    orch = _orchestrator()
    recipe = cards[0]
    lines = [line.strip().lstrip("- ") for line in recipe["ingredients"].splitlines() if line.strip()]
    unchecked = [
        line
        for line in lines
        if not any(
            re.search(rules.INGREDIENTS.get(item, re.escape(item)), rules.normalize(line))
            for item in items
        )
    ]
    answer = (
        f"จากของที่บอกว่ามี สูตร{recipe['recipe_name']}ยังมีรายการที่ต้องเช็กครับ\n"
        + "\n".join(unchecked)
        if unchecked
        else messages.PANTRY_MATCH_SUMMARY
    )
    if not lines:
        answer = messages.NO_INGREDIENTS_TO_COMPARE
    return orch.remembered_reply(context, answer, kind="answer", citations=cards)


def answer_with_meal_options(
    engine, question: str, search_text: str, request, context, limit: int, more: bool
) -> dict:
    orch = _orchestrator()
    api = orch._api()
    options = preferences.meal_options(engine, context.family, search_text, context, request.category)
    if more and context.family:
        options.extend(
            item
            for item in preferences.meal_options(engine, None, search_text, context, request.category)
            if item not in options
        )
    direct, adapted = [], []
    for key, changes in options:
        doc = engine.documents_by_key[key]
        if not api.matches_meal_type(doc, request.meal_type):
            continue
        if more and api.recipe_id(doc) in context.shown:
            continue
        if changes:
            if context.allergens:
                continue
            description = "งด " + " และ ".join(changes) + " ที่ใช้ปรุงรสหรือโรยตอนเสิร์ฟ"
            if context.meal == "soft":
                description += " แล้วพักให้อุ่นก่อนกิน"
            adapted.append(orch.adaptation(doc, description))
        else:
            direct.append(doc)
        if len(direct) + len(adapted) == limit:
            break

    if not direct and not adapted:
        answer = messages.NO_ADDITIONAL_RECIPES
        if context.allergens:
            answer += " " + preferences.ALLERGY_DISCLOSURE
        return orch.remembered_reply(
            context,
            answer,
            pending="meal",
            choices=messages.SOFT_MEAL_CHOICES if not context.allergens else [],
        )

    cards = orch.cards_for(engine, direct)
    answer = conversation.direct_answer(question, cards) if cards else messages.ADAPTATION_AVAILABLE
    if context.meal == "soft":
        answer = "ลองทำ" + cards[0]["recipe_name"] + "ดูครับ" if cards else messages.SOFT_MEAL_ADAPTATION
    if adapted:
        answer += messages.ADAPTATION_ATTACHED
    if context.allergens:
        answer += " " + preferences.ALLERGY_DISCLOSURE
    return orch.remembered_reply(
        context, answer, kind="answer", citations=cards, adaptations=adapted
    )


def answer_adaptation(
    engine,
    docs: dict,
    request,
    context,
    question: str,
    text: str,
    search_text: str,
    avoid: list[str],
    allergens: list[str],
) -> dict | None:
    """Use the selected recipe to handle an ingredient swap request."""
    orch = _orchestrator()
    api = orch._api()
    source = orch.recipe_sources(request, docs, search_text, engine)
    if not source:
        title_keys = [
            key
            for title, keys in engine.keys_by_title.items()
            if len(title) >= 4 and title in text
            for key in keys
        ]
        if title_keys:
            selected = max(title_keys, key=lambda key: len(engine.documents_by_key[key]["title"]))
            source = [engine.documents_by_key[selected]]
    if source and not context.meal and not context.avoid_spicy:
        suggestion = preferences.substitution(engine, source[0], text, context)
        if suggestion:
            answer = messages.ADAPTATION_SUGGESTION_FOUND
            if allergens:
                answer += " " + preferences.ALLERGY_DISCLOSURE
            return orch.remembered_reply(
                context, answer, kind="answer", adaptations=[orch.adaptation(source[0], suggestion)]
            )
    if allergens or context.meal or context.avoid_spicy:
        return orch.remembered_reply(context, messages.RECIPE_FOUND_BUT_NOT_ADAPTABLE, pending="recipe")
    if not source:
        return orch.remembered_reply(context, messages.ASK_FOR_RECIPE_TO_ADAPT, pending="recipe")
    if not any(preferences.conflicts(engine, doc, context) for doc in source) and not avoid:
        swap = preferences.requested_swap(text)
        if not swap:
            return orch.remembered_reply(
                context,
                messages.ASK_WHICH_INGREDIENT_TO_SWAP,
                pending="recipe",
                citations=orch.cards_for(engine, source[:1]),
            )
        ingredients = rules.normalize(engine.recipe_sections(source[0])[0])
        if rules.normalize(swap[0]) not in ingredients:
            return orch.remembered_reply(
                context,
                f"ในส่วนผสมของ {source[0]['title']} ไม่พบ {swap[0]} ครับ "
                "หมายถึงวัตถุดิบตัวไหนในสูตรด้านล่าง?",
                pending="recipe",
                citations=orch.cards_for(engine, source[:1]),
            )
        try:
            suggestion = api.answer_from_recipes(
                question, source[:1], api.TyphoonChat.from_env(), swap=swap
            )
        except MissingRecipeCitation:
            return orch.remembered_reply(context, messages.ASK_FOR_SWAP_DETAILS, pending="recipe")
        except ChatError:
            return orch.remembered_reply(
                context,
                messages.NO_SUPPORTED_SWAP,
                pending="goal",
                citations=orch.cards_for(engine, source[:1]),
            )
        if suggestion["sources"]:
            return orch.remembered_reply(
                context,
                messages.ADAPTATION_SUGGESTION_INTRO,
                kind="answer",
                model=suggestion["model"],
                adaptations=[orch.adaptation(source[0], suggestion["text"])],
            )
    return None


def offline_chat_reply(
    api,
    turn,
    context,
    prior,
    search_text: str,
    avoid: list[str],
    allergens: list[str],
    avoid_spicy: bool,
) -> dict:
    """Handle chat deterministically when no external LLM provider is configured."""
    orch = _orchestrator()
    request = turn.request
    question = turn.question
    text = turn.text
    more = turn.more
    reference = turn.reference
    family = turn.family
    new_constraint = turn.new_constraint

    if text.startswith("ขอบคุณ"):
        return orch.remembered_reply(prior, messages.GREETINGS_ACKNOWLEDGEMENT, kind="answer")
    if conversation.CAPABILITIES.fullmatch(text):
        return orch.remembered_reply(
            prior, messages.HELP_INTRO, kind="answer", pending=request.pending
        )

    continuing_recipe = bool(
        request.recipe_id
        or request.pending in {"recipe", "pantry"}
        or (
            prior.last_recipe_ids
            and (reference or more or new_constraint or conversation.REFINEMENT.match(text))
        )
    )
    parsed_food_intent = rules.interpret(search_text)
    named_recipe_comparison = False
    if conversation.COMPARE.fullmatch(conversation.tidy(search_text)) and conversation.SYNTHESIS.search(
        search_text
    ):
        comparison_engine, _ = api.catalog()
        named_recipe_comparison = bool(
            conversation.explicit_comparison(comparison_engine, search_text)
        )

    needs_recipe_flow = bool(
        RECIPE_REQUEST.search(text)
        or named_recipe_comparison
        or parsed_food_intent.kinds
        or parsed_food_intent.methods
        or (
            parsed_food_intent.ingredients
            and (avoid or allergens or avoid_spicy or context.meal or re.search(r"อยากได้", text))
        )
        or avoid
        or allergens
        or avoid_spicy
    )
    if not needs_recipe_flow and not continuing_recipe:
        direct_recipe_detail = (
            conversation.is_recipe_reference(text)
            or conversation.ASK_INGREDIENTS.search(text)
            or conversation.ASK_METHOD.search(text)
        )
        if not direct_recipe_detail:
            return orch.remembered_reply(context, messages.CHAT_NOT_CONFIGURED, kind="clarify")

    if more and not (prior.topic or context.meal):
        return orch.remembered_reply(
            context, messages.ASK_FOR_DIFFERENT_INGREDIENTS, pending="goal"
        )
    if context.meal == "mild" and not (
        family or conversation.MILD_REQUEST.search(search_text) or more or new_constraint
    ):
        return orch.remembered_reply(
            context, messages.ASK_FOR_FOOD_STYLE, pending="meal", choices=messages.MILD_MEAL_CHOICES
        )

    only_constraint = re.fullmatch(
        r"(?:ขอแบบ|เอาแบบ|แล้ว|ด้วย|นะ|ได้|ไหม|มั้ย|ล่ะ|\s)*", search_text
    )
    refining = bool(
        prior.topic and (conversation.REFINEMENT.match(text) or (new_constraint and only_constraint))
    )
    if not refining and (
        not search_text
        or conversation.GENERIC_REQUEST.fullmatch(search_text)
        or search_text in {"สวัสดี", "หวัดดี", "hello", "hi"}
    ):
        if not context.meal:
            return orch.remembered_reply(context, messages.ASK_WHAT_TO_COOK, pending="goal")

    engine, docs = api.catalog()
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
        previous = [
            docs[key] for key in (request.previous_recipe_ids or prior.last_recipe_ids) if key in docs
        ]
        if len(previous) != 2:
            return orch.remembered_reply(
                context, messages.ASK_WHICH_RECIPES_TO_COMPARE, pending="recipe"
            )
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
                request = request.model_copy(
                    update={"recipe_id": api.recipe_id(engine.documents_by_key[named[0]])}
                )
            reference = True

    if request.pending == "pantry" and not (new_constraint or reference or more or context.meal):
        selected = orch.recipe_sources(request, docs, text, engine)
        if selected and not preferences.conflicts(engine, selected[0], context):
            items = conversation.pantry_items(text) or [
                term.strip()
                for term in re.split(r"กับ|และ|[,、]|\s+", text.removeprefix("มี"))
                if term.strip()
            ]
            if items and not any(
                word in text for word in ("ขอสูตร", "วิธีทำ", "อยาก", "เปลี่ยนเรื่อง")
            ):
                return pantry_reply(context, orch.cards_for(engine, selected[:1]), items)

    query = prior.topic if more else search_text
    if refining and not reference:
        query = prior.topic if only_constraint else (prior.topic + " " + search_text).strip()
        if len(query) > 500:
            return orch.remembered_reply(context, messages.ASK_FOR_INGREDIENTS, pending="goal")

    requested_count = focused_utils.extract_requested_count(query)
    count = 1 if more else (requested_count or conversation.lookup_topic(query)[1] or 1)
    if not (more or reference or comparing_previous):
        context = context.model_copy(update={"shown": [], "last_recipe_ids": [], "topic": query})
    elif not context.topic and query:
        context = context.model_copy(update={"topic": query})

    search_for_adaptation = re.sub(r"แทน(?:การ|เอาไป|ที่จะ|ไป)", "", search_text)
    if any(term in search_for_adaptation for term in ("แทน", "ปรับสูตร", "ดัดแปลง", "เปลี่ยนส่วนผสม")):
        reply = answer_adaptation(
            engine, docs, request, context, question, text, search_text, avoid, allergens
        )
        if reply is not None:
            return reply

    if context.meal:
        if reference:
            eligible = {
                key
                for key, changes in preferences.meal_options(
                    engine, None, "", context, request.category
                )
                if not changes
            }
            selected = [
                doc
                for doc in orch.recipe_sources(request, docs, search_text, engine)
                if doc["recipe_key"] in eligible
            ]
            if selected:
                cards = orch.cards_for(engine, selected)
                answer = conversation.direct_answer(question, cards)
                if allergens:
                    answer += " " + preferences.ALLERGY_DISCLOSURE
                return orch.remembered_reply(context, answer, kind="answer", citations=cards)
        meal_query = prior.topic if more else search_text
        return answer_with_meal_options(engine, question, meal_query, request, context, count, more)

    if reference:
        sources = orch.recipe_sources(request, docs, search_text, engine)
        if not sources:
            previous = [
                docs[key]
                for key in (request.previous_recipe_ids or prior.last_recipe_ids)
                if key in docs
            ]
            context = context.model_copy(update={"detail_question": question})
            return orch.remembered_reply(
                context,
                messages.ASK_WHICH_RECIPE,
                pending="recipe",
                choices=[f"ขอวิธีทำ{doc['title']}" for doc in previous],
            )
    else:
        sources = comparison
        if sources:
            count = len(sources)
        if not sources:
            if not query:
                return orch.remembered_reply(context, messages.ASK_FOR_RECIPE_STYLE, pending="goal")
            hits = (
                api.find_documents(engine, query, request.category, 20, meal_type=request.meal_type)
                if request.meal_type
                else api.find_documents(engine, query, request.category, 20)
            )
            sources = [engine.documents_by_key[key] for key, _ in hits]
            limit = conversation.TIME_LIMIT.search(query)
            if limit:
                sources = [doc for doc in sources if conversation.fits_time(doc["body"], limit)]
                if not sources:
                    return orch.remembered_reply(
                        context, messages.NO_VERIFIED_TIME_MATCH, pending="relax_time"
                    )
            terms = conversation.pantry_items(query)
            if terms:
                sources = [
                    doc
                    for doc in sources
                    if conversation.uses_items(engine.sections_by_key[doc["recipe_key"]][0], terms)
                ]

    blocked_sources = [doc for doc in sources if preferences.conflicts(engine, doc, context)]
    sources = [
        doc
        for doc in sources
        if doc not in blocked_sources
        and api.matches_meal_type(doc, request.meal_type)
        and (not request.category or doc["category"] == request.category)
        and (not more or api.recipe_id(doc) not in prior.shown)
    ][:count]
    if not sources:
        answer = messages.NO_MORE_MATCHING_RECIPES if more else messages.NO_MATCHING_RECIPE
        items = conversation.pantry_items(query)
        if len(items) > 1:
            answer = f"ยังไม่พบสูตรที่ใช้{'กับ'.join(items)}ด้วยกันครับ อยากให้ผมหาสูตรที่ใช้ตัวไหนก่อน?"
        if blocked_sources:
            answer = messages.RECIPE_CONFLICTS_WITH_LIMITS
        if allergens:
            answer += " " + preferences.ALLERGY_DISCLOSURE
        return orch.remembered_reply(context, answer, pending="goal")

    if comparison:
        if len(sources) != 2:
            return orch.remembered_reply(
                context, messages.SELECTED_RECIPES_CONFLICT, pending="recipe"
            )
        cards = orch.cards_for(engine, sources)
        answer, model = api.compare_cards(question, cards, None)
        if allergens:
            answer += "\n" + preferences.ALLERGY_DISCLOSURE
        return orch.remembered_reply(context, answer, model=model, kind="answer", citations=cards)

    if conversation.ASK_MISSING.search(text) and len(sources) == 1:
        cards = orch.cards_for(engine, sources)
        items = conversation.pantry_items(prior.topic)
        if not items:
            return orch.remembered_reply(
                context, messages.ASK_FOR_PANTRY, pending="pantry", citations=cards
            )
        return pantry_reply(context, cards, items)

    if conversation.ASK_WHY.fullmatch(text) and len(sources) == 1:
        cards = orch.cards_for(engine, sources)
        doc = sources[0]
        terms = conversation.pantry_items(prior.topic)
        ingredients = engine.sections_by_key[doc["recipe_key"]][0]
        matches = [item for item in terms if conversation.uses_items(ingredients, [item])]
        reason = (
            f"เพราะสูตร{doc['title']}ใช้{'กับ'.join(matches)}ที่คุณบอกว่ามีครับ"
            if matches
            else f"ผมเลือก{doc['title']}จากคำขอก่อนหน้าครับ " + cards[0]["intro"]
        )
        return orch.remembered_reply(context, reason, kind="answer", citations=cards)

    cards = orch.cards_for(engine, sources)
    answer = conversation.direct_answer(question, cards)
    if requested_count and len(cards) < requested_count:
        answer += f" พบสูตรที่ตรงครบ {len(cards)} สูตรครับ"
    if allergens:
        answer += " " + preferences.ALLERGY_DISCLOSURE
    return orch.remembered_reply(context, answer, kind="answer", citations=cards)
