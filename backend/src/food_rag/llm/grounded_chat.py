"""Generate recipe answers from server-selected sources."""

from __future__ import annotations

import json
import logging
import re

from ..providers.typhoon import ChatError, ChatProvider, MissingRecipeCitation, TyphoonChat
from .prompts import (
    ADAPTATION_PROMPT,
    CHAT_ROUTE_REVIEW_PROMPT,
    CHAT_ROUTER_PROMPT,
    COMPARISON_PROMPT,
    CONTEXT_CLASSIFIER_PROMPT,
    ROUTE_REPAIR_INSTRUCTION,
    ROUTE_REVIEW_REPAIR_INSTRUCTION,
    SELECTED_RECIPE_HEADER,
    SYSTEM_PROMPT,
    UNSAFE_CLAIM_RETRY_INSTRUCTION,
    build_adaptation_question,
    build_answer_system_prompt,
    build_json_repair_request,
    build_pantry_instruction,
    build_recommendation_question,
    build_recommendation_selection_instruction,
    build_recipe_context,
    build_review_system_prompt,
)
from .validators import (
    ADAPTATION_REQUEST,
    CITATION,
    HAN_CHARACTER,
    MAX_RECIPES,
    adaptation_text,
    exact_single_source_line,
    json_object,
    pantry_answer_is_supported,
    quantity_strings,
    sanitize_answer_claims,
    validate_answer_payload,
)

MAX_CONTEXT_CHARACTERS = 12000
logger = logging.getLogger("uvicorn.error")

__all__ = [
    "ChatError",
    "ChatProvider",
    "MissingRecipeCitation",
    "TyphoonChat",
    "answer_from_recipes",
    "chat_messages",
    "classify_conversation_context",
    "compare_cards",
    "comparison_lines",
    "conversational_recipe_answer",
    "json_object",
    "pantry_answer_is_supported",
    "plan_conversation",
    "quantity_strings",
    "review_general_route",
]


def chat_messages(system: str, history: list, question: str) -> list[dict]:
    messages = [{"role": "system", "content": system}]
    for turn in history[-6:]:
        if turn.question.strip():
            messages.append({"role": "user", "content": turn.question.strip()[:1500]})
        if turn.answer.strip():
            messages.append({"role": "assistant", "content": turn.answer.strip()[:2000]})
    messages.append({"role": "user", "content": question})
    return messages


def _plan_conversation_once(question, history, provider, *, repair: bool = False) -> dict:
    system = CHAT_ROUTER_PROMPT
    if repair:
        system += "\n" + ROUTE_REPAIR_INSTRUCTION
    result = provider.generate(chat_messages(system, history, question))
    decision = json_object(result["text"])
    route = decision.get("route")
    context_mode = decision.get("context_mode", "continue")
    retain_type = decision.get("retain_type", False)
    exclude_previous = decision.get("exclude_previous", False)
    if context_mode not in {"new", "continue"} or not isinstance(retain_type, bool):
        raise ChatError("อ่านบริบทการสนทนาไม่สำเร็จ")
    if not isinstance(exclude_previous, bool):
        raise ChatError("อ่านคำขอเมนูเพิ่มเติมไม่สำเร็จ")
    context_complete = (
        "context_mode" in decision
        and "retain_type" in decision
        and (route != "search" or "exclude_previous" in decision)
    )
    if route == "general":
        return {
            "route": "general",
            "model": result.get("model"),
            "context_mode": context_mode,
            "retain_type": retain_type,
            "_context_complete": context_complete,
        }
    value = decision.get("query")
    if route not in {"general", "search", "followup"} or not isinstance(value, str) or not value.strip():
        raise ChatError("ผู้ช่วยแยกคำถามไม่สำเร็จ")
    if len(value) > 500:
        raise ChatError("ผลแยกคำถามยาวเกินกำหนด")
    user_evidence = "\n".join([*(turn.question for turn in history[-6:]), question])
    if not quantity_strings(value) <= quantity_strings(user_evidence):
        raise ChatError("คำค้นมีปริมาณหรือเวลาที่ผู้ใช้ไม่ได้ระบุ")
    nutrition = decision.get("needs_nutrition", False)
    if not isinstance(nutrition, bool):
        raise ChatError("อ่านเงื่อนไขโภชนาการไม่สำเร็จ")
    adaptation = decision.get("needs_adaptation") if route == "followup" else False
    if route == "followup" and adaptation is None:
        adaptation = bool(ADAPTATION_REQUEST.search(question))
    if isinstance(adaptation, str) and adaptation.strip().casefold() in {"true", "false"}:
        adaptation = adaptation.strip().casefold() == "true"
    if not isinstance(adaptation, bool):
        raise ChatError("อ่านคำขอปรับสูตรไม่สำเร็จ")
    search_type = decision.get("search_type", "standard")
    if search_type not in {"standard", "simple"}:
        raise ChatError("อ่านประเภทการค้นไม่สำเร็จ")
    return {
        "route": route,
        "query": value.strip(),
        "model": result.get("model"),
        "needs_nutrition": nutrition,
        "needs_adaptation": adaptation,
        "exclude_previous": exclude_previous,
        "search_type": search_type,
        "context_mode": context_mode,
        "retain_type": retain_type,
        "_context_complete": context_complete,
    }


def classify_conversation_context(question, history, provider) -> dict | None:
    """Assess the relationship to prior turns without treating them as active messages."""
    if not history:
        return None
    turns = [{"user": turn.question[:1500], "assistant": turn.answer[:2000]} for turn in history[-6:]]
    content = json.dumps({"previous_turns": turns, "latest_message": question}, ensure_ascii=False)
    try:
        value = json_object(
            provider.generate(
                [{"role": "system", "content": CONTEXT_CLASSIFIER_PROMPT}, {"role": "user", "content": content}]
            )["text"]
        )
        if value.get("relation") not in {"new", "continue"}:
            return None
        alternative = value.get("alternative")
        retain_type = value.get("retain_type")
        return {
            "relation": value["relation"],
            "alternative": alternative if isinstance(alternative, bool) else False,
            "retain_type": retain_type if isinstance(retain_type, bool) else False,
        }
    except ChatError:
        return None


def plan_conversation(question, history, provider) -> dict:
    """Retry one malformed or incomplete routing response before failing closed."""
    for attempt in range(2):
        try:
            decision = _plan_conversation_once(question, history, provider, repair=bool(attempt))
            context_complete = decision.pop("_context_complete", False)
            context_decision = (
                classify_conversation_context(question, history, provider)
                if history and not context_complete
                else None
            )
            if history:
                logger.info(
                    "chat_routing context=%s",
                    "combined" if context_complete else "separate_fallback",
                )
            if context_decision:
                relation = context_decision["relation"]
                decision["context_mode"] = relation
                decision["retain_type"] = relation == "continue" and context_decision["retain_type"]
                if relation == "continue" and context_decision["alternative"] and decision["route"] == "search":
                    decision["exclude_previous"] = True
                if relation == "new" and decision["route"] == "followup":
                    decision.update(
                        route="search", query=question, needs_adaptation=False, exclude_previous=False
                    )
            elif context_complete:
                decision["retain_type"] = (
                    decision["context_mode"] == "continue" and decision["retain_type"]
                )
                if decision["context_mode"] == "new" and decision["route"] == "followup":
                    decision.update(
                        route="search", query=question, needs_adaptation=False, exclude_previous=False
                    )
            return decision
        except ChatError:
            if attempt:
                raise


def _review_general_route_once(question, history, provider, *, repair: bool = False) -> dict:
    """Confirm the route and write the final answer in the existing second call."""
    system = CHAT_ROUTE_REVIEW_PROMPT
    if repair:
        system += "\n" + ROUTE_REVIEW_REPAIR_INSTRUCTION
    result = provider.generate(chat_messages(system, history, question))
    decision = json_object(result["text"])
    if decision.get("route") not in {"general", "search"}:
        raise ChatError("ตรวจประเภทคำถามไม่สำเร็จ")
    if decision["route"] == "general":
        answer = decision.get("answer")
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 4000:
            raise ChatError("ตรวจคำตอบทั่วไปไม่สำเร็จ")
        user_text = "\n".join([*(turn.question for turn in history[-6:]), question])
        if set(HAN_CHARACTER.findall(answer)) - set(HAN_CHARACTER.findall(user_text)):
            raise ChatError("คำตอบมีอักษรต่างภาษาที่ไม่ได้อยู่ในคำถาม")
        return {"route": "general", "answer": answer.strip(), "model": result.get("model")}

    query = decision.get("query")
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ChatError("อ่านคำค้นจากการตรวจซ้ำไม่สำเร็จ")
    user_evidence = "\n".join([*(turn.question for turn in history[-6:]), question])
    if not quantity_strings(query) <= quantity_strings(user_evidence):
        raise ChatError("คำค้นมีปริมาณหรือเวลาที่ผู้ใช้ไม่ได้ระบุ")
    if not isinstance(decision.get("needs_nutrition", False), bool):
        raise ChatError("อ่านเงื่อนไขโภชนาการจากการตรวจซ้ำไม่สำเร็จ")
    if decision.get("search_type", "standard") not in {"standard", "simple"}:
        raise ChatError("อ่านประเภทการค้นจากการตรวจซ้ำไม่สำเร็จ")
    if not isinstance(decision.get("exclude_previous", False), bool):
        raise ChatError("อ่านคำขอทางเลือกจากการตรวจซ้ำไม่สำเร็จ")
    if decision.get("context_mode", "continue") not in {"new", "continue"}:
        raise ChatError("อ่านบริบทจากการตรวจซ้ำไม่สำเร็จ")
    return decision


def review_general_route(question, history, provider) -> dict:
    for attempt in range(2):
        try:
            return _review_general_route_once(question, history, provider, repair=bool(attempt))
        except ChatError:
            if attempt:
                raise


def _pack_recipe_passages(documents: list[dict], *, require_evidence: bool):
    sources: dict[str, dict] = {}
    passages: list[str] = []
    source_lines: dict[str, dict[int, str]] = {}
    remaining = 30000
    for document in documents[:20]:
        label = f"S{len(sources) + 1}"
        body = document["body"].strip()[:1200]
        lines = {number: line.strip() for number, line in enumerate(body.splitlines(), 1) if line.strip()}
        numbered_body = (
            "\n".join(f"{number}: {line}" for number, line in lines.items())
            if require_evidence
            else body
        )
        passage = f"[{label}] {document['title']}\n{numbered_body}"
        if len(passage) > remaining:
            break
        sources[label] = document
        source_lines[label] = lines
        passages.append(passage)
        remaining -= len(passage)
    return sources, passages, source_lines


def conversational_recipe_answer(
    question,
    history,
    documents,
    provider,
    *,
    adaptation: bool = False,
    require_evidence: bool = False,
    require_source: bool = False,
    allergy_sensitive: bool = False,
    allergen_patterns=(),
    source_only: bool = False,
    health_sensitive: bool = False,
    recommendation_count: int | None = None,
    available_ingredients=(),
) -> dict:
    """Let the model select from retrieved recipes while keeping source IDs server-side."""
    sources, passages, source_lines = _pack_recipe_passages(
        documents, require_evidence=require_evidence
    )
    review_input = build_recipe_context(question, passages)
    system, evidence_instruction = build_answer_system_prompt(
        allergy_sensitive=allergy_sensitive,
        require_evidence=require_evidence,
        require_source=require_source,
    )
    pantry_instruction = (
        build_pantry_instruction(
            available_ingredients,
            recommendation=recommendation_count is not None,
        )
        if available_ingredients
        else ""
    )
    selection_instruction = (
        build_recommendation_selection_instruction(recommendation_count)
        if recommendation_count is not None
        else ""
    )
    system += selection_instruction + pantry_instruction

    reviewing = False
    failures = 0
    while failures < 2:
        result = provider.generate(chat_messages(system, history, review_input))
        try:
            payload = json_object(result["text"])
            labels = validate_answer_payload(
                payload,
                sources,
                source_lines,
                require_evidence=require_evidence,
                require_source=require_source,
                source_only=source_only,
                recommendation_count=recommendation_count,
                available_ingredients=available_ingredients,
            )
        except ChatError:
            failures += 1
            if failures == 2:
                raise
            review_input += build_json_repair_request(
                require_evidence=require_evidence,
                recommendation_count=recommendation_count,
            )
            continue

        if source_only and labels:
            return {
                "text": "",
                "model": result.get("model"),
                "sources": [(label, sources[label]) for label in labels],
            }

        answer, invalid_reasons = sanitize_answer_claims(
            payload["answer"],
            labels,
            sources,
            adaptation=adaptation,
            allergy_sensitive=allergy_sensitive,
            allergen_patterns=allergen_patterns,
            health_sensitive=health_sensitive,
        )
        if not invalid_reasons:
            if require_evidence and labels and not reviewing:
                if exact_single_source_line(answer, labels, source_lines):
                    logger.info("chat_review_skipped reason=exact_source_line")
                    return {
                        "text": answer,
                        "model": result.get("model"),
                        "sources": [(label, sources[label]) for label in labels],
                    }
                selected = {label: sources[label] for label in labels}
                selected_passages = [
                    f"[{label}] {doc['title']}\n"
                    + "\n".join(f"{number}: {line}" for number, line in source_lines[label].items())
                    for label, doc in selected.items()
                ]
                review_input = question + SELECTED_RECIPE_HEADER + "\n\n".join(selected_passages)
                system = (
                    build_review_system_prompt(evidence_instruction, allergy_sensitive=allergy_sensitive)
                    + selection_instruction
                    + pantry_instruction
                )
                sources = selected
                reviewing = True
                continue
            return {
                "text": answer,
                "model": result.get("model"),
                "sources": [(label, sources[label]) for label in labels],
            }

        failures += 1
        logger.info("chat_validation_retry reason=%s", ",".join(invalid_reasons))
        if failures < 2:
            review_input += UNSAFE_CLAIM_RETRY_INSTRUCTION
    raise ChatError("คำตอบมีข้อความที่ไม่ผ่านการตรวจหลักฐานหรือความปลอดภัย")


def comparison_lines(card: dict) -> list[str]:
    return [
        line.strip().lstrip("- ")
        for section in ("instructions", "ingredients")
        for line in card[section].splitlines()
        if line.strip()
    ][:50]


def compare_cards(question: str, cards: list[dict], provider=None) -> tuple[str, str | None]:
    """Render only lines from each cited recipe, including when the model is unavailable."""
    choices = {card["label"]: comparison_lines(card) for card in cards}
    selected = None
    model = None
    if provider and all(choices.values()):
        sources = [
            "\n".join(
                [
                    f"[{c['label']}] {c['recipe_name']}",
                    *(f"{i}. {line}" for i, line in enumerate(choices[c["label"]], 1)),
                ]
            )
            for c in cards
        ]
        try:
            result = provider.generate(
                [
                    {"role": "system", "content": COMPARISON_PROMPT},
                    {"role": "user", "content": question + "\n\n" + "\n\n".join(sources)},
                ]
            )
            parsed = json_object(result["text"])
            if parsed.keys() == choices.keys() and all(
                isinstance(ids, list)
                and 1 <= len(ids) <= 2
                and all(type(i) is int and 1 <= i <= len(choices[label]) for i in ids)
                and len(set(ids)) == len(ids)
                for label, ids in parsed.items()
            ):
                selected, model = parsed, result["model"]
        except (ValueError, ChatError):
            pass

    replies = []
    for card in cards:
        label = card["label"]
        if selected:
            lines = [choices[label][i - 1] for i in sorted(selected[label])]
        elif re.search(r"วัตถุดิบ|ส่วนผสม", question):
            lines = [line.strip().lstrip("- ") for line in card["ingredients"].splitlines() if line.strip()][:3]
        else:
            lines = choices[label][:2]
        excerpt = " ".join(lines) or "สูตรไม่ได้ระบุรายละเอียดส่วนนี้"
        replies.append(f"{card['recipe_name']} — {excerpt} [{label}]")
    return "\n\n".join(replies), model


def answer_from_recipes(question, documents, provider, *, swap=None, recommendation: bool = False) -> dict:
    sources: dict[str, dict] = {}
    passages: list[str] = []
    remaining = MAX_CONTEXT_CHARACTERS
    for document in documents[:MAX_RECIPES]:
        label = f"S{len(sources) + 1}"
        passage = f"[{label}] {document['title']}\n{document['body'].strip()}"
        if len(passage) > remaining:
            continue
        sources[label] = document
        passages.append(passage)
        remaining -= len(passage) + 2
    if not passages:
        return {
            "text": "ยังไม่มีสูตรที่ยืนยันได้สำหรับคำถามนี้ ลองระบุชื่อเมนู วัตถุดิบ หรือวิธีปรุงเพิ่มเติมครับ",
            "model": None,
            "usage": None,
            "sources": [],
        }

    evidence = "\n\n".join(passages)
    if swap:
        original, replacement = swap
        question = build_adaptation_question(original, replacement, question)
    if recommendation:
        question = build_recommendation_question(question)
    result = provider.generate(
        [
            {"role": "system", "content": ADAPTATION_PROMPT if swap else SYSTEM_PROMPT},
            {"role": "user", "content": f"คำถามผู้ใช้\n{question}\n\nสูตรอ้างอิง\n{evidence}"},
        ]
    )
    if swap:
        return {**result, "text": adaptation_text(result, swap), "sources": [("S1", sources["S1"])]}
    if recommendation:
        lines = [line.strip() for line in result["text"].splitlines() if line.strip()]
        unsupported_recommendation = re.search(
            r"(?:แทน(?:ได้|ด้วย|กัน)|ใช้.+แทน|ไม่ต้องมี.+(?:เพิ่ม|อื่น)|"
            r"ไม่ต้องใช้.+เพิ่ม|มี.*(?:พอ|ครบ)|แค่มี)",
            result["text"],
        )
        has_invalid_lines = any(len(line) > 250 or not CITATION.search(line) for line in lines)
        if len(lines) > len(sources) or has_invalid_lines or unsupported_recommendation:
            raise MissingRecipeCitation("คำแนะนำมีรายละเอียดที่ยังตรวจสอบไม่ได้")

    cited = list(dict.fromkeys(CITATION.findall(result["text"])))
    if not cited or any(label not in sources for label in cited):
        raise MissingRecipeCitation("คำตอบไม่มีแหล่งอ้างอิงที่ตรวจสอบได้")
    for line in result["text"].splitlines():
        quantities = quantity_strings(line)
        if quantities:
            labels = CITATION.findall(line) or (cited if len(cited) == 1 else [])
            supported = {v for label in labels for v in quantity_strings(sources[label]["body"])}
            if not quantities <= supported:
                raise MissingRecipeCitation("ปริมาณ เวลา หรืออุณหภูมิไม่มีหลักฐานในสูตรที่อ้าง")
    return {**result, "sources": [(label, sources[label]) for label in cited]}
