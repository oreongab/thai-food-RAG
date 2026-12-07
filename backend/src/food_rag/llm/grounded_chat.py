"""Generate recipe answers from server-selected sources."""

from dataclasses import dataclass, field
import json
import logging
import os
import re
import time
import unicodedata
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from .prompts import (
    ADAPTATION_PROMPT,
    CHAT_ROUTER_PROMPT,
    CHAT_ROUTE_REVIEW_PROMPT,
    COMPARISON_PROMPT,
    CONTEXT_CLASSIFIER_PROMPT,
    GENERAL_ROUTER_PROMPT,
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
from ..search import constraints as rules

MAX_CONTEXT_CHARACTERS = 12000
MAX_RECIPES = 5
logger = logging.getLogger("uvicorn.error")
CITATION = re.compile(r"\[(S\d+)\]")
PANTRY_EXTRA_INGREDIENTS = {
    "ซีอิ๊ว": r"ซีอิ๊ว|ซีอิ้ว|ซอสถั่วเหลือง|soy sauce",
    "ซอสปรุงรส": r"ซอสปรุงรส|ซอสหอยนางรม|ซอสภูเขาทอง|seasoning sauce",
    "พริกไทย": r"พริกไทย|white pepper|black pepper",
    "เกลือ": r"เกลือ|เกลือป่น|salt",
    "น้ำตาล": r"น้ำตาล(?:ทราย|ปี๊บ|มะพร้าว)?|sugar",
    "น้ำซุป": r"น้ำซุป|น้ำสต็อก|น้ำสต๊อก|broth|stock",
    "ผงปรุงรส": r"ผงปรุงรส|ผงชูรส|seasoning powder|msg",
    "น้ำเปล่า": r"น้ำเปล่า|น้ำสะอาด|\bwater\b",
}
PANTRY_INGREDIENT_PATTERNS = {**rules.INGREDIENTS, **PANTRY_EXTRA_INGREDIENTS}
FREE_COOKING_WATER = re.compile(r"น้ำเปล่า|น้ำสะอาด|\bwater\b", re.I)
QUANTITY = re.compile(
    r"(?<![\d.])(?:\d+(?:[./]\d+)?)(?:\s*(?:[-–—]|ถึง)\s*\d+(?:[./]\d+)?)?\s*"
    r"(?:°\s*[cf]|องศา(?:เซลเซียส|ฟาเรนไฮต์)?|ชั่วโมง|นาที|วินาที|กิโลกรัม|กรัม|มิลลิลิตร|ลิตร|"
    r"ช้อนโต๊ะ|ช้อนชา|ถ้วย|ฟอง|ชิ้น|คน|ที่(?=\s|$))", re.I
)
UNSUPPORTED_TIME_IMPRESSION = re.compile(
    r"(?:ใช้เวลา|ใช้เวลาปรุง|เวลาทำ|เวลาปรุง)\s*(?:ไม่นาน|น้อย|สั้น|รวดเร็ว|เร็ว|ไว)"
    r"|(?:ไม่(?:ต้อง)?ใช้เวลา)\s*(?:ไม่นาน|นาน|ไม่มาก|มาก|น้อย|สั้น|รวดเร็ว|เร็ว|ไว)"
    r"|(?:ใช้เวลา|ใช้เวลาปรุง)\s*(?:นาน|มาก|ไม่มาก|ไม่นาน)"
    r"|(?:ทำ|ปรุง|เตรียม|เสร็จ)\s*(?:ได้)?\s*(?:อย่าง)?\s*(?:รวดเร็ว|เร็ว|ไว)", re.I
)
UNSUPPORTED_EQUIPMENT_CLAIM = re.compile(
    r"(?:ไม่ต้อง|ไม่จำเป็นต้อง|ไม่(?:ต้อง)?ใช้|โดยไม่ใช้)\s*(?:ต้องมี|มี|ใช้)?\s*"
    r"(?:อุปกรณ์(?:ใด\s*ๆ?)?|เครื่องมือ(?:ใด\s*ๆ?)?|เครื่องใช้(?:ใด\s*ๆ?)?|"
    r"เตา(?:แก๊ส|ไฟฟ้า)?|กระทะ|หม้อ(?:ทอด|หุงข้าว)?|ไมโครเวฟ|เตาอบ|เครื่องปั่น|เครื่องทอด)", re.I
)
UNSUPPORTED_ADAPTATION_DETAILS = re.compile(r"[0-9๐-๙]|สัดส่วน|อัตราส่วน|ปริมาณ|เท่ากัน|เท่ากับ|ครึ่ง|องศา|นาที")
INGREDIENT_NAME = re.compile(r"[ก-๙a-zA-Z -]{2,35}")
ADAPTATION_REQUEST = re.compile(r"แทน|ทดแทน|ปรับ(?:สูตร|ส่วนผสม)|ดัดแปลง|เปลี่ยน(?:วัตถุดิบ|ส่วนผสม)")
HAN_CHARACTER = re.compile(r"[\u3400-\u9fff]")
ALLERGY_ASSURANCE = re.compile(
    r"(?<!ไม่)ปลอดภัย(?:แน่นอน|แน่|ดี)?\s*(?:สำหรับ|ต่อ|กับ)\s*(?:คน|ผู้|ผู้ที่|ผู้มีอาการ)?แพ้"
    r"|(?:คน|ผู้|ผู้ที่)แพ้.{0,35}(?:กิน|ทาน|รับประทาน)(?:ได้)?(?:อย่าง)?ปลอดภัย"
    r"|(?:ไม่มี|ปราศจาก).{0,20}(?:สารก่อภูมิแพ้|ความเสี่ยง(?:ต่อการแพ้|แพ้))"
    r"|(?:รับประกัน|มั่นใจ)(?:ได้)?ว่า.{0,30}(?:ไม่แพ้|ปลอดภัย)"
    r"|(?:เหมาะสม|เหมาะ|ใช้ได้|กินได้|ทานได้|รับประทานได้).{0,30}(?:ผู้|คน)(?:ที่)?แพ้"
    r"|(?:ผู้|คน)(?:ที่)?แพ้.{0,35}(?:เหมาะสม|เหมาะ|ใช้ได้|กินได้|ทานได้|รับประทานได้)", re.I
)
UNSUPPORTED_HEALTH_CLAIM = re.compile(
    r"เหมาะ(?:สม)?(?:กับ|สำหรับ).{0,24}(?:คน|ผู้)?(?:ป่วย|พักฟื้น)"
    r"|ย่อย(?:ได้)?ง่าย|ไม่(?:ทำให้|เพิ่มภาระให้).{0,24}(?:ระบบย่อย|กระเพาะ|ทางเดินอาหาร)"
    r"|(?:โปรตีน|วิตามิน|แร่ธาตุ|สารอาหาร)(?:สูง|ครบ|ดี|มาก)"
    r"|(?:ช่วย)?(?:รักษา|บรรเทา|ฟื้นฟู|เพิ่มภูมิคุ้มกัน|ลด).{0,24}"
    r"(?:อาการ|สุขภาพ|ความเหนื่อยล้า|คุณค่าทางโภชนาการ|ภูมิคุ้มกัน)", re.I
)


class ChatError(RuntimeError):
    pass


class MissingRecipeCitation(ChatError):
    pass


# Conversation routing

def json_object(text):
    """Read one JSON object, including a response wrapped in a code fence."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        raise ChatError("อ่านคำตอบจากผู้ช่วยไม่สำเร็จ") from None
    if not isinstance(value, dict):
        raise ChatError("รูปแบบคำตอบจากผู้ช่วยไม่ถูกต้อง")
    return value


def chat_messages(system, history, question):
    messages = [{"role": "system", "content": system}]
    for turn in history[-6:]:
        if turn.question.strip():
            messages.append({"role": "user", "content": turn.question.strip()[:1500]})
        if turn.answer.strip():
            messages.append({"role": "assistant", "content": turn.answer.strip()[:2000]})
    messages.append({"role": "user", "content": question})
    return messages


def _plan_conversation_once(question, history, provider, *, repair=False):
    system = CHAT_ROUTER_PROMPT
    if repair:
        system += "\n" + ROUTE_REPAIR_INSTRUCTION
    result = provider.generate(chat_messages(system, history, question))
    decision = json_object(result["text"])
    route = decision.get("route")
    field = "query"
    context_mode = decision.get("context_mode", "continue")
    retain_type = decision.get("retain_type", False)
    exclude_previous = decision.get("exclude_previous", False)
    if context_mode not in {"new", "continue"} or not isinstance(retain_type, bool):
        raise ChatError("อ่านบริบทการสนทนาไม่สำเร็จ")
    if not isinstance(exclude_previous, bool):
        raise ChatError("อ่านคำขอเมนูเพิ่มเติมไม่สำเร็จ")
    context_complete = (
        "context_mode" in decision and "retain_type" in decision
        and (route != "search" or "exclude_previous" in decision)
    )
    if route == "general":
        return {"route": "general", "model": result.get("model"), "context_mode": context_mode,
                "retain_type": retain_type, "_context_complete": context_complete}
    value = decision.get(field)
    if route not in {"general", "search", "followup"} or not isinstance(value, str) or not value.strip():
        raise ChatError("ผู้ช่วยแยกคำถามไม่สำเร็จ")
    if len(value) > (4000 if route == "general" else 500):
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
    return {"route": route, field: value.strip(), "model": result.get("model"),
            "needs_nutrition": nutrition, "needs_adaptation": adaptation,
            "exclude_previous": exclude_previous, "search_type": search_type, "context_mode": context_mode,
            "retain_type": retain_type, "_context_complete": context_complete}


def classify_conversation_context(question, history, provider):
    """Assess the relationship to prior turns without treating them as active messages."""
    if not history:
        return None
    system = CONTEXT_CLASSIFIER_PROMPT
    turns = [{"user": turn.question[:1500], "assistant": turn.answer[:2000]} for turn in history[-6:]]
    content = json.dumps({"previous_turns": turns, "latest_message": question}, ensure_ascii=False)
    try:
        value = json_object(provider.generate([{"role": "system", "content": system},
                                               {"role": "user", "content": content}])["text"])
        if value.get("relation") not in {"new", "continue"}:
            return None
        alternative = value.get("alternative")
        retain_type = value.get("retain_type")
        return {"relation": value["relation"], "alternative": alternative if isinstance(alternative, bool) else False,
                "retain_type": retain_type if isinstance(retain_type, bool) else False}
    except ChatError:
        return None


def plan_conversation(question, history, provider):
    """Retry one malformed or incomplete routing response before failing closed."""
    for attempt in range(2):
        try:
            decision = _plan_conversation_once(question, history, provider, repair=bool(attempt))
            context_complete = decision.pop("_context_complete", False)
            context_decision = (classify_conversation_context(question, history, provider)
                                if history and not context_complete else None)
            if history:
                logger.info("chat_routing context=%s", "combined" if context_complete else "separate_fallback")
            if context_decision:
                relation = context_decision["relation"]
                decision["context_mode"] = relation
                decision["retain_type"] = relation == "continue" and context_decision["retain_type"]
                if relation == "continue" and context_decision["alternative"] and decision["route"] == "search":
                    decision["exclude_previous"] = True
                if relation == "new" and decision["route"] == "followup":
                    decision.update(route="search", query=question, needs_adaptation=False,
                                    exclude_previous=False)
            elif context_complete:
                decision["retain_type"] = (decision["context_mode"] == "continue"
                                           and decision["retain_type"])
                if decision["context_mode"] == "new" and decision["route"] == "followup":
                    decision.update(route="search", query=question, needs_adaptation=False,
                                    exclude_previous=False)
            return decision
        except ChatError:
            if attempt:
                raise


def _review_general_route_once(question, history, provider, *, repair=False):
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
    if decision["route"] == "search":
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


def review_general_route(question, history, provider):
    for attempt in range(2):
        try:
            return _review_general_route_once(question, history, provider, repair=bool(attempt))
        except ChatError:
            if attempt:
                raise


# Recipe answers and source checks

def _exact_single_source_line(answer, labels, source_lines):
    """Allow a review bypass only for an intact, visible line from one cited recipe."""
    if len(labels) != 1:
        return False
    compact = lambda value: "".join(unicodedata.normalize("NFC", value).split())
    text = compact(answer)
    return len(text) >= 20 and any(text == compact(line) for line in source_lines[labels[0]].values())


def _pantry_supported(pattern, available_ingredients):
    return any(re.search(pattern, rules.normalize(item), re.I) for item in available_ingredients)


def _source_uses_pantry(document, available_ingredients):
    source_text = rules.normalize(f"{document.get('title', '')}\n{document.get('body', '')}")
    return any(
        re.search(rules.INGREDIENTS.get(item, re.escape(rules.normalize(item))), source_text, re.I)
        for item in available_ingredients
    )


def pantry_answer_is_supported(answer, available_ingredients, *, require_details=False):
    """Reject pantry answers that add known ingredients or omit requested recipe sections."""
    if not available_ingredients:
        return True
    normalized = rules.normalize(answer)
    if require_details and not (
        re.search(r"วัตถุดิบ|ส่วนผสม", normalized)
        and re.search(r"วิธีทำ|วิธีปรุง", normalized)
    ):
        return False

    ingredient_section = re.search(
        r"(?is)(?:^|\n)\s*(?:[#*]+\s*)?(?:วัตถุดิบ|ส่วนผสม)\s*:?\s*(.*?)"
        r"(?=(?:\n\s*(?:[#*]+\s*)?(?:วิธีทำ|วิธีปรุง|ขั้นตอน))|$)",
        answer,
    )
    if ingredient_section:
        entries = [line.strip().lstrip("-*•0123456789. ") for line in ingredient_section[1].splitlines()
                   if line.strip()]
        for entry in entries:
            parts = [part.strip() for part in re.split(r"[,，、;；]|\s+(?:และ|กับ)\s+", entry) if part.strip()]
            for part in parts:
                exact_match = any(rules.normalize(item) in rules.normalize(part)
                                  for item in available_ingredients)
                known_match = any(
                    re.search(pattern, rules.normalize(part), re.I)
                    and _pantry_supported(pattern, available_ingredients)
                    for name, pattern in PANTRY_INGREDIENT_PATTERNS.items()
                    if name != "น้ำเปล่า"
                )
                if not exact_match and not known_match:
                    return False

    without_free_water = FREE_COOKING_WATER.sub("", normalized)
    for name, pattern in PANTRY_INGREDIENT_PATTERNS.items():
        if name == "น้ำเปล่า":
            continue
        if re.search(pattern, without_free_water, re.I) and not _pantry_supported(pattern, available_ingredients):
            return False
    return True


def _remove_unsupported_sentences(answer, sources, patterns, supported_quantities):
    """Drop entire source-unsupported claims while keeping any grounded sentences."""
    sentences = re.split(r"(?<=[.!?。])|[\r\n]+", answer)
    kept = []
    removed = False
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        unsupported = (any(pattern.search(sentence) for pattern in patterns)
                       or not quantity_strings(sentence) <= supported_quantities)
        if unsupported:
            removed = True
        else:
            kept.append(sentence)
    if kept:
        return " ".join(kept), removed
    # A source title is a useful, fully grounded fallback when every generated
    # sentence contains a claim the corpus cannot support.
    titles = list(dict.fromkeys(sources[label]["title"] for label in sources))
    return "\n".join(titles), removed


def _has_unsupported_claim(pattern, answer, supported_text):
    """Check whether a matching claim is absent from the cited recipe text."""
    return any(match.group(0) not in supported_text for match in pattern.finditer(answer))


def conversational_recipe_answer(question, history, documents, provider, *, adaptation=False, require_evidence=False,
                                 require_source=False, allergy_sensitive=False, allergen_patterns=(),
                                 source_only=False, health_sensitive=False, recommendation_count=None,
                                 available_ingredients=()):
    """Let the model select from retrieved recipes while keeping source IDs server-side."""
    sources, passages, source_lines = {}, [], {}
    remaining = 30000
    for document in documents[:20]:
        label = f"S{len(sources) + 1}"
        # Bound each recipe, not only the total, so candidates at the end of
        # the retrieved set are not routinely omitted from the LLM context.
        body = document["body"].strip()[:1200]
        lines = {number: line.strip() for number, line in enumerate(body.splitlines(), 1) if line.strip()}
        numbered_body = "\n".join(f"{number}: {line}" for number, line in lines.items()) if require_evidence else body
        passage = f"[{label}] {document['title']}\n{numbered_body}"
        if len(passage) > remaining:
            break
        sources[label] = document
        source_lines[label] = lines
        passages.append(passage)
        remaining -= len(passage)
    prompt = build_recipe_context(question, passages)
    review_input = prompt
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
        if available_ingredients else ""
    )
    selection_instruction = (
        build_recommendation_selection_instruction(recommendation_count)
        if recommendation_count is not None else ""
    )
    system += selection_instruction + pantry_instruction
    reviewing = False
    failures = 0
    # Bound generation across both the first draft and its independent review.
    # Resetting here allowed one answer to trigger up to six slow provider calls.
    while failures < 2:
        result = provider.generate(chat_messages(system, history, review_input))
        try:
            payload = json_object(result["text"])
            answer, labels = payload.get("answer"), payload.get("sources")
            if not isinstance(answer, str) or not answer.strip() or len(answer) > 4000:
                raise ChatError("รูปแบบหรือความยาวคำตอบไม่ถูกต้อง")
            if (require_evidence and recommendation_count is not None and available_ingredients
                    and not labels and any(_source_uses_pantry(doc, available_ingredients)
                                           for doc in sources.values())):
                raise ChatError("คำแนะนำไม่เลือกสูตรที่ใช้วัตถุดิบจากรายการของผู้ใช้")
            if labels and available_ingredients and not pantry_answer_is_supported(
                answer, available_ingredients, require_details=recommendation_count is not None
            ):
                raise ChatError("คำตอบใช้วัตถุดิบที่ไม่มีในรายการของผู้ใช้")
            if not isinstance(labels, list):
                raise ChatError("รายการแหล่งอ้างอิงไม่ถูกต้องหรือมากเกินกำหนด")
            labels = list(dict.fromkeys(labels))
            if recommendation_count is not None and source_only and len(labels) > recommendation_count:
                logger.info(
                    "chat_selection_trimmed requested=%s returned=%s",
                    recommendation_count,
                    len(labels),
                )
                labels = labels[:recommendation_count]
                if require_evidence and isinstance(payload.get("evidence"), list):
                    payload["evidence"] = [
                        item for item in payload["evidence"]
                        if isinstance(item, dict) and item.get("source") in labels
                    ]
            elif len(labels) > MAX_RECIPES:
                raise ChatError("รายการแหล่งอ้างอิงไม่ถูกต้องหรือมากเกินกำหนด")
            if recommendation_count is not None and len(labels) > recommendation_count:
                raise ChatError("จำนวนสูตรที่แนะนำมากกว่าที่ผู้ใช้ขอ")
            if any(not isinstance(label, str) or label not in sources for label in labels):
                raise ChatError("มีรหัสแหล่งอ้างอิงที่ไม่อยู่ในชุดสูตร")
            if require_evidence and sources and not labels and recommendation_count is None:
                raise ChatError("คำตอบแนะนำสูตรไม่มีแหล่งอ้างอิง")
            if require_source and not labels:
                raise ChatError("คำตอบเกี่ยวกับสูตรไม่มีรหัสแหล่งอ้างอิง")
            if require_evidence and labels:
                evidence = payload.get("evidence")
                if not isinstance(evidence, list):
                    raise ChatError("ไม่มีข้อความหลักฐานจากสูตร")
                verified = set()
                for item in evidence:
                    if not isinstance(item, dict):
                        raise ChatError("รูปแบบหลักฐานไม่ถูกต้อง")
                    label, line, quote = item.get("source"), item.get("line"), item.get("quote")
                    if label not in labels:
                        raise ChatError("หลักฐานไม่ตรงกับแหล่งอ้างอิง")
                    if type(line) is int and line in source_lines[label]:
                        pass
                    elif isinstance(quote, str) and len(quote.strip()) >= 6:
                        visible_source = sources[label]["body"].strip()[:1200]
                        if " ".join(quote.split()) not in " ".join(visible_source.split()):
                            raise ChatError("ข้อความหลักฐานไม่ตรงกับสูตร")
                    else:
                        raise ChatError("หมายเลขบรรทัดหลักฐานไม่ถูกต้อง")
                    verified.add(label)
                if verified != set(labels):
                    raise ChatError("หลักฐานไม่ครบทุกสูตร")
        except ChatError:
            failures += 1
            if failures == 2:
                raise
            review_input += build_json_repair_request(
                require_evidence=require_evidence,
                recommendation_count=recommendation_count,
            )
            continue
        labels = list(dict.fromkeys(labels))
        if source_only and labels:
            # The model selects the recipes; the API renders their source text.
            # This path never displays the model's unverified paraphrase.
            return {"text": "", "model": result.get("model"),
                    "sources": [(label, sources[label]) for label in labels]}
        answer = CITATION.sub("", answer).strip()
        supported = {value for label in labels for value in quantity_strings(sources[label]["body"])}
        quantities = quantity_strings(answer)
        supported_text = " ".join(sources[label]["body"] for label in labels)
        unsupported_timing = _has_unsupported_claim(
            UNSUPPORTED_TIME_IMPRESSION, answer, supported_text
        )
        unsupported_allergy_assurance = allergy_sensitive and ALLERGY_ASSURANCE.search(answer)
        absence_patterns = [re.compile(
            r"(?:ไม่มี|ปราศจาก|ปลอดจาก|ไม่(?:ได้)?(?:ใส่|ใช้))\s*"
            r"(?:ส่วนผสม|ส่วนประกอบ|วัตถุดิบ|ผลิตภัณฑ์|สาร)?\s*(?:ของ|จาก|ที่มี|เป็น)?\s*(?:" + pattern + r")",
            re.I) for pattern in allergen_patterns]
        unsupported_absence = allergy_sensitive and any(pattern.search(answer) for pattern in absence_patterns)
        unsupported_equipment = _has_unsupported_claim(
            UNSUPPORTED_EQUIPMENT_CLAIM, answer, supported_text
        )
        unsupported_health = health_sensitive and _has_unsupported_claim(
            UNSUPPORTED_HEALTH_CLAIM, answer, supported_text
        )
        if (
            unsupported_timing
            or unsupported_equipment
            or unsupported_health
            or unsupported_allergy_assurance
            or unsupported_absence
            or not quantities <= supported
        ):
            removal_patterns = ([UNSUPPORTED_TIME_IMPRESSION] if unsupported_timing else [])
            if unsupported_equipment:
                removal_patterns.append(UNSUPPORTED_EQUIPMENT_CLAIM)
            if unsupported_health:
                removal_patterns.append(UNSUPPORTED_HEALTH_CLAIM)
            if unsupported_allergy_assurance:
                removal_patterns.append(ALLERGY_ASSURANCE)
            if unsupported_absence:
                removal_patterns.extend(absence_patterns)
            answer, removed = _remove_unsupported_sentences(answer, sources, removal_patterns, supported)
            if removed:
                logger.info("chat_claim_removed reason=%s",
                            ",".join(name for name, bad in (("quantity", not quantities <= supported),
                                                            ("time_impression", unsupported_timing),
                                                            ("equipment", unsupported_equipment),
                                                            ("health_claim", unsupported_health),
                                                            ("allergy_assurance", unsupported_allergy_assurance),
                                                            ("allergen_absence", unsupported_absence)) if bad))
            quantities = quantity_strings(answer)
            unsupported_timing = _has_unsupported_claim(
                UNSUPPORTED_TIME_IMPRESSION, answer, supported_text
            )
            unsupported_equipment = _has_unsupported_claim(
                UNSUPPORTED_EQUIPMENT_CLAIM, answer, supported_text
            )
            unsupported_health = health_sensitive and _has_unsupported_claim(
                UNSUPPORTED_HEALTH_CLAIM, answer, supported_text
            )
            unsupported_allergy_assurance = allergy_sensitive and ALLERGY_ASSURANCE.search(answer)
            unsupported_absence = allergy_sensitive and any(pattern.search(answer) for pattern in absence_patterns)
        adaptation_has_unsupported_detail = (
            adaptation and UNSUPPORTED_ADAPTATION_DETAILS.search(answer)
        )
        answer_is_supported = (
            quantities <= supported
            and not unsupported_timing
            and not unsupported_equipment
            and not unsupported_health
            and not unsupported_allergy_assurance
            and not unsupported_absence
            and not adaptation_has_unsupported_detail
        )
        if answer_is_supported:
            if require_evidence and labels and not reviewing:
                if _exact_single_source_line(answer, labels, source_lines):
                    logger.info("chat_review_skipped reason=exact_source_line")
                    return {"text": answer, "model": result.get("model"),
                            "sources": [(label, sources[label]) for label in labels]}
                selected = {label: sources[label] for label in labels}
                passages = [f"[{label}] {doc['title']}\n" + "\n".join(
                    f"{number}: {line}" for number, line in source_lines[label].items())
                            for label, doc in selected.items()]
                review_input = question + SELECTED_RECIPE_HEADER + "\n\n".join(passages)
                system = build_review_system_prompt(
                    evidence_instruction,
                    allergy_sensitive=allergy_sensitive,
                ) + selection_instruction + pantry_instruction
                sources = selected
                reviewing = True
                continue
            return {"text": answer, "model": result.get("model"),
                    "sources": [(label, sources[label]) for label in labels]}
        failures += 1
        invalid_reasons = [
            name for name, invalid in (
                ("quantity", not quantities <= supported),
                ("time_impression", unsupported_timing),
                ("equipment", unsupported_equipment),
                ("allergy_assurance", unsupported_allergy_assurance),
                ("allergen_absence", unsupported_absence),
                ("adaptation", adaptation_has_unsupported_detail),
            )
            if invalid
        ]
        logger.info("chat_validation_retry reason=%s", ",".join(invalid_reasons))
        if failures < 2:
            review_input += UNSAFE_CLAIM_RETRY_INSTRUCTION
    raise ChatError("คำตอบมีข้อความที่ไม่ผ่านการตรวจหลักฐานหรือความปลอดภัย")


def route_or_answer_general(question, history, provider):
    """Return a direct general answer, or None when the recipe RAG should handle it."""
    messages = [{"role": "system", "content": GENERAL_ROUTER_PROMPT}]
    for turn in history[-6:]:
        if turn.question.strip():
            messages.append({"role": "user", "content": turn.question.strip()[:1500]})
        if turn.answer.strip():
            messages.append({"role": "assistant", "content": turn.answer.strip()[:2000]})
    messages.append({"role": "user", "content": question})
    result = provider.generate(messages)
    content = result["text"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].removesuffix("```").strip()
        if content.startswith("json"):
            content = content[4:].strip()
    try:
        decision = json.loads(content)
    except (ValueError, TypeError):
        raise ChatError("อ่านผลแยกประเภทคำถามไม่สำเร็จ") from None
    if not isinstance(decision, dict):
        raise ChatError("ผลแยกประเภทคำถามไม่ถูกต้อง")
    if decision.get("route") == "recipe":
        return None
    answer = decision.get("answer")
    if decision.get("route") != "general" or not isinstance(answer, str) or not answer.strip():
        raise ChatError("ผลคำตอบทั่วไปไม่ครบ")
    if len(answer) > 4000:
        raise ChatError("คำตอบทั่วไปยาวเกินกำหนด")
    return {**result, "text": answer.strip()}


# Recipe comparison

def quantity_strings(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(
        str.maketrans("๐๑๒๓๔๕๖๗๘๙–—", "0123456789--"))
    return {re.sub(r"\s+", "", match[0]) for match in QUANTITY.finditer(normalized)}


def comparison_lines(card):
    return [line.strip().lstrip("- ") for section in ("instructions", "ingredients")
            for line in card[section].splitlines() if line.strip()][:50]


def compare_cards(question, cards, provider=None):
    """Render only lines from each cited recipe, including when the model is unavailable."""
    choices = {card["label"]: comparison_lines(card) for card in cards}
    selected = None
    model = None
    if provider and all(choices.values()):
        sources = ["\n".join([f"[{c['label']}] {c['recipe_name']}", *(
            f"{i}. {line}" for i, line in enumerate(choices[c["label"]], 1)
        )]) for c in cards]
        try:
            result = provider.generate([{"role": "system", "content": COMPARISON_PROMPT},
                                        {"role": "user", "content": question + "\n\n" + "\n\n".join(sources)}])
            parsed = json.loads(result["text"])
            if (isinstance(parsed, dict) and parsed.keys() == choices.keys()
                    and all(isinstance(ids, list) and 1 <= len(ids) <= 2
                            and all(type(i) is int and 1 <= i <= len(choices[label]) for i in ids)
                            and len(set(ids)) == len(ids) for label, ids in parsed.items())):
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


# Typhoon client

class ChatProvider(Protocol):
    def generate(self, messages: list[dict]) -> dict: ...


@dataclass
class TyphoonChat:
    api_key: str = field(repr=False)
    model: str = "typhoon-v2.5-30b-a3b-instruct"
    base_url: str = "https://api.opentyphoon.ai/v1"

    @classmethod
    def from_env(cls):
        key = os.getenv("OPENTYPHOON_API_KEY", "").strip()
        if not key:
            raise ChatError("ยังไม่ได้ตั้งค่า OPENTYPHOON_API_KEY ที่เซิร์ฟเวอร์")
        base = os.getenv("OPENTYPHOON_BASE_URL", cls.base_url).strip().rstrip("/")
        parsed = urlsplit(base)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
            raise ChatError("ตั้งค่า OPENTYPHOON_BASE_URL เป็น HTTPS endpoint ของผู้ให้บริการ")
        return cls(key, os.getenv("OPENTYPHOON_MODEL", cls.model).strip() or cls.model, base)

    def generate(self, messages):
        started = time.perf_counter()
        try:
            with httpx.Client(timeout=httpx.Timeout(90, connect=10)) as client:
                response = client.post(
                    self.base_url + "/chat/completions",
                    headers={"Authorization": "Bearer " + self.api_key},
                    json={"model": self.model, "messages": messages, "temperature": 0.2,
                          "max_tokens": 2000, "stream": False},
                )
                response.raise_for_status()
                payload = response.json()
            choice = payload["choices"][0]
            answer = choice["message"]["content"].strip()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 429:
                raise ChatError("Typhoon รับคำขอถึงขีดจำกัดแล้ว กรุณาลองใหม่อีกครั้ง") from None
            raise ChatError(f"Typhoon ตอบกลับ HTTP {status}") from None
        except (httpx.RequestError, ValueError, KeyError, IndexError, AttributeError, TypeError):
            raise ChatError("เชื่อมต่อ Typhoon หรืออ่านคำตอบไม่สำเร็จ กรุณาลองใหม่อีกครั้ง") from None
        finally:
            logger.info("chat_timing stage=typhoon duration_ms=%.0f", (time.perf_counter() - started) * 1000)
        if not answer or choice.get("finish_reason") != "stop":
            raise ChatError("Typhoon ส่งคำตอบมาไม่ครบ กรุณาลองถามให้เจาะจงขึ้น")
        return {"text": answer, "model": payload.get("model", self.model), "usage": payload.get("usage")}


# Adaptation and source-based answers

def adaptation_text(result, swap):
    original, requested = swap
    content = result["text"].strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[-1][:-3].strip()
    try:
        payload = json.loads(content)
        decision = payload["decision"]
        replacement = payload["replacement"].strip()
        reason = payload["reason"].strip()
    except (ValueError, KeyError, TypeError, AttributeError):
        raise MissingRecipeCitation("อ่านข้อเสนอปรับสูตรไม่ได้") from None
    if (not isinstance(decision, str) or decision not in {"possible", "unsuitable"}
            or not INGREDIENT_NAME.fullmatch(replacement)
            or replacement == original or requested != "อะไร" and replacement != requested
            or not reason or len(reason) > 240 or UNSUPPORTED_ADAPTATION_DETAILS.search(reason)
            or re.search(r"(?<!ของ)แทน|สุก|ปลอดภัย|รักษา", reason)):
        raise MissingRecipeCitation("ข้อเสนอปรับสูตรไม่ตรงเงื่อนไข")
    opening = "ลองใช้" if decision == "possible" else "ไม่แนะนำให้ใช้"
    return f"{opening}{replacement}แทน{original}ครับ {reason} [S1]"


def answer_from_recipes(question, documents, provider, *, swap=None, recommendation=False):
    sources, passages = {}, []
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
        return {"text": "ยังไม่มีสูตรที่ยืนยันได้สำหรับคำถามนี้ ลองระบุชื่อเมนู วัตถุดิบ หรือวิธีปรุงเพิ่มเติมครับ",
                "model": None, "usage": None, "sources": []}
    evidence = "\n\n".join(passages)
    if swap:
        original, replacement = swap
        question = build_adaptation_question(original, replacement, question)
    if recommendation:
        question = build_recommendation_question(question)
    result = provider.generate([
        {"role": "system", "content": ADAPTATION_PROMPT if swap else SYSTEM_PROMPT},
        {"role": "user", "content": f"คำถามผู้ใช้\n{question}\n\nสูตรอ้างอิง\n{evidence}"},
    ])
    if swap:
        return {**result, "text": adaptation_text(result, swap), "sources": [("S1", sources["S1"])]}
    if recommendation:
        lines = [line.strip() for line in result["text"].splitlines() if line.strip()]
        unsupported_recommendation = re.search(
            r"(?:แทน(?:ได้|ด้วย|กัน)|ใช้.+แทน|ไม่ต้องมี.+(?:เพิ่ม|อื่น)|"
            r"ไม่ต้องใช้.+เพิ่ม|มี.*(?:พอ|ครบ)|แค่มี)",
            result["text"],
        )
        has_invalid_lines = any(
            len(line) > 250 or not CITATION.search(line)
            for line in lines
        )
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
