"""Validation, JSON parsing, and claim-checking helpers for grounded LLM answers."""

from __future__ import annotations

import json
import logging
import re
import unicodedata

from ..providers.typhoon import ChatError, MissingRecipeCitation
from ..search import constraints as rules

logger = logging.getLogger("uvicorn.error")

MAX_RECIPES = 5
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
    r"ช้อนโต๊ะ|ช้อนชา|ถ้วย|ฟอง|ชิ้น|คน|ที่(?=\s|$))",
    re.I,
)
UNSUPPORTED_TIME_IMPRESSION = re.compile(
    r"(?:ใช้เวลา|ใช้เวลาปรุง|เวลาทำ|เวลาปรุง)\s*(?:ไม่นาน|น้อย|สั้น|รวดเร็ว|เร็ว|ไว)"
    r"|(?:ไม่(?:ต้อง)?ใช้เวลา)\s*(?:ไม่นาน|นาน|ไม่มาก|มาก|น้อย|สั้น|รวดเร็ว|เร็ว|ไว)"
    r"|(?:ใช้เวลา|ใช้เวลาปรุง)\s*(?:นาน|มาก|ไม่มาก|ไม่นาน)"
    r"|(?:ทำ|ปรุง|เตรียม|เสร็จ)\s*(?:ได้)?\s*(?:อย่าง)?\s*(?:รวดเร็ว|เร็ว|ไว)",
    re.I,
)
UNSUPPORTED_EQUIPMENT_CLAIM = re.compile(
    r"(?:ไม่ต้อง|ไม่จำเป็นต้อง|ไม่(?:ต้อง)?ใช้|โดยไม่ใช้)\s*(?:ต้องมี|มี|ใช้)?\s*"
    r"(?:อุปกรณ์(?:ใด\s*ๆ?)?|เครื่องมือ(?:ใด\s*ๆ?)?|เครื่องใช้(?:ใด\s*ๆ?)?|"
    r"เตา(?:แก๊ส|ไฟฟ้า)?|กระทะ|หม้อ(?:ทอด|หุงข้าว)?|ไมโครเวฟ|เตาอบ|เครื่องปั่น|เครื่องทอด)",
    re.I,
)
UNSUPPORTED_ADAPTATION_DETAILS = re.compile(
    r"[0-9๐-๙]|สัดส่วน|อัตราส่วน|ปริมาณ|เท่ากัน|เท่ากับ|ครึ่ง|องศา|นาที"
)
INGREDIENT_NAME = re.compile(r"[ก-๙a-zA-Z -]{2,35}")
ADAPTATION_REQUEST = re.compile(
    r"แทน|ทดแทน|ปรับ(?:สูตร|ส่วนผสม)|ดัดแปลง|เปลี่ยน(?:วัตถุดิบ|ส่วนผสม)"
)
HAN_CHARACTER = re.compile(r"[\u3400-\u9fff]")
ALLERGY_ASSURANCE = re.compile(
    r"(?<!ไม่)ปลอดภัย(?:แน่นอน|แน่|ดี)?\s*(?:สำหรับ|ต่อ|กับ)\s*(?:คน|ผู้|ผู้ที่|ผู้มีอาการ)?แพ้"
    r"|(?:คน|ผู้|ผู้ที่)แพ้.{0,35}(?:กิน|ทาน|รับประทาน)(?:ได้)?(?:อย่าง)?ปลอดภัย"
    r"|(?:ไม่มี|ปราศจาก).{0,20}(?:สารก่อภูมิแพ้|ความเสี่ยง(?:ต่อการแพ้|แพ้))"
    r"|(?:รับประกัน|มั่นใจ)(?:ได้)?ว่า.{0,30}(?:ไม่แพ้|ปลอดภัย)"
    r"|(?:เหมาะสม|เหมาะ|ใช้ได้|กินได้|ทานได้|รับประทานได้).{0,30}(?:ผู้|คน)(?:ที่)?แพ้"
    r"|(?:ผู้|คน)(?:ที่)?แพ้.{0,35}(?:เหมาะสม|เหมาะ|ใช้ได้|กินได้|ทานได้|รับประทานได้)",
    re.I,
)
UNSUPPORTED_HEALTH_CLAIM = re.compile(
    r"เหมาะ(?:สม)?(?:กับ|สำหรับ).{0,24}(?:คน|ผู้)?(?:ป่วย|พักฟื้น)"
    r"|ย่อย(?:ได้)?ง่าย|ไม่(?:ทำให้|เพิ่มภาระให้).{0,24}(?:ระบบย่อย|กระเพาะ|ทางเดินอาหาร)"
    r"|(?:โปรตีน|วิตามิน|แร่ธาตุ|สารอาหาร)(?:สูง|ครบ|ดี|มาก)"
    r"|(?:ช่วย)?(?:รักษา|บรรเทา|ฟื้นฟู|เพิ่มภูมิคุ้มกัน|ลด).{0,24}"
    r"(?:อาการ|สุขภาพ|ความเหนื่อยล้า|คุณค่าทางโภชนาการ|ภูมิคุ้มกัน)",
    re.I,
)


def json_object(text: str) -> dict:
    """Read one JSON object, including a response wrapped in a code fence."""
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(cleaned)
    except (ValueError, TypeError):
        raise ChatError("อ่านคำตอบจากผู้ช่วยไม่สำเร็จ") from None
    if not isinstance(value, dict):
        raise ChatError("รูปแบบคำตอบจากผู้ช่วยไม่ถูกต้อง")
    return value


def quantity_strings(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(
        str.maketrans("๐๑๒๓๔๕๖๗๘๙–—", "0123456789--")
    )
    return {re.sub(r"\s+", "", match[0]) for match in QUANTITY.finditer(normalized)}


def exact_single_source_line(answer: str, labels: list[str], source_lines: dict) -> bool:
    """Allow a review bypass only for an intact, visible line from one cited recipe."""
    if len(labels) != 1:
        return False
    compact = lambda value: "".join(unicodedata.normalize("NFC", value).split())
    text = compact(answer)
    return len(text) >= 20 and any(text == compact(line) for line in source_lines[labels[0]].values())


def _pantry_supported(pattern: str, available_ingredients) -> bool:
    return any(re.search(pattern, rules.normalize(item), re.I) for item in available_ingredients)


def source_uses_pantry(document: dict, available_ingredients) -> bool:
    source_text = rules.normalize(f"{document.get('title', '')}\n{document.get('body', '')}")
    return any(
        re.search(rules.INGREDIENTS.get(item, re.escape(rules.normalize(item))), source_text, re.I)
        for item in available_ingredients
    )


def pantry_answer_is_supported(
    answer: str, available_ingredients, *, require_details: bool = False
) -> bool:
    """Reject pantry answers that add known ingredients or omit requested recipe sections."""
    if not available_ingredients:
        return True
    normalized = rules.normalize(answer)
    if require_details and not (
        re.search(r"วัตถุดิบ|ส่วนผสม", normalized) and re.search(r"วิธีทำ|วิธีปรุง", normalized)
    ):
        return False

    ingredient_section = re.search(
        r"(?is)(?:^|\n)\s*(?:[#*]+\s*)?(?:วัตถุดิบ|ส่วนผสม)\s*:?\s*(.*?)"
        r"(?=(?:\n\s*(?:[#*]+\s*)?(?:วิธีทำ|วิธีปรุง|ขั้นตอน))|$)",
        answer,
    )
    if ingredient_section:
        entries = [
            line.strip().lstrip("-*•0123456789. ")
            for line in ingredient_section[1].splitlines()
            if line.strip()
        ]
        for entry in entries:
            parts = [
                part.strip()
                for part in re.split(r"[,，、;；]|\s+(?:และ|กับ)\s+", entry)
                if part.strip()
            ]
            for part in parts:
                exact_match = any(
                    rules.normalize(item) in rules.normalize(part) for item in available_ingredients
                )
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
        if re.search(pattern, without_free_water, re.I) and not _pantry_supported(
            pattern, available_ingredients
        ):
            return False
    return True


def remove_unsupported_sentences(
    answer: str, sources: dict, patterns: list, supported_quantities: set[str]
) -> tuple[str, bool]:
    """Drop entire source-unsupported claims while keeping any grounded sentences."""
    sentences = re.split(r"(?<=[.!?。])|[\r\n]+", answer)
    kept = []
    removed = False
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        unsupported = any(pattern.search(sentence) for pattern in patterns) or not (
            quantity_strings(sentence) <= supported_quantities
        )
        if unsupported:
            removed = True
        else:
            kept.append(sentence)
    if kept:
        return " ".join(kept), removed
    titles = list(dict.fromkeys(sources[label]["title"] for label in sources))
    return "\n".join(titles), removed


def has_unsupported_claim(pattern: re.Pattern, answer: str, supported_text: str) -> bool:
    """Check whether a matching claim is absent from the cited recipe text."""
    return any(match.group(0) not in supported_text for match in pattern.finditer(answer))


def validate_answer_payload(
    payload: dict,
    sources: dict,
    source_lines: dict,
    *,
    require_evidence: bool,
    require_source: bool,
    source_only: bool,
    recommendation_count: int | None,
    available_ingredients,
) -> list[str]:
    """Validate answer JSON structure, citations, pantry adherence, and evidence lines."""
    answer, labels = payload.get("answer"), payload.get("sources")
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 4000:
        raise ChatError("รูปแบบหรือความยาวคำตอบไม่ถูกต้อง")
    if (
        require_evidence
        and recommendation_count is not None
        and available_ingredients
        and not labels
        and any(source_uses_pantry(doc, available_ingredients) for doc in sources.values())
    ):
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
                item
                for item in payload["evidence"]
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
    return labels


def sanitize_answer_claims(
    answer: str,
    labels: list[str],
    sources: dict,
    *,
    adaptation: bool,
    allergy_sensitive: bool,
    allergen_patterns,
    health_sensitive: bool,
) -> tuple[str, list[str]]:
    """Strip unsupported claims from answer and return (cleaned_answer, remaining_invalid_reasons)."""
    cleaned = CITATION.sub("", answer).strip()
    supported = {value for label in labels for value in quantity_strings(sources[label]["body"])}
    supported_text = " ".join(sources[label]["body"] for label in labels)
    absence_patterns = [
        re.compile(
            r"(?:ไม่มี|ปราศจาก|ปลอดจาก|ไม่(?:ได้)?(?:ใส่|ใช้))\s*"
            r"(?:ส่วนผสม|ส่วนประกอบ|วัตถุดิบ|ผลิตภัณฑ์|สาร)?\s*(?:ของ|จาก|ที่มี|เป็น)?\s*(?:"
            + pattern
            + r")",
            re.I,
        )
        for pattern in allergen_patterns
    ]

    def check_flags(text: str):
        quantities = quantity_strings(text)
        timing = has_unsupported_claim(UNSUPPORTED_TIME_IMPRESSION, text, supported_text)
        allergy = bool(allergy_sensitive and ALLERGY_ASSURANCE.search(text))
        absence = bool(allergy_sensitive and any(p.search(text) for p in absence_patterns))
        equipment = has_unsupported_claim(UNSUPPORTED_EQUIPMENT_CLAIM, text, supported_text)
        health = bool(
            health_sensitive and has_unsupported_claim(UNSUPPORTED_HEALTH_CLAIM, text, supported_text)
        )
        return quantities, timing, equipment, health, allergy, absence

    quantities, timing, equipment, health, allergy, absence = check_flags(cleaned)
    if timing or equipment or health or allergy or absence or not (quantities <= supported):
        removal_patterns = []
        if timing:
            removal_patterns.append(UNSUPPORTED_TIME_IMPRESSION)
        if equipment:
            removal_patterns.append(UNSUPPORTED_EQUIPMENT_CLAIM)
        if health:
            removal_patterns.append(UNSUPPORTED_HEALTH_CLAIM)
        if allergy:
            removal_patterns.append(ALLERGY_ASSURANCE)
        if absence:
            removal_patterns.extend(absence_patterns)
        cleaned, removed = remove_unsupported_sentences(cleaned, sources, removal_patterns, supported)
        if removed:
            logger.info(
                "chat_claim_removed reason=%s",
                ",".join(
                    name
                    for name, bad in (
                        ("quantity", not quantities <= supported),
                        ("time_impression", timing),
                        ("equipment", equipment),
                        ("health_claim", health),
                        ("allergy_assurance", allergy),
                        ("allergen_absence", absence),
                    )
                    if bad
                ),
            )
        quantities, timing, equipment, health, allergy, absence = check_flags(cleaned)

    adaptation_bad = bool(adaptation and UNSUPPORTED_ADAPTATION_DETAILS.search(cleaned))
    reasons = [
        name
        for name, invalid in (
            ("quantity", not quantities <= supported),
            ("time_impression", timing),
            ("equipment", equipment),
            ("health_claim", health),
            ("allergy_assurance", allergy),
            ("allergen_absence", absence),
            ("adaptation", adaptation_bad),
        )
        if invalid
    ]
    return cleaned, reasons


def adaptation_text(result: dict, swap: tuple[str, str]) -> str:
    original, requested = swap
    try:
        payload = json_object(result["text"])
        decision = payload["decision"]
        replacement = payload["replacement"].strip()
        reason = payload["reason"].strip()
    except (ChatError, KeyError, TypeError, AttributeError):
        raise MissingRecipeCitation("อ่านข้อเสนอปรับสูตรไม่ได้") from None
    if (
        not isinstance(decision, str)
        or decision not in {"possible", "unsuitable"}
        or not INGREDIENT_NAME.fullmatch(replacement)
        or replacement == original
        or (requested != "อะไร" and replacement != requested)
        or not reason
        or len(reason) > 240
        or UNSUPPORTED_ADAPTATION_DETAILS.search(reason)
        or re.search(r"(?<!ของ)แทน|สุก|ปลอดภัย|รักษา", reason)
    ):
        raise MissingRecipeCitation("ข้อเสนอปรับสูตรไม่ตรงเงื่อนไข")
    opening = "ลองใช้" if decision == "possible" else "ไม่แนะนำให้ใช้"
    return f"{opening}{replacement}แทน{original}ครับ {reason} [S1]"
