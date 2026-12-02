"""Recipe lookup for requests that specify two ingredients and a cooking method."""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import constraints as constraints


METHOD = r"(?P<method>อบ|ต้ม|นึ่ง|ผัด|ทอด|ยำ|ปั่น)"
PAIR = r"(?P<first>[ก-๙a-z -]{2,28}?)\s*(?:กับ|และ)\s*(?P<second>[ก-๙a-z -]{2,28}?)"
METHOD_FIRST = re.compile(
    rf"(?:(?:ช่วยหา|ขอ|อยากได้)\s*)?(?:สูตร|เมนู|เครื่องดื่ม)\s*{METHOD}"
    rf"\s*(?:ที่ใช้|ที่ใส่|ใช้|ใส่)\s*{PAIR}(?:ให้หน่อย|หน่อย)?[?.]?"
)
INGREDIENT_FIRST = re.compile(
    rf"(?:มี|อยากใช้)\s*{PAIR}\s*(?:อยากทำ|ขอทำ|ขอ)\s*(?:เป็น|แบบ)?\s*"
    rf"(?:เมนู|เครื่องดื่ม)?\s*{METHOD}[?.]?"
)
PANTRY_METHOD = re.compile(
    rf"มี\s*{PAIR}\s*(?:เอาไป|จะ|อยาก)?\s*{METHOD}\s*(?:อะไร(?:กิน)?(?:ดี|ได้บ้าง)|ได้ไหม)[?.]?"
)
METHOD_QUESTION = re.compile(rf"{METHOD}อะไร(?:กิน)?(?:ดี|ได้บ้าง)\s*(?:ถ้า)?มี\s*{PAIR}[?.]?")
COUNT = r"(?P<count>[1-5๑-๕]|หนึ่ง|สอง|สาม|สี่|ห้า)"
COUNT_SUFFIX = re.compile(
    rf"\s+ขอ(?:สัก)?\s*{COUNT}\s*"
    r"(?:สูตร|เมนู|ตัวเลือก)(?:ให้หน่อย|หน่อย)?[?.]?$"
)
COUNT_PREFIX = re.compile(rf"ขอ(?:สัก)?\s*{COUNT}\s*(?=สูตร|เมนู)")
SPELLED_COUNTS = {"หนึ่ง": 1, "สอง": 2, "สาม": 3, "สี่": 4, "ห้า": 5}
PASS_ON = re.compile(r"ไม่|งด|แพ้|แทน|หรือ|มังสวิรัติ|ฮาลาล|นาที")
SOURCE_ALIAS = {
    "กระดูกหมู": r"กระดูกหมู|ซี่โครงหมู|pork\s+(?:bones?|ribs?)",
    "ซี่โครงหมู": r"ซี่โครงหมู|pork\s+ribs?",
    "ปลากะพง": r"ปลากะพง|ปลากระพง|sea\s+bass",
    "เชดดาร์": r"เชดดาร์|เช็ดดาร์|cheddar",
    "มอสซาเรลลา": r"มอสซาเรลลา|มอซซาเรลลา|mozzarella",
    "แซลมอน": r"แซลมอน|แซมอน|salmon",
    "ปังโกะ": r"ปังโกะ|พังโกะ|panko",
    "แอปเปิล": r"แอ[๊้]?ปเป[ิิ้]+ล|\bapples?\b",
    "หัวปลี": r"หัวปลี|ปลีกล้วย|banana\s+blossom",
    "หมูสับ": constraints.INGREDIENTS["หมูสับ"],
    "ไก่": constraints.INGREDIENTS["ไก่"],
    "กล้วย": constraints.INGREDIENTS["กล้วย"],
}
ALTERNATIVE_SOURCE_ALIAS = {
    "เกล็ดขนมปัง": r"เกล็ดขนมปัง|ปังโกะ|พังโกะ|\bpanko\b|\bbread\s*crumbs?\b",
    "ชีส": r"(?<!ผัก)ชีส|มอ[สซ]ซ?าเรลลา|พาร์เมซาน|เชดดาร์|\bcheese\b",
    "มะเขือเทศ": r"(?<!ซอส)(?<!น้ำ)มะเขือเทศ(?!เข้มข้น|ผง)|\btomato(?:es)?\b(?!\s+(?:sauce|paste|powder))",
    "หอมใหญ่": r"หอม(?:หัว)?ใหญ่",
    "หอมหัวใหญ่": r"หอม(?:หัว)?ใหญ่",
}
OTHER_MAIN_METHOD = {
    "อบ": ("ต้ม", "แกง", "ยำ", "ผัด"),
    "ผัด": ("แกง", "ต้ม", "ซุป", "ยำ", "สลัด"),
    "ทอด": ("แกง", "ต้ม", "ซุป", "ยำ", "สลัด", "ผัด"),
}
MIXED_PLATE = re.compile(r"[,，].*(?:สลัด|salad|เครื่องเคียง)")
STOCK_ONLY = re.compile(r"(?:น้ำซุป|น้ำสต็อก|น้ำสต๊อก)\s*(?:จาก)?\s*(?:กระดูก|ซี่โครง)หมู")
OVEN_OPTION = re.compile(
    r"^\s*(?:จากนั้น\s*)?ย่าง\s*หรือ\s*อบ(?:ด้วยไฟ|ไฟ|ในเตา|ที่อุณหภูมิ)",
    re.M,
)


@dataclass(frozen=True)
class FocusedRequest:
    method: str
    ingredients: tuple[str, str]
    count: int | None = None


def parse_focused_request(question: str) -> FocusedRequest | None:
    text = " ".join(constraints.normalize(question).split())
    count = None
    quantity = COUNT_SUFFIX.search(text) or COUNT_PREFIX.match(text)
    if quantity:
        value = quantity["count"]
        count = int(value) if value.isdecimal() else SPELLED_COUNTS[value]
        text = text[:quantity.start()] + text[quantity.end():]
    match = (METHOD_FIRST.fullmatch(text) or INGREDIENT_FIRST.fullmatch(text)
             or PANTRY_METHOD.fullmatch(text) or METHOD_QUESTION.fullmatch(text))
    if match is None:
        return None
    names = match["first"].strip(), match["second"].strip()
    if names[0] == names[1] or any(PASS_ON.search(name) for name in names):
        return None
    if any("กับ" in name or "และ" in name for name in names):
        return None
    return FocusedRequest(match["method"], names, count)


def _ingredient_pattern(name):
    return re.compile(ALTERNATIVE_SOURCE_ALIAS.get(name, SOURCE_ALIAS.get(name, re.escape(name))))


def _supports_method(method, document, title, instructions, evidence):
    if method == "ปั่น":
        beverage = (document.get("meal_type") == "เครื่องดื่ม"
                    or document["body"].lstrip().startswith("เครื่องดื่ม")
                    or "เครื่องดื่ม" in evidence.kinds)
        return beverage and bool(re.search(r"ปั่น|เครื่องปั่น|\bblend\b", instructions))
    if method == "ยำ":
        return title.startswith("ยำ") and bool(re.search(r"คลุก|เคล้า|น้ำยำ|ผสม", instructions))
    if title.startswith(OTHER_MAIN_METHOD.get(method, ())):
        return False
    if method == "ต้ม":
        return title.startswith(("ต้ม", "แกง", "ซุป")) and bool(
            re.search(r"ต้ม|ตุ๋น|เคี่ยว|เดือด", instructions))
    if method == "ทอด" and MIXED_PLATE.search(title):
        return False
    if method == "ผัด":
        # Thai steps can join ผัด directly to another verb or transition.
        return bool(re.search(
            constraints.METHODS["ผัด"] + r"|(?:แล้ว|จึง|จากนั้น|ลงไป)\s*ผัด|ผัดคลุก", instructions, re.M))
    return method in evidence.methods and bool(
        re.search(constraints.METHODS[method], instructions, re.M))


def find_focused_recipe_matches(question, documents_by_key, sections_by_key, evidence_by_key, *, top_k=None):
    """Use the same eligibility and order regardless of the requested count."""
    request = parse_focused_request(question)
    if request is None:
        return None
    terms = tuple(_ingredient_pattern(name) for name in request.ingredients)
    matches = []
    for key, document in documents_by_key.items():
        ingredients, instructions = map(constraints.normalize, sections_by_key[key])
        if any(name in request.ingredients for name in ("กระดูกหมู", "ซี่โครงหมู")):
            ingredients = STOCK_ONLY.sub(" ", ingredients)
        if not all(term.search(ingredients) for term in terms):
            continue
        evidence = evidence_by_key[key]
        direct_method = _supports_method(request.method, document, evidence.title, instructions, evidence)
        optional_oven = (request.method == "อบ"
                         and not evidence.title.startswith(OTHER_MAIN_METHOD["อบ"])
                         and OVEN_OPTION.search(instructions))
        if not direct_method and not optional_oven:
            continue
        # Boost repeated evidence in the title without consulting judgments.
        score = 1 + sum(bool(term.search(evidence.title)) for term in terms)
        if direct_method:
            score += 0.5
        matches.append({"recipe_key": key, "score": float(score), "origin": "focused_evidence",
                        "candidate_rrf_score": 0.0})
    ranked = sorted(matches, key=lambda row: (-row["score"], row["recipe_key"]))
    if request.count is not None:
        return ranked[:min(request.count, top_k)] if top_k is not None else ranked[:request.count]
    return ranked[:top_k]
