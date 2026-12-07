"""Resolve recipe chat turns from the current question and explicit references."""

import re

from ..search import constraints as constraints
from ..search.focused import COUNT, SPELLED_COUNTS


HEALTH_CONTEXT = re.compile(
    r"คน(?:กำลัง)?ป่วย|ผู้ป่วย|พักฟื้น|ไม่สบาย|เป็นไข้|หลังผ่าตัด|โรคไต|เบาหวาน|"
    r"ความดันสูง|เกาต์|โรคตับ|ท้องเสีย|กรดไหลย้อน|เจ็บคอ|เป็นหวัด"
)
MEDICAL_LIMIT = re.compile(
    r"โรค|เบาหวาน|ความดันสูง|เกาต์|หลังผ่าตัด|ท้องเสีย|กรดไหลย้อน|จำกัดโซเดียม|"
    r"จำกัดโพแทสเซียม|หมอ(?:สั่ง|ห้าม)|แพทย์(?:สั่ง|ห้าม)"
)
SWALLOWING = re.compile(r"(?<!ไม่)กลืน(?:อาหาร)?ลำบาก|กลืนไม่ลง|สำลัก(?:ง่าย|บ่อย|ตอนกิน)|กลืนติด")
NEGATED_SWALLOWING = re.compile(r"กลืน(?:อาหาร)?(?:ได้)?ปกติ|ไม่ได้กลืนลำบาก|ไม่กลืนลำบาก")
MILD_REQUEST = re.compile(r"รสอ่อน|รสจืด|รสไม่จัด|อาหาร(?:รส)?อ่อน|\bbland\b")
AVOID_SPICY = re.compile(r"ไม่\s*(?:กิน|ทาน|เอา)?\s*เผ็ด")
CHILI_SEASONING = re.compile(r"พริก(?!ไทย)|ซอสเผ็ด|\bchil(?:i|li)\b")
MILD_FAMILIES = ("โจ๊ก", "ข้าวต้ม", "แกงจืด")
GENERIC_REQUEST = re.compile(
    r"(?:ช่วย)?(?:ขอ|แนะนำ|หา|อยากได้)?\s*(?:เมนู(?:อาหาร)?|อาหาร|สูตรอาหาร)(?:แนะนำ|สักอย่าง)?"
    r"|(?:วันนี้)?(?:อยาก)?(?:กิน|ทำ)(?:อะไร)(?:กิน)?ดี|ไม่รู้(?:จะ)?กินอะไร"
)
CAPABILITIES = re.compile(
    r"(?:คุณ|เธอ|บอท|แชทบอท)?\s*(?:ช่วย|ทำ)(?:อะไร|อย่างไร|อะไรได้บ้าง|อะไรได้|อะไรบ้าง|ได้บ้าง)(?:ได้บ้าง|ได้)?"
)
POLITE_SUFFIX = re.compile(r"(?:\s*(?:แบบสั้น\s*ๆ|หน่อย|ครับ|ค่ะ|คะ|นะ))+$")
QUANTITY_SUFFIX = re.compile(rf"\s*(?:ขอ(?:สัก)?\s*)?{COUNT}\s*(?:อย่าง|สูตร|เมนู|ตัวเลือก)$")
QUANTITY_PREFIX = re.compile(rf"^(?:ขอ|แนะนำ|ช่วยหา)\s*(?:สัก)?{COUNT}\s*(?:อย่าง|สูตร|เมนู|ตัวเลือก)\s*")
LOOKUP_PREFIX = re.compile(
    r"^(?:ช่วย\s*)?(?:ขอ(?:ดู)?|อยากได้|อยากทำ|แนะนำ|หา)?\s*"
    r"(?:วิธีทำ|ส่วนผสม(?:ของ)?|สูตร(?:อาหาร)?|เมนู|ทำ)?\s*"
)
DETAIL_END = re.compile(r"\s*(?:ทำ(?:ยังไง|อย่างไร)|ใช้(?:อะไร|วัตถุดิบอะไร)บ้าง|มีส่วนผสมอะไรบ้าง)$")
REFERENCE = re.compile(
    rf"(?:สูตร|เมนู|อัน)\s*(?:(?:ที่\s*)?{COUNT}(?![0-9๐-๙])|(?P<selector>แรก|นี้|นั้น))"
)
DETAIL_ONLY = re.compile(
    r"(?:ขอ|ช่วยบอก)?\s*(?:ดู)?\s*(?:วิธี(?:ทำ|ปรุง)|ส่วนผสม|วัตถุดิบ|"
    r"(?:ต้อง)?ใช้(?:วัตถุดิบ)?อะไร(?:บ้าง)?|ทำ(?:ยังไง|อย่างไร)|"
    r"มี(?:ส่วนผสม|วัตถุดิบ)อะไรบ้าง)"
)
SYNTHESIS = re.compile(r"แทน|ปรับ(?:สูตร|รส)|เปรียบเทียบ|ต่างกัน|แบบไหน(?:ดี|เหมาะ)|เพราะอะไร|อันไหนดีกว่า")
ASK_WHY = re.compile(r"^(?:แล้ว)?(?:ทำไม(?:ถึง)?(?:แนะนำ(?:สูตรนี้|เมนูนี้)?)?|เพราะอะไร(?:ถึงแนะนำ)?)$")
COMPARE_PREVIOUS = re.compile(r"(?:ต่างกัน|อันไหนดีกว่า|เทียบ(?:กัน|สอง)|เปรียบเทียบ(?:กัน|สอง))")
RELATIVE_DETAIL = re.compile(r"^(?:แล้ว|ถ้า)?\s*(?:ใช้|ใส่|อบ|ต้ม|นึ่ง|ผัด|ทอด|ปรับ|ลด|เพิ่ม).*(?:แทน|ได้ไหม|เท่าไหร่|กี่นาที)$")
COMPARE = re.compile(r"^(?:ช่วย)?(?:เปรียบเทียบ)?\s*(.+?)\s*กับ\s*(.+?)(?:\s*ต่างกัน(?:ยังไง|อย่างไร)?)?$")
ASK_METHOD = re.compile(r"วิธี(?:ทำ|ปรุง)|ทำ(?:ยังไง|อย่างไร)|ขั้นตอน")
ASK_INGREDIENTS = re.compile(r"ส่วนผสม|วัตถุดิบ|ใช้(?:วัตถุดิบ)?อะไรบ้าง|เตรียมอะไรบ้าง")
ASK_TIME = re.compile(r"(?:ใช้เวลา|นาน(?:แค่ไหน|ไหม)|กี่(?:นาที|ชั่วโมง))")
TIME_LIMIT = re.compile(r"(?:ภายใน|ไม่เกิน|มีเวลา(?:แค่)?|ทันใน)\s*(\d+)\s*(นาที|ชั่วโมง)")
TOTAL_TIME = re.compile(r"(?:เวลารวม|เวลาทั้งหมด|รวมเวลา(?:ทั้งหมด)?)\s*[:：]?\s*(\d+(?:\s*[-–]\s*\d+)?\s*(?:นาที|ชั่วโมง)(?:\s*\d+\s*นาที)?)")
ASK_SERVINGS = re.compile(r"(?:ได้|สำหรับ|ทาน|กิน|เสิร์ฟ)\s*กี่(?:คน|ที่)|กี่เสิร์ฟ")
SERVINGS = re.compile(r"(?:สำหรับ|เสิร์ฟได้|รับประทานได้)\s*(\d+(?:\s*[-–]\s*\d+)?\s*(?:คน|ที่|เสิร์ฟ))")
ASK_AMOUNT = re.compile(r"^(?:แล้ว)?(?:ต้อง)?(?:ใส่|ใช้)\s*(.+?)\s*(?:เท่าไหร่|เท่าไร|กี่(?:ฟอง|กรัม|ช้อน(?:ชา|โต๊ะ)?|ถ้วย|ลูก|ชิ้น))")
ASK_MISSING = re.compile(r"(?:ขาด|ต้องซื้อ|ต้องหา|ซื้อ)อะไร(?:อีก|เพิ่ม|บ้าง)|ต้องเตรียมอะไร(?:อีก|เพิ่ม)")
FOLLOW_DETAIL = re.compile(r"^(?:แล้ว|สูตรนี้|เมนูนี้|อันนี้|ต้อง|ทำ|ใช้|นาน|กิน|เสิร์ฟ|ได้|สำหรับ|กี่|ใส่|ทาน)")
REFINEMENT = re.compile(r"^(?:แล้วถ้า|ถ้า(?:มี|เพิ่ม|อยาก)|ขอแบบ|เอาแบบ|ขอเปลี่ยนเป็น|อยากได้แบบ|มี.+(?:เพิ่ม|ด้วย)$)")


def tidy(question):
    return POLITE_SUFFIX.sub("", constraints.normalize(question).strip().rstrip("!?？.")).strip()


def chat_search_text(text):
    """Remove conversational connectors before matching ingredient names."""
    text = re.sub(r"ให้หน่อย(?=[!?？.\s]*(?:ครับ|ค่ะ|คะ)?$)", "", text)
    text = re.sub(r"\s*(?:เอา|นำ)มา(?=ทำอะไร)", " ", text)
    text = re.sub(r"อยู่\s*(?=ทำอะไร)", " ", text)
    return tidy(text)


def requested_number(value):
    return int(value) if value.isdecimal() else SPELLED_COUNTS[value]


def reference_number(question):
    match = REFERENCE.search(tidy(question))
    if not match:
        return None
    if match["count"]:
        return requested_number(match["count"])
    return 1 if match["selector"] == "แรก" else None


def is_recipe_reference(question):
    text = tidy(question)
    detail = text.removeprefix("แล้ว").strip()
    return bool(REFERENCE.search(text) or DETAIL_ONLY.fullmatch(detail) or ASK_MISSING.search(text) or ASK_WHY.fullmatch(text)
                or (FOLLOW_DETAIL.match(text) and (ASK_TIME.search(text) or ASK_SERVINGS.search(text)
                                                   or ASK_AMOUNT.match(detail))))


def food_family(question):
    return next((family for family in MILD_FAMILIES if family in question), None)


def fits_time(body, requested):
    match = TOTAL_TIME.search(body)
    if not match:
        return False
    minutes = sum(int(high or low) * (60 if unit == "ชั่วโมง" else 1)
                  for low, high, unit in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?\s*(นาที|ชั่วโมง)", match[1]))
    return minutes <= int(requested[1]) * (60 if requested[2] == "ชั่วโมง" else 1)


def pantry_items(question):
    # Normalize conversational connectors first, so phrases such as
    # "มีวุ้นเส้นกับหมูยอ เอามาทำอะไรดี" don't treat "เอามา" as an ingredient.
    text = QUANTITY_PREFIX.sub("", QUANTITY_SUFFIX.sub("", chat_search_text(question)))
    match = re.fullmatch(r"มี\s*(.+?)\s*(?:ทำอะไร(?:กิน)?ดี|ทำอะไรได้บ้าง)", text)
    if not match:
        return []
    items = [term.strip() for term in re.split(r"กับ|และ|[,、]", match[1]) if term.strip()]
    if items:
        items[-1] = re.sub(r"(?:ที่)?เหลือ(?:อยู่)?$", "", items[-1]).strip()
    return [item for item in items if item]


def uses_items(ingredient_text, items):
    ingredients = constraints.normalize(ingredient_text)
    return all(re.search(constraints.INGREDIENTS.get(item, re.escape(item)), ingredients) for item in items)


def lookup_topic(question):
    """Return the complete title or simple ingredient phrase and an optional count."""
    text = chat_search_text(question)
    match = QUANTITY_SUFFIX.search(text) or QUANTITY_PREFIX.match(text)
    count = requested_number(match["count"]) if match else None
    if match:
        text = (text[:match.start()] + text[match.end():]).strip()
    if text.startswith("มี"):
        match = re.fullmatch(r"มี\s*(.+?)\s*(?:ทำอะไร(?:กิน)?ดี|ทำอะไรได้บ้าง)", text)
        if match:
            return constraints.normalize_title(match[1]), count
    text = DETAIL_END.sub("", LOOKUP_PREFIX.sub("", text, count=1).strip())
    return constraints.normalize_title(text), count


def explicit_comparison(engine, question):
    match = COMPARE.fullmatch(tidy(question))
    if not match or not SYNTHESIS.search(question):
        return []
    keys = [engine.keys_by_title.get(lookup_topic(name)[0], ()) for name in match.groups()]
    if all(keys):
        return [engine.documents_by_key[group[0]] for group in keys]
    return []


def direct_answer(question, cards):
    names = [item["recipe_name"] for item in cards]
    if len(cards) == 1:
        recipe = cards[0]
        source = "\n".join(recipe.get(field, "") for field in ("intro", "ingredients", "instructions"))
        for asked, stated, field in ((ASK_TIME, TOTAL_TIME, "เวลารวม"), (ASK_SERVINGS, SERVINGS, "จำนวนเสิร์ฟ")):
            if asked.search(question):
                match = stated.search(source)
                if match:
                    return f"สูตร{names[0]}ระบุ{field} {match[1]} ครับ"
                return f"สูตร{names[0]}ไม่ได้ระบุ{field}ไว้ครับ"
        amount = ASK_AMOUNT.match(tidy(question))
        if amount:
            item = amount[1].strip()
            lines = [line.strip().lstrip("- ") for line in recipe["ingredients"].splitlines() if item in line]
            if lines:
                return f"ส่วนผสมของ{names[0]}ระบุไว้ว่า “{' / '.join(lines)}” ครับ"
            return f"ในรายการส่วนผสมของ{names[0]}ไม่มีปริมาณของ{item}ระบุไว้ครับ"
    if len(cards) == 1 and (ASK_METHOD.search(question) or ASK_INGREDIENTS.search(question)):
        recipe = cards[0]
        want_method = bool(ASK_METHOD.search(question))
        detail = recipe["instructions"] if want_method else recipe["ingredients"]
        if detail:
            lines = [line.strip() for line in detail.splitlines() if line.strip()]
            lead = "\n".join(lines)
            return f"{names[0]}\n\n{lead}"
        return f"สูตร {names[0]} ไม่มีข้อมูลส่วนนี้ในคลังครับ เปิดอ่านต้นฉบับได้ด้านล่าง"
    if not cards:
        return "ยังไม่พบสูตรที่ตรงกับเงื่อนไขนี้ครับ มีวัตถุดิบหรือวิธีปรุงอื่นที่ใช้ได้ไหม?"
    if len(cards) == 1:
        intro = cards[0]["intro"]
        if intro.startswith(names[0]):
            intro = intro[len(names[0]):].lstrip()
        return f"ลองทำ{names[0]}ดูครับ" + (f" {intro}" if intro else "")
    return "แนะนำ " + " · ".join(names) + " ครับ เลือกดูวิธีทำหรือถามต่อจากสูตรด้านล่างได้เลย"
