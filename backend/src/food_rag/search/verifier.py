"""Bounded reranking for Thai requests with verifiable recipe conditions."""

from __future__ import annotations

import re
import os
from dataclasses import dataclass

from . import constraints as constraints


POLICY = "grounded_verifier_v8"
WINDOW = 10
FINAL_SUPPORT_WINDOW = 20

# Cuisine regions are only a positive ranking signal when the query asks for
# that region and the recipe text itself names it. This avoids guessing region
# from a dish title or outside knowledge.
REGIONS = {
    "อาหารเหนือ": re.compile(
        r"อาหาร\s*(?:ภาค)?เหนือ|อาหารล้านนา|อาหารพื้นบ้านล้านนา|ภาคเหนือ|ล้านนา|เครื่องแกง\s*เหนือ"
    ),
    "อาหารเกาหลี": re.compile(r"(?:แนว|สไตล์)\s*เกาหลี|อาหารเกาหลี|ซอสเกาหลี|ไก่ทอดเกาหลี|\bkorean\b", re.I),
}

EXPLICIT_KIND = re.compile(
    r"(?:อยากได้|ขอ(?:แบบ)?|อยากกิน|อยากทำ|อยากลอง)\s*(?:เมนู)?\s*"
    r"(?P<kind>ซุป(?:น้ำใส)?|แกงจืด|ข้าวต้ม|โจ๊ก|สลัด|ไข่ตุ๋น|กับข้าว|อาหารคาว|เครื่องดื่ม|น้ำปั่น|สมูทตี้|ของหวาน|ขนม(?!ปัง|จีน|จีบ)|ของ(?:กิน|ทาน)เล่น|อาหารอินเดีย)"
)
STYLE_KIND = re.compile(r"(?:แนว|สไตล์)\s*(?P<kind>เคบับ)|รส(?:ชาติ)?\s*(?P<flavor>ข้าวซอย)")
KIND_ALIASES = {"แกงจืด": "ซุป", "โจ๊ก": "โจ๊ก", "น้ำปั่น": "เครื่องดื่ม", "สมูทตี้": "เครื่องดื่ม", "ขนม": "ของหวาน",
                "ของกินเล่น": "ของทานเล่น", "กับข้าว": "อาหารคาว"}
BROTH_STYLE_REQUEST = re.compile(
    r"ต้มรวมกัน|ซดน้ำ(?:ซุป)?(?:ร้อน)?(?:\s*[ๆฯ])?(?:ได้|ไหม|หน่อย)?|น้ำซด|"
    r"(?:กับข้าว|เมนู|อาหาร)\s*น้ำ\s*[ๆฯ]"
)
BROTH_FILL_TO_COVER = re.compile(
    r"(?:เติม|ใส่)\s*(?:น้ำเปล่า|น้ำซุป|น้ำสต็อก|น้ำ)\s*ให้ท่วม|"
    r"(?:เติม|ใส่)[^\n]{0,20}(?:น้ำเปล่า|น้ำซุป|น้ำสต็อก)[^\n]{0,20}(?:ให้ท่วม|จนท่วม)", re.I
)
STEW_VEGETABLE_FINISH = re.compile(
    r"(?:ตุ๋น|เคี่ยว)[^\n]{0,180}(?:ผัก[^\n]{0,24})?(?:นุ่ม|เปื่อย)|"
    r"(?:ผัก[^\n]{0,24})(?:นุ่ม|เปื่อย)[^\n]{0,100}(?:ตุ๋น|เคี่ยว)", re.I
)
BREAD_SLICE_REQUEST = re.compile(r"ขนมปัง\s*แผ่น|แผ่น\s*ขนมปัง")
BREAD_SLICE_SOURCE = re.compile(
    r"ขนมปัง[^\n]{0,24}(?:แผ่น|ชิ้น)|(?:แผ่น|ชิ้น)[^\n]{0,24}ขนมปัง|"
    r"\b(?:sliced bread|bread slices|sandwich bread)\b",
    re.I,
)
BREAD_ALTERNATE_FORM = re.compile(r"ขนมปัง\s*(?:บาแก็ต|โรล)|\b(?:baguette|bread roll)\b", re.I)
GENERIC_TREAT_REQUEST = re.compile(
    r"(?:ทำ|อยากทำ|อยากกิน|ขอ|อยากได้)\s*(?:เมนู)?ขนมอะไร(?:\s*ดี|\s*ได้บ้าง)?"
)
BANANA_FRITTER = re.compile(r"^กล้วยทอด(?:\s|$)|^กล้วยแขก(?:\s|$)")
RIPE_BANANA_REQUEST = re.compile(r"กล้วย\s*(?:สุก|งอม)")
MINCE_PORK_PREPARATION = re.compile(
    r"(?:หั่น|นำ)\s*(?:เนื้อ)?หมู[^.!?\n]{0,45}(?:บด|สับให้ละเอียด)"
)
BREAD_SPREAD_TITLE = re.compile(r"^สเปรด\s*ชีส|^cheese\s+spread\b", re.I)
FLATBREAD_SERVING = re.compile(r"โรตี|\b(?:naan|roti)\b|นาน(?=$|\s|และ|หรือ)")
EXPLICIT_INGREDIENTS = re.compile(r"(?:แบบมี|ที่มี|ที่ใส่|ต้องใส่)\s*([^,;!?\n]+)")
AVAILABLE_INGREDIENTS = re.compile(
    r"(?<!\w)(?:อยาก(?:ใช้|เอา)|มี|เหลือ|จาก)\s*(.*?)(?=\s*(?:อยาก|ทำ(?:อะไร|เมนู|ขนม|กับข้าว|แบบ)|ขอ|ต้องการ|ไม่|[!?;]|$))"
)
DAIRY = re.compile(
    r"ไม่\s*(?:กิน|ทาน|เอา|ใส่|ใช้|เติม|มี|อยาก(?:ใส่|กิน|ทาน))?\s*(?:ผลิตภัณฑ์(?:จาก)?นม|นม)"
    r"|งด\s*(?:ผลิตภัณฑ์(?:จาก)?นม|นม)|แพ้\s*นม|dairy[ -]?free"
)
COOKED = r"(?:ต้ม(?:สุก|แล้ว)|สุกแล้ว|ปรุงสุก)"
RAW_STATE = r"(?:แห้ง|ดิบ|ยังไม่สุก|uncooked|dried|raw)"
RELATED_DAIRY = frozenset({"โยเกิร์ต", "ชีส", "ครีม", "เนย"})
NO_STOVETOP = re.compile(
    r"(?:ไม่มี|ไม่(?:มี|ใช้))\s*(?:เตา(?:แก๊ส|ไฟฟ้า)?(?!อบ)|เตาหุงต้ม|stove|cooktop|stovetop)"
)
NO_OVEN = re.compile(r"(?:ไม่มี|ไม่(?:มี|ใช้))\s*(?:เตาอบ|oven)")
AIR_FRYER_ONLY = re.compile(
    r"(?:มี|ใช้ได้)\s*(?:แค่|เพียง|แต่)\s*(?:หม้อทอดไร้น้ำมัน|หม้อทอดลมร้อน|air[ -]?fryer)"
)
AVOID_FRYING = re.compile(
    r"ไม่(?:อยาก(?:จะ)?|ต้องการ(?:จะ)?|เอา|ต้อง)?\s*(?:ไป)?ทอด|งด\s*ทอด|"
    r"\bno\s+(?:deep[ -]?)?frying\b|\bwithout\s+(?:deep[ -]?)?frying\b",
    re.I,
)
FRY_METHODS = frozenset({"ทอด", "ทอดน้ำมันท่วม"})
AVOID_PORK_PIECES = re.compile(
    r"(?:เคี้ยว|กิน|ทาน)[^.!?\n]{0,20}หมู[^.!?\n]{0,12}(?:เป็นชิ้น|ชิ้นใหญ่)"
    r"[^.!?\n]{0,12}(?:ไม่ค่อยไหว|ไม่ไหว)"
)
AVOID_MEAT_PIECES = re.compile(
    r"(?:ไม่(?:เอา|อยากได้|ต้องการ)?|งด)[^.!?\n]{0,24}(?:เนื้อสัตว์|ชิ้นเนื้อ)"
    r"[^.!?\n]{0,20}(?:เป็นชิ้น|ชิ้น|หั่น)|"
    r"(?:ไม่เอา|ไม่อยากได้|ไม่ต้องการ)[^.!?\n]{0,24}(?:เนื้อสัตว์|ชิ้นเนื้อ)"
)
PORK_PIECE_INGREDIENT = re.compile(
    r"หนังหมู|หมูแดง|หมูชิ้น|หมูหั่น|หมูย่าง|เนื้อหมู(?:หั่น|ชิ้น)"
)
MEAT_PIECE_INGREDIENT = re.compile(
    r"(?:หมู|ไก่|เป็ด|เนื้อ(?:วัว|โค|แกะ|แพะ)?|ปลา|แซลมอน|ทูน่า|กุ้ง|ปลาหมึก)"
    r"[^\n,;]{0,24}(?:ชิ้น|หั่น|ย่าง|ทอด|สเต็ก|สเต๊ก|อกไก่)|"
    r"สเต็ก|สเต๊ก|\b(?:steak|pork chop|chicken breast|chicken thigh|fish fillet|meat chunks)\b|"
    r"(?:fried|grilled) chicken\b",
    re.I,
)
STOVETOP_METHODS = frozenset({"ผัด", "ทอด", "ทอดน้ำมันท่วม", "ต้ม", "นึ่ง"})
STOVETOP_ACTION = re.compile(r"ตั้งไฟ|ตั้งกระทะ|ตั้งหม้อ|บนเตา|\b(?:stovetop|cooktop)\b")
MELTED_CHEESE = re.compile(
    r"ชีส[^\n]{0,60}(?:ละลาย|ยืด)|(?:ละลาย|ยืด)[^\n]{0,60}ชีส|มอสซาเรลลา|mozzarella"
)
SPECIFIC_VEGETABLES = frozenset({"แครอท", "กะหล่ำปลี", "แตงกวา", "มะเขือเทศ", "ฟักทอง"})
VEGETABLE_BROTH = re.compile(
    r"น้ำซุป(?:จาก)?ผัก|(?:น้ำ|ก้อน)?สต[็๊]อก(?:จาก)?ผัก|vegetable\s+(?:stock|broth)", re.I
)
CLEAR_SOUP_SOURCE = re.compile(r"น้ำซุป(?:ที่)?ใส|ซุปใส|clear\s+soup", re.I)
NON_CLEAR_SOUP_STYLE = re.compile(r"ต้มแซ่บ|ต้มยำ|ซุปเผ็ด|hot[ -]?and[ -]?sour|tom[ -]?yum", re.I)
CLEAR_SOUP_THICKENING = re.compile(
    r"(?:บด|ปั่น)[^\n]{0,40}(?:ซุป|ถั่ว|ผัก|เนียน|ข้น)|"
    r"(?:ซุป|น้ำแกง)[^\n]{0,24}(?:ข้น|ครีม)|"
    r"(?:นม|ครีม|แป้งสาลี|แป้งข้าวโพด)|\b(?:cream|milk|puree|purée)\b",
    re.I,
)

# Read desired qualities from the request, and look for supporting evidence
# in the finished dish or its preparation. These are preferences, never proof
# that a recipe satisfies a dietary or allergy requirement.
QUALITY_REQUESTS = {
    "เสิร์ฟเย็น": r"(?:เครื่องดื่ม|ขนม|ของหวาน|อยากได้)\s*เย็น|เสิร์ฟเย็น|แบบเย็น",
    "รสเปรี้ยว": r"(?:รส|เครื่องดื่ม|กับข้าว|อยากได้|แบบ)\s*เปรี้ยว|เปรี้ยว\s*ๆ",
    "กรอบ": r"(?:แบบ|ให้|มันฝรั่ง|อยากได้)\s*กรอบ|กรอบ\s*ๆ",
    "เนื้อนุ่ม": r"นุ่ม(?:\s*ๆ)?|นิ่ม(?:\s*ๆ)?",
    "ตัดแบ่ง": r"(?:ตัด|หั่น|แบ่ง)\s*(?:แบ่ง|เป็นชิ้น|เป็นคำ)|(?:เป็น|เป็นแบบ)ชิ้น(?:แบ่ง|ให้)|(?:เซ็ต|เซต)(?:ตัว)?\s*(?:เป็นชิ้น|ตัว)",
    "ชีสยืด": r"(?:ชีส|พาเนียร์|เนยแข็ง)[^.!?\n]{0,30}ยืด|ยืด[^.!?\n]{0,30}(?:ชีส|พาเนียร์|เนยแข็ง)|อยากให้ยืด|ยืด\s*ๆ",
    "ปั่นเนียน": r"(?:ซุป|เครื่องดื่ม|อยากได้|อยากทำ)?[^.!?\n]{0,24}ปั่น[^.!?\n]{0,16}เนียน|ปั่นเนียน|เนื้อเนียน",
}
BLENDED_SMOOTH = re.compile(r"(?:ปั่น|บด)[^\n]{0,35}(?:เนียน|ละเอียด)|(?:เนียน|ละเอียด)[^\n]{0,35}(?:ปั่น|บด)")
PARTIAL_SOUP_BLENDING = re.compile(r"ปั่น(?:บางส่วน|ส่วนหนึ่ง)|blend(?:ed|ing)?\s+(?:part|some)", re.I)
SOFT_TEXTURE_CONFLICT = re.compile(
    r"(?:ให้|จน)\s*(?:ข้าว|เนื้อ|ตัวอาหาร|แป้ง)?\s*(?:แห้ง|กรอบ)|"
    r"(?:ข้าว|เนื้อ|ตัวอาหาร|แป้ง)[^\n]{0,16}(?:แห้ง|กรอบ)|"
    r"(?:ทอด|คั่ว|อบ)[^\n]{0,40}(?:จน|ให้)[^\n]{0,12}(?:แห้งกรอบ|กรอบ)", re.I,
)
# "ปูนิ่ม" names soft-shell crab; it is not evidence that the finished dish
# has a soft texture. Keep this ingredient name from masking a source recipe
# that explicitly finishes crispy.
SOFT_TEXTURE_EVIDENCE = re.compile(r"นุ่ม|(?<!ปู)นิ่ม|เนื้อเนียน|สุกเด้ง|ละมุน", re.I)
COLD_SERVING = re.compile(
    r"เสิร์ฟ(?:แบบ)?เย็น|แช่เย็นก่อนเสิร์ฟ|แช่ตู้เย็น|เทใส่แก้ว[^\n]{0,35}น้ำแข็ง|ใส่น้ำแข็ง"
)
PASSIVE_COOLING = re.compile(r"พัก(?:ไว้)?ให้เย็น(?:ลง)?|พักจนเย็น|ปล่อยให้เย็น|รอให้เย็น")
COLD_SET_DESSERT = re.compile(r"วุ้น|เยลลี่|\bjelly\b")
# Source recipes often list lime or tamarind without the word "juice".
TART_INGREDIENT = re.compile(
    r"(?:น้ำ)?มะนาว|(?:น้ำ)?เลมอน|น้ำส้มสายชู|(?:น้ำ)?ส้มคั้น|(?:orange )juice|(?:น้ำ|ส้ม)?มะขาม(?:เปียก)?|"
    r"\blime(?: juice)?\b|\blemon(?: juice)?\b"
)
TART_NON_FLAVORING_CITRUS = re.compile(
    r"(?:บีบ|เติม|ใส่|หยด)\s*(?:น้ำ)?(?P<citrus>มะนาว|เลมอน|lime|lemon)"
    r"[^\n]{0,28}(?:เล็กน้อย|นิดหน่อย)[^\n]{0,28}(?:ดับคาว|แก้คาว|ตัดคาว|ขจัดคาว)|"
    r"(?:ดับคาว|แก้คาว|ตัดคาว|ขจัดคาว)[^\n]{0,28}(?P<citrus2>มะนาว|เลมอน|lime|lemon)", re.I,
)
THAI_CONDIMENT_TITLE = re.compile(r"^(?:ซอส|น้ำจิ้ม|น้ำสลัด)")
ENGLISH_CONDIMENT_TITLE = re.compile(r"^(?:(?:sauce|dressing)(?:\s+\w+){0,2}|\w+(?:\s+\w+){0,1}\s+(?:sauce|dressing))$", re.I)
OVEN_ACTION = re.compile(rf"(?:{constraints.METHODS['อบ']})|เตาอบ|\boven\b", re.I | re.M)
OPTIONAL_TOASTER_OVEN = re.compile(r"หากใช้เตาอบปิ้งขนมปัง")
TOASTER_STEPS = re.compile(r"(?:ใส่แผ่นขนมปังลงในเครื่องปิ้งขนมปัง|เปิดใช้งานเครื่องปิ้งขนมปัง)")
CRISP_FINISH = re.compile(
    r"(?:จน|ให้|ผิวเริ่ม)(?:เหลือง)?กรอบ|"
    r"(?:ขอบ|ผิว)(?:ด้านนอก|ขนมปัง)?(?:เริ่ม)?กรอบ|กรอบนอก|กรอบทั่ว"
)
PORTION_FINISH = re.compile(
    r"(?:ออกจากพิมพ์|เซ็ตตัว|แข็งตัว|พักให้เย็น)[^\n]{0,120}(?:ตัด|หั่น|แบ่ง|ใส่พิมพ์)"
    r"|(?:ตัด|หั่น|แบ่ง)เป็น(?:ชิ้น|คำ)[^\n]{0,40}(?:ก่อนเสิร์ฟ|ไว้เสิร์ฟ)"
    r"|(?:ถาด|พิมพ์)[^\n]{0,80}(?:ตัด|หั่น|แบ่ง)\s*เป็น\s*(?:ชิ้น|คำ)(?:\s*ๆ)?"
    r"|ใส่[^\n]{0,35}ในพิมพ์[^\n]{0,120}(?:เซ็ตตัว|แข็งตัว)"
)
BAKED_LOAF = re.compile(r"(?:อบ|นึ่ง)[\s\S]{0,500}(?:ออกจากพิมพ์|พักให้เย็นในพิมพ์)")
GELLING_AGENT = re.compile(r"ผงวุ้น|วุ้นผง|เจลาติน|agar(?:-agar)?|gelatin", re.I)
JELLY_FRUIT = re.compile(r"ผลไม้|กล้วย|มะม่วง|สับปะรด|สตรอว์เบอร์|กีวี|ส้ม|\bfruit\b", re.I)
JELLY_MOLD = re.compile(r"(?:แม่)?พิมพ์|mold", re.I)
JELLY_SET_METHOD = re.compile(
    r"(?:วุ้น|เจล(?:ลี่)?|jelly)[^\n]{0,40}(?:แข็งตัว|เซ็ตตัว|เซตตัว|set)|"
    r"(?:แข็งตัว|เซ็ตตัว|เซตตัว|set)[^\n]{0,40}(?:วุ้น|เจล(?:ลี่)?|jelly)", re.I
)


def is_standalone_condiment(title: str) -> bool:
    """Recognize condiment-only titles without matching a dish topped with sauce."""
    title = constraints.normalize(title).strip()
    if THAI_CONDIMENT_TITLE.search(title):
        return True
    return bool(ENGLISH_CONDIMENT_TITLE.fullmatch(title))


def supports_tart_flavor(ingredients: str, method: str) -> bool:
    """Ignore citrus used only in tiny quantities to remove fishy odor."""
    tart_text = ingredients
    for match in TART_NON_FLAVORING_CITRUS.finditer(method):
        citrus = match.group("citrus") or match.group("citrus2")
        if citrus:
            tart_text = re.sub(re.escape(citrus), " ", tart_text, flags=re.I)
    return bool(TART_INGREDIENT.search(tart_text))


def has_required_pork_pieces(ingredients_text: str) -> bool:
    """Only flag explicit pork pieces in required ingredient lines."""
    for line in ingredients_text.splitlines():
        line = line.strip()
        if constraints.OPTIONAL.search(line) or "หรือ" in line:
            continue
        if PORK_PIECE_INGREDIENT.search(line):
            return True
    return False


def has_required_meat_pieces(ingredients_text: str, title: str = "") -> bool:
    """Detect source-listed cuts or meat pieces for an explicit no-chunks request."""
    for line in (title + "\n" + ingredients_text).splitlines():
        line = line.strip()
        if not line or constraints.OPTIONAL.search(line) or "หรือ" in line:
            continue
        if MEAT_PIECE_INGREDIENT.search(line):
            return True
    return False


def requires_oven(method_text: str) -> bool:
    """Return whether the instructions require an oven, honoring explicit alternatives."""
    # A recipe may describe a toaster oven as an optional appliance variant
    # while giving complete toaster steps. That mention alone is not a hard
    # oven requirement.
    optional_toaster_oven = bool(
        OPTIONAL_TOASTER_OVEN.search(method_text) and TOASTER_STEPS.search(method_text)
    )
    for line in method_text.splitlines():
        if not OVEN_ACTION.search(line):
            continue
        if optional_toaster_oven and OPTIONAL_TOASTER_OVEN.search(line):
            continue
        options = re.split(r"\s*(?:หรือ|/|\bor\b)\s*", line, flags=re.I)
        if len(options) > 1 and any(not OVEN_ACTION.search(option) for option in options):
            continue
        return True
    return False


def requested_region(text: str) -> str | None:
    """Read a cuisine region only when it is not directly negated."""
    for region, pattern in REGIONS.items():
        match = pattern.search(text)
        if not match:
            continue
        prefix = text[max(0, match.start() - 18):match.start()]
        if re.search(r"ไม่\s*(?:เอา|กิน|ทาน|อยาก(?:กิน|ได้)|ต้องการ)\s*$", prefix):
            continue
        return region
    return None


@dataclass(frozen=True)
class Request:
    kind: str | None
    explicit_kind: bool
    region: str | None
    required_ingredients: frozenset[str]
    available_ingredients: frozenset[str]
    qualities: frozenset[str]
    avoid_related_dairy: bool
    explicit_dairy: bool
    cooked_ingredients: frozenset[str]
    avoid_stovetop: bool
    avoid_oven: bool
    avoid_frying: bool
    air_fryer_only: bool
    avoid_pork_pieces: bool
    avoid_meat_pieces: bool
    asks_condiment: bool
    excluded_ingredients: frozenset[str] = frozenset()
    clear_soup_requested: bool = False
    bread_slice_requested: bool = False
    broth_style_requested: bool = False


def effective_exclusions(intent: constraints.Intent, request: Request | None) -> frozenset[str]:
    """Expand an explicit no-milk request to documented dairy ingredients."""
    excluded = set(intent.excluded)
    if request and request.avoid_related_dairy:
        excluded.update(RELATED_DAIRY)
        excluded.add("นม")
    return frozenset(excluded)


def request_profile(question: str, intent: constraints.Intent) -> Request:
    text = constraints.normalize(question)
    kind_match = EXPLICIT_KIND.search(intent.lexical_query)
    style_match = STYLE_KIND.search(text)
    kind = KIND_ALIASES.get(kind_match["kind"], kind_match["kind"]) if kind_match else None
    if kind is None and style_match:
        kind = style_match["kind"] or style_match["flavor"]
    if kind in {None, "อาหารคาว"} and BROTH_STYLE_REQUEST.search(text):
        kind = "ข้าวต้ม" if re.search(r"(?<!กับ)ข้าว", text) else "ซุป"
    if kind is None and re.search(r"จิ้ม\s*(?:กับ\s*)?(?:ซอส|น้ำจิ้ม)", text):
        kind = "ของทานเล่น"
    if kind is None:
        kind_priority = ("ของทานเล่น", "ซุปน้ำใส", "ซุป", "เครื่องดื่ม", "ของหวาน",
                         "อาหารอินเดีย", "ไข่ตุ๋น", "สลัด", "ข้าวซอย", "เคบับ", "ขนมปัง")
        kind = next((candidate for candidate in kind_priority if candidate in intent.kinds), None)
        if kind is None and len(intent.kinds) == 1:
            kind = next(iter(intent.kinds))
    required = set()
    for match in EXPLICIT_INGREDIENTS.finditer(intent.lexical_query):
        span = re.split(r"แล้ว|ด้วย|แต่|ไม่|อยาก|ขอ", match[1], maxsplit=1)[0]
        required.update(constraints.matches(span, constraints.INGREDIENTS) & intent.ingredients)
    available = set()
    for match in AVAILABLE_INGREDIENTS.finditer(intent.lexical_query):
        available.update(constraints.matches(match[1], constraints.INGREDIENTS) & intent.ingredients)
    # The generic vegetable detector also matches named vegetables; count a
    # specific item once instead of rewarding it again as generic "ผัก".
    if available & SPECIFIC_VEGETABLES:
        available.discard("ผัก")
    cooked = {
        ingredient for ingredient in intent.ingredients
        if re.search(rf"(?:{constraints.INGREDIENTS[ingredient]})\s*{COOKED}", intent.lexical_query)
    }
    explicit_dairy = bool(DAIRY.search(text))
    # The intent normalizer removes "เป็นชิ้น" for ingredient-exclusion handling.
    # Read requested serving qualities from the untouched question so this signal survives.
    return Request(
        kind=kind,
        explicit_kind=bool(kind_match or style_match)
            or (kind == "ซุป" and bool(BROTH_STYLE_REQUEST.search(text))),
        region=requested_region(text),
        required_ingredients=frozenset(required),
        available_ingredients=frozenset(available),
        qualities=constraints.matches(text, QUALITY_REQUESTS),
        avoid_related_dairy=explicit_dairy or "นม" in intent.excluded,
        explicit_dairy=explicit_dairy,
        cooked_ingredients=frozenset(cooked),
        avoid_stovetop=bool(NO_STOVETOP.search(text)),
        avoid_oven=bool(NO_OVEN.search(text)),
        avoid_frying=bool(AVOID_FRYING.search(text)),
        air_fryer_only=bool(AIR_FRYER_ONLY.search(text)),
        avoid_pork_pieces=bool(AVOID_PORK_PIECES.search(text)),
        avoid_meat_pieces=bool(AVOID_MEAT_PIECES.search(text)),
        asks_condiment=bool(re.search(r"ซอส|น้ำจิ้ม|น้ำสลัด|\b(?:sauce|dressing)\b", text)),
        excluded_ingredients=intent.excluded,
        clear_soup_requested=bool(
            (kind_match and kind_match["kind"] == "แกงจืด")
            or "ซุปน้ำใส" in intent.kinds
        ),
        bread_slice_requested=bool(BREAD_SLICE_REQUEST.search(text)),
        broth_style_requested=bool(BROTH_STYLE_REQUEST.search(text)),
    )


def has_clear_soup_support(
    request: Request, evidence: constraints.RecipeEvidence, sections
) -> bool:
    """Require direct source evidence before promoting a clear-soup recipe."""
    if not request.clear_soup_requested or NON_CLEAR_SOUP_STYLE.search(evidence.title):
        return False
    ingredients_text, method_text = map(constraints.normalize, sections)
    source_text = "\n".join((evidence.title, ingredients_text, method_text))
    if "ซุปน้ำใส" in evidence.kinds or CLEAR_SOUP_SOURCE.search(source_text):
        return True
    # A vegetable-stock soup cooked with vegetables in pieces is clear-style
    # evidence when the source does not thicken or puree it. A stock-only
    # match is insufficient: white-bean soup explicitly mashes beans to thicken.
    boiled_vegetables = re.search(
        r"(?:ต้ม|เคี่ยว|boil|simmer)[^\n]{0,100}(?:ผัก|แครอท|กะหล่ำ|มันฝรั่ง)|"
        r"(?:ผัก|แครอท|กะหล่ำ|มันฝรั่ง)[^\n]{0,80}(?:ต้ม|เคี่ยว|boil|simmer)",
        method_text,
        re.I,
    )
    return bool(
        VEGETABLE_BROTH.search(ingredients_text)
        and boiled_vegetables
        and not CLEAR_SOUP_THICKENING.search("\n".join((ingredients_text, method_text)))
    )


def has_brothy_vegetable_stew_support(
    request: Request, evidence: constraints.RecipeEvidence, sections
) -> bool:
    """Find an ingredient-overlapping vegetable stew finished in ample broth."""
    if not request.broth_style_requested:
        return False
    if not (request.available_ingredients & evidence.ingredient_support):
        return False
    method_text = constraints.normalize(sections[1])
    return bool(
        BROTH_FILL_TO_COVER.search(method_text)
        and STEW_VEGETABLE_FINISH.search(method_text)
    )


def has_bread_slice_form_mismatch(
    request: Request, evidence: constraints.RecipeEvidence, sections
) -> bool:
    """Flag baguette/roll recipes when the user specifically has sliced bread."""
    if not request.bread_slice_requested:
        return False
    source = constraints.normalize("\n".join((evidence.title, sections[0])))
    return bool(BREAD_ALTERNATE_FORM.search(source) and not BREAD_SLICE_SOURCE.search(source))


def has_molded_fruit_jelly(evidence: constraints.RecipeEvidence, sections) -> bool:
    """Require source evidence for a fruit-and-agar jelly set in a mold."""
    ingredients, method = map(constraints.normalize, sections)
    return bool(
        GELLING_AGENT.search(ingredients)
        and JELLY_FRUIT.search(ingredients)
        and JELLY_MOLD.search("\n".join((ingredients, method)))
        and JELLY_SET_METHOD.search(method)
    )


def explicit_support_mismatches(request: Request, evidence: constraints.RecipeEvidence) -> tuple[str, ...]:
    """Return explicit positive requirements that the recipe text does not support."""
    missing = []
    if request.explicit_kind and request.kind and request.kind not in evidence.kinds:
        missing.append(f"kind:{request.kind}")
    if request.region and request.region not in evidence.regions:
        missing.append(f"region:{request.region}")
    # Generic "vegetables" alone is too broad for a strict gate; require
    # multiple explicitly requested ingredients to avoid treating garnish as
    # the central match (for example, "with vegetables and noodles").
    if len(request.required_ingredients) >= 2:
        missing_ingredients = request.required_ingredients - evidence.ingredient_support
        if missing_ingredients:
            missing.append("ingredients:" + ",".join(sorted(missing_ingredients)))
    return tuple(missing)


def available_ingredient_coverage(
    request: Request, evidence: constraints.RecipeEvidence, sections=None,
) -> tuple[int, int]:
    """Count available ingredients supported anywhere and as recipe-defining ingredients."""
    supported = request.available_ingredients & evidence.ingredient_support
    if (sections and "หมูสับ" in request.available_ingredients and "หมู" in evidence.ingredients
            and MINCE_PORK_PREPARATION.search(constraints.normalize(sections[1]))):
        # A source may list pork, then explicitly instruct the cook to mince it.
        supported = supported | {"หมูสับ"}
    # A mention in a title can describe a side/accompaniment (for example,
    # beef skewers served with baguette), so only source-labeled primary
    # ingredients count as recipe-defining evidence here.
    primary = supported & evidence.primary_ingredients
    return len(supported), len(primary)


def bread_and_cheese_serving_fit(request: Request, evidence: constraints.RecipeEvidence) -> bool:
    """Recognize a serving idea using both items, separate from a direct ingredient match."""
    if request.available_ingredients != {"ขนมปัง", "ชีส"} or "ชีส" not in evidence.primary_ingredients:
        return False
    return bool(BREAD_SPREAD_TITLE.search(evidence.title)
                or any(FLATBREAD_SERVING.search(text) for text in evidence.serving_mentions))


def is_available_ingredient_request(intent: constraints.Intent, request: Request) -> bool:
    """Return true only when every positive ingredient is explicitly pantry stock."""
    return bool(
        request.available_ingredients
        and not request.required_ingredients
        and request.available_ingredients == intent.ingredients
    )


def prioritize_explicit_support(question, intent, ranked, evidence_by_key, sections_by_key):
    """Order the final head by source-backed support for parsed positive requests."""
    if intent.exact_title or intent.pair_with or any(row.get("title_lookup") for row in ranked):
        return ranked
    request = request_profile(question, intent)
    use_coverage = os.getenv("RETRIEVAL_EXPERIMENT_COVERAGE", "0") == "1"
    method_match = re.search(r"(?:ของ|เมนู|อาหาร)\s*(ทอด|นึ่ง|อบ|ผัด|ต้ม|ปั่น)", intent.lexical_query)
    explicit_method = bool(method_match)
    dish_method = method_match.group(1) if method_match and os.getenv("RETRIEVAL_EXPERIMENT_DISH_METHOD", "0") == "1" else None
    generic_treat_request = bool(GENERIC_TREAT_REQUEST.search(intent.lexical_query))
    pantry_request = is_available_ingredient_request(intent, request)
    ripe_banana_requested = generic_treat_request and bool(RIPE_BANANA_REQUEST.search(intent.lexical_query))
    open_pantry_request = (pantry_request and not intent.kinds and not intent.methods
                           and not intent.excluded and not request.explicit_kind
                           and not request.region and not request.qualities
                           and not any((request.avoid_related_dairy, request.avoid_stovetop,
                                        request.avoid_oven, request.avoid_frying, request.air_fryer_only,
                                        request.avoid_pork_pieces, request.avoid_meat_pieces)))
    if not (request.explicit_kind or request.region or len(request.required_ingredients) >= 2
            or request.avoid_pork_pieces or request.avoid_meat_pieces or request.air_fryer_only
            or request.qualities or intent.ingredients or intent.kinds):
        return ranked
    head = []
    for position, row in enumerate(ranked[:WINDOW], 1):
        evidence = evidence_by_key[row["recipe_key"]]
        sections = sections_by_key[row["recipe_key"]]
        settable_fruit_jelly = (
            request.kind == "ของหวาน"
            and "ตัดแบ่ง" in request.qualities
            and has_molded_fruit_jelly(evidence, sections)
        )
        parsed_kind_mismatch = bool(intent.kinds and not (intent.kinds & evidence.kinds))
        profile_kind_mismatch = bool(request.explicit_kind and request.kind
                                     and request.kind not in evidence.kinds)
        kind_mismatch = (parsed_kind_mismatch or profile_kind_mismatch) and not settable_fruit_jelly
        # In an open-ended "ขนมอะไรดี" request, a source-labelled snack can
        # still fit when it uses something the user already has. Do not apply
        # this exception to a specified dessert type such as a cold dessert.
        if (generic_treat_request and ("ของทานเล่น" in evidence.kinds or BANANA_FRITTER.search(evidence.title))
                and request.available_ingredients & evidence.ingredient_support):
            kind_mismatch = False
        # A single explicit ingredient is a reliable positive requirement. For
        # larger ingredient lists, the parser may include optional context, so
        # do not turn partial evidence into a ranking gate here.
        unsupported_ingredients = (
            intent.ingredients - evidence.ingredient_support
            if len(intent.ingredients) == 1 else frozenset()
        )
        signals = candidate_signals(request, evidence, sections)
        bread_form_mismatch = has_bread_slice_form_mismatch(
            request, evidence, sections_by_key[row["recipe_key"]]
        )
        unsupported_qualities = {
            quality for quality in request.qualities
            if f"ไม่มีหลักฐานคุณภาพ:{quality}" in signals
        }
        hard_method_conflict = bool(
            request.air_fryer_only and "ต้องยืนหน้าเตาแทนหม้อทอดลมร้อน" in signals
            or request.avoid_stovetop and "ต้องใช้เตา" in signals
            or request.avoid_oven and "ต้องใช้เตาอบ" in signals
            or request.avoid_frying and "ต้องทอดตามสูตร" in signals
        )
        missing = list(explicit_support_mismatches(request, evidence))
        if settable_fruit_jelly:
            missing = [value for value in missing if not value.startswith("kind:")]
        if kind_mismatch:
            missing.append("request_kind:" + (request.kind or ",".join(sorted(intent.kinds - evidence.kinds))))
        if unsupported_ingredients:
            missing.append("intent_ingredients:" + ",".join(sorted(unsupported_ingredients)))
        if unsupported_qualities:
            missing.extend(f"quality:{quality}" for quality in sorted(unsupported_qualities))
        if "ขัดกับเนื้อนุ่มที่ขอ" in signals:
            missing.append("quality:เนื้อนุ่ม")
        if hard_method_conflict:
            missing.append("hard_method_conflict")
        if bread_form_mismatch:
            missing.append("bread_form:sliced_bread_requested")
        if request.avoid_pork_pieces and "pork_piece_conflict" in signals:
            missing.append("pork_piece")
        if request.avoid_meat_pieces and "มีเนื้อสัตว์เป็นชิ้น" in signals:
            missing.append("meat_piece_conflict")
        available_coverage, primary_coverage = (
            available_ingredient_coverage(request, evidence, sections)
            if pantry_request else (0, 0)
        )
        # Preserve explicit conflicts before pantry overlap. A complete match
        # of available ingredients matters more than a partial match, while a
        # candidate with no overlap still loses to one that uses something on
        # hand. Missing quality evidence is soft; a documented conflict with
        # the requested softness remains ahead of this pantry preference.
        hard_missing = any(
            not value.startswith("quality:") or value == "quality:เนื้อนุ่ม"
            for value in missing
        )
        available_tier = (
            0 if available_coverage == len(request.available_ingredients)
            else 1 if available_coverage else 2
        ) if pantry_request else 0
        method_missing = (use_coverage and explicit_method and bool(intent.methods)
                          and not bool(intent.methods & (evidence.methods | evidence.supplemental_methods)))
        multi_coverage = (len(intent.ingredients - evidence.ingredient_support)
                          if use_coverage and len(intent.ingredients) >= 2
                          and not request.available_ingredients else 0)
        # A title naming the cooking method is stronger dish-level evidence than
        # a preparation step such as frying garlic for a curry. This is a soft
        # ordering signal: keep candidates whose title omits the method.
        dish_method_missing = bool(dish_method and dish_method not in evidence.title)
        head.append((kind_mismatch, len(unsupported_ingredients), hard_method_conflict,
                     hard_missing, available_tier,
                     dish_method_missing, method_missing, multi_coverage,
                     len(unsupported_qualities), bool(missing),
                     -available_coverage, -primary_coverage,
                     ripe_banana_requested and "กล้วย" not in evidence.primary_ingredients,
                     "ใช้น้ำซุปผักตรงข้อไม่เอาหมู" not in signals, position, {
            **row,
            "rank_before_explicit": position,
            "explicit_support_mismatches": "|".join(missing),
        }))
    head.sort(key=lambda item: item[:-1])
    result = [item[-1] for item in head] + ranked[WINDOW:]

    if open_pantry_request:
        # When no kind or cooking constraint was requested, documented serving
        # roles can fill slots after the recipes that directly use both items.
        serving_keys = {
            row["recipe_key"] for row in ranked[:FINAL_SUPPORT_WINDOW]
            if bread_and_cheese_serving_fit(request, evidence_by_key[row["recipe_key"]])
        }
        if serving_keys:
            def pantry_fit(row):
                key = row["recipe_key"]
                count, _ = available_ingredient_coverage(request, evidence_by_key[key])
                return 0 if count == len(request.available_ingredients) else 1 if key in serving_keys else 2

            result = sorted(result[:FINAL_SUPPORT_WINDOW], key=pantry_fit) + result[FINAL_SUPPORT_WINDOW:]

    # A source-backed regional alias can be buried just past the finalizer's
    # normal 10-item window by BGE fusion. Rescue at most one such recipe, and
    # only when it replaces a Top 5 recipe with no evidence for the requested
    # region. Keep all other queries' 10-item ordering unchanged.
    if request.region:
        for candidate in ranked[WINDOW:FINAL_SUPPORT_WINDOW]:
            evidence = evidence_by_key[candidate["recipe_key"]]
            if (request.region not in evidence.regions
                    or explicit_support_mismatches(request, evidence)):
                continue
            target = next((index for index in range(min(5, len(result)) - 1, -1, -1)
                           if request.region not in evidence_by_key[result[index]["recipe_key"]].regions), None)
            if target is not None:
                result.remove(candidate)
                result.insert(target, candidate)
                break
    # A clear-soup request can rescue one explicitly source-supported broth
    # recipe from just beyond the normal finalizer head. This uses recipe text
    # only and is scoped to queries that ask for แกงจืด/ซุปน้ำใส.
    if request.clear_soup_requested:
        for candidate in ranked[WINDOW:FINAL_SUPPORT_WINDOW]:
            candidate_key = candidate["recipe_key"]
            if not has_clear_soup_support(
                request, evidence_by_key[candidate_key], sections_by_key[candidate_key]
            ):
                continue
            target = next((index for index in range(min(5, len(result)) - 1, -1, -1)
                           if not has_clear_soup_support(
                               request,
                               evidence_by_key[result[index]["recipe_key"]],
                               sections_by_key[result[index]["recipe_key"]],
                           )), None)
            if target is not None:
                result.remove(candidate)
                result.insert(target, candidate)
                break
    # A settable fruit jelly may live inside a beverage source document.
    # For dessert requests that explicitly ask for a set piece, let the
    # source-backed jelly component compete with recipes whose category alone
    # matches but whose method does not show a settable texture.
    if request.kind == "ของหวาน" and "ตัดแบ่ง" in request.qualities:
        for candidate in ranked[WINDOW:FINAL_SUPPORT_WINDOW]:
            candidate_key = candidate["recipe_key"]
            evidence = evidence_by_key[candidate_key]
            sections = sections_by_key[candidate_key]
            if not has_molded_fruit_jelly(evidence, sections):
                continue
            if evidence.violations(effective_exclusions(intent, request)):
                continue
            if request.avoid_oven and requires_oven(sections[1]):
                continue
            target = next((index for index in range(min(5, len(result)) - 1, -1, -1)
                           if not (
                               PORTION_FINISH.search(sections_by_key[result[index]["recipe_key"]][1])
                               or BAKED_LOAF.search(sections_by_key[result[index]["recipe_key"]][1])
                               or has_molded_fruit_jelly(
                                   evidence_by_key[result[index]["recipe_key"]],
                                   sections_by_key[result[index]["recipe_key"]],
                               )
                           )), None)
            if target is not None:
                result.remove(candidate)
                result.insert(target, candidate)
                break
    # A recipe titled as a stew may still fit a request to simmer available
    # vegetables in broth. Rescue only when the source explicitly adds enough
    # water/broth to cover and simmers vegetables until tender.
    if request.broth_style_requested and request.available_ingredients:
        for candidate in ranked[WINDOW:FINAL_SUPPORT_WINDOW]:
            candidate_key = candidate["recipe_key"]
            evidence = evidence_by_key[candidate_key]
            if evidence.violations(effective_exclusions(intent, request)):
                continue
            if not has_brothy_vegetable_stew_support(
                request, evidence, sections_by_key[candidate_key]
            ):
                continue
            target = next((index for index in range(min(5, len(result)) - 1, -1, -1)
                           if not has_brothy_vegetable_stew_support(
                               request,
                               evidence_by_key[result[index]["recipe_key"]],
                               sections_by_key[result[index]["recipe_key"]],
                           )), None)
            if target is not None:
                result.remove(candidate)
                result.insert(target, candidate)
                break
    return result


def candidate_signals(request: Request, evidence: constraints.RecipeEvidence, sections) -> dict[str, int]:
    signals = {}
    if request.region and request.region in evidence.regions:
        # Give explicit source-backed cuisine evidence enough weight to survive
        # downstream rank fusion while keeping it a soft signal.
        signals["มีหลักฐานอาหารตามภูมิภาค"] = 6
    if is_standalone_condiment(evidence.title) and not request.asks_condiment:
        signals["เป็นเครื่องปรุงไม่ใช่เมนูหลัก"] = -8
    if request.kind in evidence.kinds:
        signals["ตรงประเภทที่ขอ"] = 3
    matched = request.required_ingredients & evidence.ingredient_support
    if matched:
        signals["ตรงวัตถุดิบที่ขอ"] = 3 if matched == request.required_ingredients else 1
    core_targets = request.required_ingredients or request.available_ingredients
    if core_targets and (
        core_targets <= evidence.primary_ingredients
        or core_targets <= constraints.matches(evidence.title, constraints.INGREDIENTS)
    ):
        # Require all requested/available ingredients to be named as core
        # ingredients or in the recipe title. This avoids promoting a dish
        # that matches only one of several ingredients (for example, chicken
        # without the requested spaghetti).
        signals["ตรงส่วนผสมหลักครบตามที่ขอ"] = 3
    ingredients_text = constraints.normalize(sections[0])
    method_text = constraints.normalize(sections[1])
    if has_bread_slice_form_mismatch(request, evidence, sections):
        signals["ใช้บาแก็ตหรือขนมปังโรลแทนขนมปังแผ่น"] = -5
    if has_clear_soup_support(request, evidence, sections):
        signals["มีหลักฐานซุปน้ำใส"] = 3
    if request.avoid_pork_pieces and has_required_pork_pieces(ingredients_text):
        signals["pork_piece_conflict"] = -8
    if request.avoid_meat_pieces and has_required_meat_pieces(ingredients_text, evidence.title):
        signals["มีเนื้อสัตว์เป็นชิ้น"] = -8
    cooked_state_mismatches = {
        ingredient for ingredient in request.cooked_ingredients
        if re.search(
            rf"(?:{constraints.INGREDIENTS[ingredient]})[^\n,;]{{0,24}}{RAW_STATE}"
            rf"|{RAW_STATE}[^\n,;]{{0,24}}(?:{constraints.INGREDIENTS[ingredient]})",
            ingredients_text,
        )
    }
    available = (request.available_ingredients & evidence.ingredient_support) - cooked_state_mismatches
    if available:
        signals["ใช้วัตถุดิบที่มี"] = max(1, round(4 * len(available) / len(request.available_ingredients)))
    # A source-listed vegetable broth is direct evidence that a soup's base
    # does not rely on pork. Missing pork from an incomplete ingredient list
    # alone is not treated as proof.
    if (request.kind == "ซุป" and "หมู" in request.excluded_ingredients
            and "หมู" not in evidence.violations(frozenset({"หมู"}))
            and VEGETABLE_BROTH.search(ingredients_text)):
        signals["ใช้น้ำซุปผักตรงข้อไม่เอาหมู"] = 4
    if cooked_state_mismatches:
        signals["สูตรระบุวัตถุดิบแห้งหรือดิบ"] = -4
    if request.cooked_ingredients:
        if any(re.search(rf"(?:{constraints.INGREDIENTS[item]})\s*{COOKED}", ingredients_text)
               for item in request.cooked_ingredients):
            signals["ใช้วัตถุดิบที่ปรุงสุกแล้ว"] = 3
    if request.avoid_related_dairy:
        if request.explicit_dairy:
            dairy_conflicts = evidence.violations(RELATED_DAIRY | {"นม"})
            if dairy_conflicts:
                signals["ส่วนผสมนมตามข้อห้าม"] = -6
        elif evidence.violations(RELATED_DAIRY):
            # “ไม่ใส่นม” can mean milk only. Prefer a less ambiguous result,
            # while retaining the original candidate and exposing the signal.
            signals["มีส่วนผสมจากนม"] = -4
    if request.avoid_stovetop:
        method_hits = set(evidence.methods | evidence.supplemental_methods) & STOVETOP_METHODS
        actions = constraints.normalize(sections[1])
        if method_hits or STOVETOP_ACTION.search(actions):
            signals["ต้องใช้เตา"] = -8
    if request.avoid_oven and requires_oven(sections[1]):
        signals["ต้องใช้เตาอบ"] = -8
    if request.avoid_frying and evidence.violations(FRY_METHODS):
        # RecipeEvidence honors alternatives such as "fry or air fry"; only
        # flag a recipe when every documented path requires frying.
        signals["ต้องทอดตามสูตร"] = -8
    if request.air_fryer_only:
        if "หม้อทอดไร้น้ำมัน" in evidence.methods:
            signals["มีวิธีใช้หม้อทอดไร้น้ำมัน"] = 5
        elif requires_oven(sections[1]):
            signals["ต้องใช้เตาอบแทนหม้อทอดลมร้อน"] = -5
        elif (evidence.methods | evidence.supplemental_methods) & STOVETOP_METHODS or STOVETOP_ACTION.search(
            constraints.normalize(sections[1])
        ):
            signals["ต้องยืนหน้าเตาแทนหม้อทอดลมร้อน"] = -8
        else:
            signals["ไม่มีหลักฐานใช้หม้อทอดไร้น้ำมัน"] = -2
    if request.kind == "ซุปน้ำใส" and "ซุป" in evidence.kinds and "ซุปน้ำใส" not in evidence.kinds:
        signals["เป็นซุปแต่ไม่มีหลักฐานว่าเป็นน้ำใส"] = -2
    if (request.kind == "ของหวาน" and "ตัดแบ่ง" in request.qualities
            and has_molded_fruit_jelly(evidence, sections)):
        signals["มีวุ้นผลไม้ที่เซ็ตตัวในพิมพ์"] = 5
    if request.qualities:
        ingredients, method = map(constraints.normalize, sections)
        if "เนื้อนุ่ม" in request.qualities:
            # Only demote when the source's preparation explicitly finishes dry/crisp.
            # Missing wording about softness remains neutral.
            source_text = "\n".join((evidence.title, ingredients, method))
            if SOFT_TEXTURE_EVIDENCE.search(evidence.title):
                signals["ชื่อสูตรระบุเนื้อนุ่ม"] = 5
            elif SOFT_TEXTURE_EVIDENCE.search(method):
                signals["วิธีทำระบุเนื้อนุ่ม"] = 2
            elif SOFT_TEXTURE_EVIDENCE.search(ingredients):
                signals["วัตถุดิบระบุเนื้อนุ่ม"] = 1
            if (SOFT_TEXTURE_CONFLICT.search(method)
                    and not SOFT_TEXTURE_EVIDENCE.search(source_text)):
                signals["ขัดกับเนื้อนุ่มที่ขอ"] = -4
        set_cold_dessert = (
            request.kind == "ของหวาน"
            and bool(COLD_SET_DESSERT.search(evidence.title))
            and bool(re.search(r"เซ็ตตัว|แข็งตัว", method))
        )
        cooled_drink = "เครื่องดื่ม" in evidence.kinds and bool(PASSIVE_COOLING.search(method))
        supported = {
            "เสิร์ฟเย็น": COLD_SERVING.search(method) or set_cold_dessert or cooled_drink or
                ("เครื่องดื่ม" in evidence.kinds and re.search(r"น้ำแข็ง|น้ำเย็น", ingredients)),
            "รสเปรี้ยว": supports_tart_flavor(ingredients, method)
                and not is_standalone_condiment(evidence.title),
            "กรอบ": CRISP_FINISH.search(method),
            "ตัดแบ่ง": (PORTION_FINISH.search(method) or BAKED_LOAF.search(method)
                        or has_molded_fruit_jelly(evidence, sections)),
            "ชีสยืด": request.kind == "ของทานเล่น" and "ของทานเล่น" in evidence.kinds
                and "ชีส" in evidence.ingredients
                and bool(MELTED_CHEESE.search("\n".join((ingredients, method)))),
            # A source that already blends part of a soup can support a small
            # adjustment to blend the whole batch; keep this weaker than an
            # explicit instruction to blend until smooth.
            "ปั่นเนียน": bool(
                BLENDED_SMOOTH.search(method)
                or ("ซุป" in evidence.kinds and PARTIAL_SOUP_BLENDING.search(method))
            ),
        }
        for quality in sorted(request.qualities):
            if quality == "เนื้อนุ่ม":
                continue
            if supported[quality]:
                if (quality == "ปั่นเนียน" and not BLENDED_SMOOTH.search(method)
                        and "ซุป" in evidence.kinds and PARTIAL_SOUP_BLENDING.search(method)):
                    signals[quality] = 2
                else:
                    signals[quality] = 3 if quality == "รสเปรี้ยว" else 4
            else:
                signals[f"ไม่มีหลักฐานคุณภาพ:{quality}"] = -2
    return signals


def verify_ranking(question, intent, ranked, evidence_by_key, sections_by_key, *, window=WINDOW):
    """Reorder only the head of the original ranking, with inspectable evidence."""
    if intent.exact_title or intent.pair_with or any(row.get("title_lookup") for row in ranked):
        return ranked
    request = request_profile(question, intent)
    head = []
    for position, row in enumerate(ranked[:window], 1):
        key = row["recipe_key"]
        signals = candidate_signals(request, evidence_by_key[key], sections_by_key[key])
        primary_ingredient_bonus = 2 if signals.get("ตรงส่วนผสมหลักครบตามที่ขอ") else 0
        adjustment = max(-8, min(10, sum(signals.values()) - 3 * bool(primary_ingredient_bonus)))
        head.append((position - adjustment - primary_ingredient_bonus, position, {
            **row, "rank_before_verifier": position,
            "verifier_adjustment": adjustment, "verifier_signals": "|".join(signals),
            "primary_ingredient_bonus": primary_ingredient_bonus,
        }))
    head.sort(key=lambda item: item[:2])
    return [row for _, _, row in head] + ranked[window:]
