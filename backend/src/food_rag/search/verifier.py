"""Bounded reranking for Thai requests with verifiable recipe conditions."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from . import constraints

POLICY = "grounded_verifier_v8"
WINDOW = 10

REGIONS = {
    name: re.compile(pattern, re.I)
    for name, pattern in constraints.REGION_EVIDENCE.items()
}

EXPLICIT_KIND = re.compile(
    r"(?:อยากได้|ขอ(?:แบบ)?|อยากกิน|อยากทำ|อยากลอง)\s*(?:เมนู)?\s*"
    r"(?P<kind>ซุป(?:น้ำใส)?|แกงจืด|ข้าวต้ม|โจ๊ก|สลัด|กับข้าว|อาหารคาว|เครื่องดื่ม|น้ำปั่น|สมูทตี้|ของหวาน|ขนม(?!ปัง|จีน|จีบ)|ของ(?:กิน|ทาน)เล่น|อาหารอินเดีย)"
)
KIND_ALIASES = {
    "แกงจืด": "ซุป",
    "โจ๊ก": "โจ๊ก",
    "น้ำปั่น": "เครื่องดื่ม",
    "สมูทตี้": "เครื่องดื่ม",
    "ขนม": "ของหวาน",
    "ของกินเล่น": "ของทานเล่น",
    "กับข้าว": "อาหารคาว",
}
BROTH_STYLE_REQUEST = re.compile(
    r"ต้มรวมกัน|ซดน้ำ(?:ซุป)?(?:ร้อน)?(?:\s*[ๆฯ])?(?:ได้|ไหม|หน่อย)?|น้ำซด|"
    r"(?:กับข้าว|เมนู|อาหาร)\s*น้ำ\s*[ๆฯ]"
)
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
AVOID_MEAT_PIECES = re.compile(
    r"(?:ไม่(?:เอา|อยากได้|ต้องการ)?|งด)[^.!?\n]{0,24}(?:เนื้อสัตว์|ชิ้นเนื้อ)"
    r"[^.!?\n]{0,20}(?:เป็นชิ้น|ชิ้น|หั่น)|"
    r"(?:ไม่เอา|ไม่อยากได้|ไม่ต้องการ)[^.!?\n]{0,24}(?:เนื้อสัตว์|ชิ้นเนื้อ)|"
    r"(?:เคี้ยว|กิน|ทาน)[^.!?\n]{0,20}(?:เนื้อสัตว์|หมู|ไก่|เนื้อ)[^.!?\n]{0,12}(?:เป็นชิ้น|ชิ้นใหญ่)[^.!?\n]{0,12}(?:ไม่ค่อยไหว|ไม่ไหว)"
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

QUALITY_REQUESTS = {
    "เสิร์ฟเย็น": r"(?:เครื่องดื่ม|ขนม|ของหวาน|อยากได้)\s*เย็น|เสิร์ฟเย็น|แบบเย็น",
    "รสเปรี้ยว": r"(?:รส|เครื่องดื่ม|กับข้าว|อยากได้|แบบ)\s*เปรี้ยว|เปรี้ยว\s*ๆ",
    "กรอบ": r"(?:แบบ|ให้|มันฝรั่ง|อยากได้)\s*กรอบ|กรอบ\s*ๆ",
    "เนื้อนุ่ม": r"นุ่ม(?:\s*ๆ)?|นิ่ม(?:\s*ๆ)?",
    "ตัดแบ่ง": r"(?:ตัด|หั่น|แบ่ง)\s*(?:แบ่ง|เป็นชิ้น|เป็นคำ)|(?:เป็น|เป็นแบบ)ชิ้น(?:แบ่ง|ให้)|(?:เซ็ต|เซต)(?:ตัว)?\s*(?:เป็นชิ้น|ตัว)",
    "ชีสยืด": r"(?:ชีส|พาเนียร์|เนยแข็ง)[^.!?\n]{0,30}ยืด|ยืด[^.!?\n]{0,30}(?:ชีส|พาเนียร์|เนยแข็ง)|อยากให้ยืด|ยืด\s*ๆ",
    "ปั่นเนียน": r"(?:ซุป|เครื่องดื่ม|อยากได้|อยากทำ)?[^.!?\n]{0,24}ปั่น[^.!?\n]{0,16}เนียน|ปั่นเนียน|เนื้อเนียน",
}
BLENDED_SMOOTH = re.compile(
    r"(?:ปั่น|บด)[^\n]{0,35}(?:เนียน|ละเอียด)|(?:เนียน|ละเอียด)[^\n]{0,35}(?:ปั่น|บด)"
)
SOFT_TEXTURE_CONFLICT = re.compile(
    r"(?:ให้|จน)\s*(?:ข้าว|เนื้อ|ตัวอาหาร|แป้ง)?\s*(?:แห้ง|กรอบ)|"
    r"(?:ข้าว|เนื้อ|ตัวอาหาร|แป้ง)[^\n]{0,16}(?:แห้ง|กรอบ)|"
    r"(?:ทอด|คั่ว|อบ)[^\n]{0,40}(?:จน|ให้)[^\n]{0,12}(?:แห้งกรอบ|กรอบ)",
    re.I,
)
SOFT_TEXTURE_EVIDENCE = re.compile(r"นุ่ม|(?<!ปู)นิ่ม|เนื้อเนียน|สุกเด้ง|ละมุน", re.I)
COLD_SERVING = re.compile(
    r"เสิร์ฟ(?:แบบ)?เย็น|แช่เย็นก่อนเสิร์ฟ|แช่ตู้เย็น|เทใส่แก้ว[^\n]{0,35}น้ำแข็ง|ใส่น้ำแข็ง"
)
PASSIVE_COOLING = re.compile(r"พัก(?:ไว้)?ให้เย็น(?:ลง)?|พักจนเย็น|ปล่อยให้เย็น|รอให้เย็น")
COLD_SET_DESSERT = re.compile(r"วุ้น|เยลลี่|\bjelly\b")
TART_INGREDIENT = re.compile(
    r"(?:น้ำ)?มะนาว|(?:น้ำ)?เลมอน|น้ำส้มสายชู|(?:น้ำ)?ส้มคั้น|(?:orange )juice|"
    r"(?:น้ำ|ส้ม)?มะขาม(?:เปียก)?|\blime(?: juice)?\b|\blemon(?: juice)?\b"
)
THAI_CONDIMENT_TITLE = re.compile(r"^(?:ซอส|น้ำจิ้ม|น้ำสลัด)")
ENGLISH_CONDIMENT_TITLE = re.compile(
    r"^(?:(?:sauce|dressing)(?:\s+\w+){0,2}|\w+(?:\s+\w+){0,1}\s+(?:sauce|dressing))$",
    re.I,
)
OVEN_ACTION = re.compile(rf"(?:{constraints.METHODS['อบ']})|เตาอบ|\boven\b", re.I | re.M)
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


def is_standalone_condiment(title: str) -> bool:
    """Recognize condiment-only titles without matching a dish topped with sauce."""
    title = constraints.normalize(title).strip()
    if THAI_CONDIMENT_TITLE.search(title):
        return True
    return bool(ENGLISH_CONDIMENT_TITLE.fullmatch(title))


def supports_tart_flavor(ingredients: str) -> bool:
    """Check whether recipe ingredients include a sour/tart ingredient."""
    return bool(TART_INGREDIENT.search(ingredients))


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
    """Return whether instructions require an oven, honoring explicit alternatives."""
    for line in method_text.splitlines():
        if not OVEN_ACTION.search(line):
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
    avoid_meat_pieces: bool
    asks_condiment: bool
    excluded_ingredients: frozenset[str] = frozenset()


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
    kind = KIND_ALIASES.get(kind_match["kind"], kind_match["kind"]) if kind_match else None
    if kind in {None, "อาหารคาว"} and BROTH_STYLE_REQUEST.search(text):
        kind = "ข้าวต้ม" if re.search(r"(?<!กับ)ข้าว", text) else "ซุป"
    if kind is None and re.search(r"จิ้ม\s*(?:กับ\s*)?(?:ซอส|น้ำจิ้ม)", text):
        kind = "ของทานเล่น"
    if kind is None:
        kind_priority = (
            "ของทานเล่น",
            "ซุปน้ำใส",
            "ซุป",
            "เครื่องดื่ม",
            "ของหวาน",
            "อาหารอินเดีย",
            "สลัด",
            "ขนมปัง",
        )
        kind = next((candidate for candidate in kind_priority if candidate in intent.kinds), None)
        if kind is None and len(intent.kinds) == 1:
            kind = next(iter(intent.kinds))

    required: set[str] = set()
    for match in EXPLICIT_INGREDIENTS.finditer(intent.lexical_query):
        span = re.split(r"แล้ว|ด้วย|แต่|ไม่|อยาก|ขอ", match[1], maxsplit=1)[0]
        required.update(constraints.matches(span, constraints.INGREDIENTS) & intent.ingredients)

    available: set[str] = set()
    for match in AVAILABLE_INGREDIENTS.finditer(intent.lexical_query):
        available.update(constraints.matches(match[1], constraints.INGREDIENTS) & intent.ingredients)
    if available & SPECIFIC_VEGETABLES:
        available.discard("ผัก")

    cooked = {
        ingredient
        for ingredient in intent.ingredients
        if re.search(rf"(?:{constraints.INGREDIENTS[ingredient]})\s*{COOKED}", intent.lexical_query)
    }
    explicit_dairy = bool(DAIRY.search(text))
    return Request(
        kind=kind,
        explicit_kind=bool(kind_match) or (kind == "ซุป" and bool(BROTH_STYLE_REQUEST.search(text))),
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
        avoid_meat_pieces=bool(AVOID_MEAT_PIECES.search(text)),
        asks_condiment=bool(re.search(r"ซอส|น้ำจิ้ม|น้ำสลัด|\b(?:sauce|dressing)\b", text)),
        excluded_ingredients=intent.excluded,
    )


def explicit_support_mismatches(
    request: Request, evidence: constraints.RecipeEvidence
) -> tuple[str, ...]:
    """Return explicit positive requirements that the recipe text does not support."""
    missing = []
    if request.explicit_kind and request.kind and request.kind not in evidence.kinds:
        missing.append(f"kind:{request.kind}")
    if request.region and request.region not in evidence.regions:
        missing.append(f"region:{request.region}")
    if len(request.required_ingredients) >= 2:
        missing_ingredients = request.required_ingredients - evidence.ingredient_support
        if missing_ingredients:
            missing.append("ingredients:" + ",".join(sorted(missing_ingredients)))
    return tuple(missing)


def available_ingredient_coverage(
    request: Request, evidence: constraints.RecipeEvidence, sections=None
) -> tuple[int, int]:
    """Count available ingredients supported anywhere and as recipe-defining ingredients."""
    supported = request.available_ingredients & evidence.ingredient_support
    primary = supported & evidence.primary_ingredients
    return len(supported), len(primary)


def is_available_ingredient_request(intent: constraints.Intent, request: Request) -> bool:
    """Return true only when every positive ingredient is explicitly pantry stock."""
    return bool(
        request.available_ingredients
        and not request.required_ingredients
        and request.available_ingredients == intent.ingredients
    )


def _equipment_signals(
    request: Request, evidence: constraints.RecipeEvidence, method_text: str
) -> dict[str, int]:
    signals: dict[str, int] = {}
    if request.avoid_stovetop:
        method_hits = set(evidence.methods | evidence.supplemental_methods) & STOVETOP_METHODS
        if method_hits or STOVETOP_ACTION.search(method_text):
            signals["ต้องใช้เตา"] = -8
    if request.avoid_oven and requires_oven(method_text):
        signals["ต้องใช้เตาอบ"] = -8
    if request.avoid_frying and evidence.violations(FRY_METHODS):
        signals["ต้องทอดตามสูตร"] = -8
    if request.air_fryer_only:
        if "หม้อทอดไร้น้ำมัน" in evidence.methods:
            signals["มีวิธีใช้หม้อทอดไร้น้ำมัน"] = 5
        elif requires_oven(method_text):
            signals["ต้องใช้เตาอบแทนหม้อทอดลมร้อน"] = -5
        elif (evidence.methods | evidence.supplemental_methods) & STOVETOP_METHODS or STOVETOP_ACTION.search(
            method_text
        ):
            signals["ต้องยืนหน้าเตาแทนหม้อทอดลมร้อน"] = -8
        else:
            signals["ไม่มีหลักฐานใช้หม้อทอดไร้น้ำมัน"] = -2
    return signals


def _quality_signals(
    request: Request,
    evidence: constraints.RecipeEvidence,
    ingredients: str,
    method: str,
) -> dict[str, int]:
    signals: dict[str, int] = {}
    if not request.qualities:
        return signals
    if "เนื้อนุ่ม" in request.qualities:
        source_text = "\n".join((evidence.title, ingredients, method))
        if SOFT_TEXTURE_EVIDENCE.search(evidence.title):
            signals["ชื่อสูตรระบุเนื้อนุ่ม"] = 5
        elif SOFT_TEXTURE_EVIDENCE.search(method):
            signals["วิธีทำระบุเนื้อนุ่ม"] = 2
        elif SOFT_TEXTURE_EVIDENCE.search(ingredients):
            signals["วัตถุดิบระบุเนื้อนุ่ม"] = 1
        if SOFT_TEXTURE_CONFLICT.search(method) and not SOFT_TEXTURE_EVIDENCE.search(source_text):
            signals["ขัดกับเนื้อนุ่มที่ขอ"] = -4

    set_cold_dessert = (
        request.kind == "ของหวาน"
        and bool(COLD_SET_DESSERT.search(evidence.title))
        and bool(re.search(r"เซ็ตตัว|แข็งตัว", method))
    )
    cooled_drink = "เครื่องดื่ม" in evidence.kinds and bool(PASSIVE_COOLING.search(method))
    supported = {
        "เสิร์ฟเย็น": (
            COLD_SERVING.search(method)
            or set_cold_dessert
            or cooled_drink
            or ("เครื่องดื่ม" in evidence.kinds and re.search(r"น้ำแข็ง|น้ำเย็น", ingredients))
        ),
        "รสเปรี้ยว": supports_tart_flavor(ingredients) and not is_standalone_condiment(evidence.title),
        "กรอบ": CRISP_FINISH.search(method),
        "ตัดแบ่ง": PORTION_FINISH.search(method) or BAKED_LOAF.search(method),
        "ชีสยืด": (
            request.kind == "ของทานเล่น"
            and "ของทานเล่น" in evidence.kinds
            and "ชีส" in evidence.ingredients
            and bool(MELTED_CHEESE.search("\n".join((ingredients, method))))
        ),
        "ปั่นเนียน": bool(BLENDED_SMOOTH.search(method)),
    }
    for quality in sorted(request.qualities):
        if quality == "เนื้อนุ่ม":
            continue
        if supported[quality]:
            signals[quality] = 3 if quality == "รสเปรี้ยว" else 4
        else:
            signals[f"ไม่มีหลักฐานคุณภาพ:{quality}"] = -2
    return signals


def candidate_signals(
    request: Request, evidence: constraints.RecipeEvidence, sections: tuple[str, str]
) -> dict[str, int]:
    signals: dict[str, int] = {}
    if request.region and request.region in evidence.regions:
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
        signals["ตรงส่วนผสมหลักครบตามที่ขอ"] = 3

    ingredients_text = constraints.normalize(sections[0])
    method_text = constraints.normalize(sections[1])
    if request.avoid_meat_pieces and has_required_meat_pieces(ingredients_text, evidence.title):
        signals["มีเนื้อสัตว์เป็นชิ้น"] = -8

    cooked_state_mismatches = {
        ingredient
        for ingredient in request.cooked_ingredients
        if re.search(
            rf"(?:{constraints.INGREDIENTS[ingredient]})[^\n,;]{{0,24}}{RAW_STATE}"
            rf"|{RAW_STATE}[^\n,;]{{0,24}}(?:{constraints.INGREDIENTS[ingredient]})",
            ingredients_text,
        )
    }
    available = (request.available_ingredients & evidence.ingredient_support) - cooked_state_mismatches
    if available:
        signals["ใช้วัตถุดิบที่มี"] = max(1, round(4 * len(available) / len(request.available_ingredients)))
    if cooked_state_mismatches:
        signals["สูตรระบุวัตถุดิบแห้งหรือดิบ"] = -4
    if request.cooked_ingredients and any(
        re.search(rf"(?:{constraints.INGREDIENTS[item]})\s*{COOKED}", ingredients_text)
        for item in request.cooked_ingredients
    ):
        signals["ใช้วัตถุดิบที่ปรุงสุกแล้ว"] = 3

    if request.avoid_related_dairy:
        if request.explicit_dairy and evidence.violations(RELATED_DAIRY | {"นม"}):
            signals["ส่วนผสมนมตามข้อห้าม"] = -6
        elif evidence.violations(RELATED_DAIRY):
            signals["มีส่วนผสมจากนม"] = -4

    signals.update(_equipment_signals(request, evidence, method_text))
    if request.kind == "ซุปน้ำใส" and "ซุป" in evidence.kinds and "ซุปน้ำใส" not in evidence.kinds:
        signals["เป็นซุปแต่ไม่มีหลักฐานว่าเป็นน้ำใส"] = -2
    signals.update(_quality_signals(request, evidence, ingredients_text, method_text))
    return signals


def prioritize_explicit_support(question, intent, ranked, evidence_by_key, sections_by_key):
    """Order the final head by source-backed support for parsed positive requests."""
    if intent.exact_title or intent.pair_with or any(row.get("title_lookup") for row in ranked):
        return ranked
    request = request_profile(question, intent)
    use_coverage = os.getenv("RETRIEVAL_EXPERIMENT_COVERAGE", "0") == "1"
    method_match = re.search(r"(?:ของ|เมนู|อาหาร)\s*(ทอด|นึ่ง|อบ|ผัด|ต้ม|ปั่น)", intent.lexical_query)
    explicit_method = bool(method_match)
    dish_method = (
        method_match.group(1)
        if method_match and os.getenv("RETRIEVAL_EXPERIMENT_DISH_METHOD", "0") == "1"
        else None
    )
    pantry_request = is_available_ingredient_request(intent, request)
    if not (
        request.explicit_kind
        or request.region
        or len(request.required_ingredients) >= 2
        or request.avoid_meat_pieces
        or request.air_fryer_only
        or request.qualities
        or intent.ingredients
        or intent.kinds
    ):
        return ranked

    head = []
    for position, row in enumerate(ranked[:WINDOW], 1):
        evidence = evidence_by_key[row["recipe_key"]]
        sections = sections_by_key[row["recipe_key"]]
        parsed_kind_mismatch = bool(intent.kinds and not (intent.kinds & evidence.kinds))
        profile_kind_mismatch = bool(
            request.explicit_kind and request.kind and request.kind not in evidence.kinds
        )
        kind_mismatch = parsed_kind_mismatch or profile_kind_mismatch
        method_mismatch = bool(
            intent.methods
            and not (intent.methods & (evidence.methods | evidence.supplemental_methods))
        )
        unsupported_ingredients = (
            intent.ingredients - evidence.ingredient_support
            if len(intent.ingredients) == 1
            else frozenset()
        )
        signals = candidate_signals(request, evidence, sections)
        unsupported_qualities = {
            quality for quality in request.qualities if f"ไม่มีหลักฐานคุณภาพ:{quality}" in signals
        }
        hard_method_conflict = bool(
            request.air_fryer_only and "ต้องยืนหน้าเตาแทนหม้อทอดลมร้อน" in signals
            or request.avoid_stovetop and "ต้องใช้เตา" in signals
            or request.avoid_oven and "ต้องใช้เตาอบ" in signals
            or request.avoid_frying and "ต้องทอดตามสูตร" in signals
        )
        missing = list(explicit_support_mismatches(request, evidence))
        if kind_mismatch:
            missing.append(
                "request_kind:" + (request.kind or ",".join(sorted(intent.kinds - evidence.kinds)))
            )
        if method_mismatch:
            missing.append("request_method:" + ",".join(sorted(intent.methods)))
        if unsupported_ingredients:
            missing.append("intent_ingredients:" + ",".join(sorted(unsupported_ingredients)))
        if unsupported_qualities:
            missing.extend(f"quality:{quality}" for quality in sorted(unsupported_qualities))
        if "ขัดกับเนื้อนุ่มที่ขอ" in signals:
            missing.append("quality:เนื้อนุ่ม")
        if hard_method_conflict:
            missing.append("hard_method_conflict")
        if request.avoid_meat_pieces and "มีเนื้อสัตว์เป็นชิ้น" in signals:
            missing.append("meat_piece_conflict")

        available_coverage, primary_coverage = (
            available_ingredient_coverage(request, evidence, sections) if pantry_request else (0, 0)
        )
        hard_missing = any(
            not value.startswith("quality:") or value == "quality:เนื้อนุ่ม" for value in missing
        )
        available_tier = (
            (
                0
                if available_coverage == len(request.available_ingredients)
                else 1
                if available_coverage
                else 2
            )
            if pantry_request
            else 0
        )
        method_missing = (
            use_coverage
            and explicit_method
            and bool(intent.methods)
            and not bool(intent.methods & (evidence.methods | evidence.supplemental_methods))
        )
        multi_coverage = (
            len(intent.ingredients - evidence.ingredient_support)
            if use_coverage and len(intent.ingredients) >= 2 and not request.available_ingredients
            else 0
        )
        dish_method_missing = bool(dish_method and dish_method not in evidence.title)
        head.append(
            (
                kind_mismatch,
                method_mismatch,
                len(unsupported_ingredients),
                hard_method_conflict,
                hard_missing,
                available_tier,
                dish_method_missing,
                method_missing,
                multi_coverage,
                len(unsupported_qualities),
                bool(missing),
                -available_coverage,
                -primary_coverage,
                position,
                {
                    **row,
                    "rank_before_explicit": position,
                    "explicit_support_mismatches": "|".join(missing),
                },
            )
        )
    head.sort(key=lambda item: item[:-1])
    return [item[-1] for item in head] + ranked[WINDOW:]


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
        head.append(
            (
                position - adjustment - primary_ingredient_bonus,
                position,
                {
                    **row,
                    "rank_before_verifier": position,
                    "verifier_adjustment": adjustment,
                    "verifier_signals": "|".join(signals),
                    "primary_ingredient_bonus": primary_ingredient_bonus,
                },
            )
        )
    head.sort(key=lambda item: item[:2])
    return [row for _, _, row in head] + ranked[window:]
