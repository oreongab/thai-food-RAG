"""Derive lightweight recipe evidence for candidate selection and evaluation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property

from .sections import (
    BOOK_FOOTER,
    BOOK_INGREDIENTS,
    BOOK_MEAL_TYPES,
    BOOK_METHOD,
    HEADING,
    recipe_meal_type,
    recipe_sections,
)

__all__ = [
    "BOOK_FOOTER",
    "BOOK_INGREDIENTS",
    "BOOK_MEAL_TYPES",
    "BOOK_METHOD",
    "HEADING",
    "INGREDIENTS",
    "Intent",
    "KINDS",
    "MEAT",
    "METADATA_KIND",
    "METHODS",
    "NO",
    "NO_SOUP_METHOD",
    "NO_STOVE",
    "OPTIONAL",
    "PAIR_REQUEST",
    "PRIMARY_INGREDIENT",
    "REGION_EVIDENCE",
    "RecipeEvidence",
    "SERVING_WITH",
    "STOVETOP_METHODS",
    "SUBSTITUTION_NOTE",
    "TITLE_METHODS",
    "eligible_for_refill",
    "evidence_score",
    "ingredient_conflicts",
    "interpret",
    "matches",
    "normalize",
    "normalize_title",
    "positive_match_tier",
    "recipe_evidence",
    "strip_substitution_notes",
]


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().replace("ํา", "ำ")


def normalize_title(text: str) -> str:
    """Normalize common Thai dish-name spelling variants for exact lookup."""
    value = normalize(text).strip()
    value = re.sub(r"ซีอิ้ว", "ซีอิ๊ว", value)
    value = re.sub(r"\s+", " ", value)
    return value


INGREDIENTS = {
    # Rice is an ingredient in source recipes, but in a user query it is only
    # treated as available when the wording declares it as pantry stock.
    "ข้าว": r"ข้าว(?:สวย|สาร|หอมมะลิ|กล้อง|เหนียว)?(?!โพด|โอ๊ต|โอ๊ตมีล)",
    "หมู": r"หมู|pork|bacon|lard",
    # Keep specific minced pork distinct from chunked pork hock or offal/fat.
    "หมูสับ": r"(?<!มัน)(?<!ตับ)(?<!กระดูกอ่อน)หมู\s*(?:สับ(?!ชิ้น)|บด)|(?:ground|minced) pork",
    "ไก่": r"(?<!ไข่)(?<!ถั่วลูก)ไก่(?!งวง)|chicken",
    "เนื้อวัว": r"เนื้อวัว|เนื้อโค|เนื้อ(?:ใบพาย|ไหล่|น่องลาย)|beef",
    "เนื้อแกะ": r"เนื้อแกะ|ขาแกะ|lamb|mutton",
    "เนื้อแพะ": r"เนื้อแพะ|goat(?: meat)?",
    "ไก่งวง": r"ไก่งวง|เนื้อไก่งวง|turkey",
    "เป็ด": r"เป็ด|duck",
    # Fish sauce is a condiment, not fish meat; keep it as its own ingredient.
    "ปลา": r"(?<!น้ำ)ปลา(?!ย|น)|แซลมอน|ทูน่า|salmon|tuna|\bfish\b(?![ -]?sauce)",
    "น้ำปลา": r"น้ำปลา|ซอส(?:ปรุงรส)?จากปลา|ซอสปลา|เครื่องปรุงจากปลา|\bfish[ -]?sauce\b",
    # Cooking oil is different from oyster sauce and an air fryer that uses no oil.
    "น้ำมัน": r"(?<!ไร้)น้ำมัน(?!หอย|ปลา|เครื่อง|หล่อลื่น)|\b(?:cooking|vegetable|olive|sesame) oil\b",
    "น้ำมันหอย": r"น้ำมันหอย|\boyster\s+sauce\b",
    "กุ้ง": r"กุ้ง|shrimp|prawn",
    "ปลาหมึก": r"ปลาหมึก|หมึก(?:กล้วย|กระดอง)?|squid|calamari",
    "ไข่": r"ไข่(?!มุก|ปลา|แดงก่ำ|แดงเค็ม|เค็ม)|\beggs?\b",
    "ไข่เค็ม": r"ไข่(?:แดง)?เค็ม|salted eggs?",
    "นม": (
        r"ชานม|นม(?:สด|วัว|ข้น|ผง|ระเหย|พร่องมันเนย|ขาดมันเนย)"
        r"|(?:^|[\s,:/(\-]|กับ|มี|ชุ่ม|ใส่|เติม)นม(?=$|[\s:/,)0-9])"
        r"|(?<!coconut )(?<!soy )(?<!almond )(?<!oat )\b(?:evaporated )?milk\b"
    ),
    "แป้ง": r"แป้ง|flour|starch",
    "เนย": r"เนย(?!ถั่ว)|\bbutter\b",
    "ครีม": r"ครีม(?!เทียม)|\bcream\b",
    "โยเกิร์ต": r"โยเกิร์ต|yogurt|yoghurt",
    # Thai substring matching must not read "ผักชีสับ" (chopped coriander) as "ชีส".
    "ชีส": r"(?<!ผัก)ชีส(?!ับ)|เนยแข็ง|พาเนียร์|cheese|paneer",
    "กระเทียม": r"กระเทียม|garlic",
    "น้ำเชื่อม": r"น้ำเชื่อม|syrup",
    "เต้าหู้": r"เต้าหู้|tofu",
    "มันฝรั่ง": r"มันฝรั่ง|potato",
    "ถั่วลูกไก่": r"ถั่วลูกไก่|chickpea",
    "ถั่ว": r"ถั่ว|beans?|legumes?",
    # Exclude coriander (ผักชี) from generic vegetable requests; include named greens.
    "ผัก": r"ผัก(?!ชี)|กะหล่ำปลี|แครอ[ทต]|แตงกวา|มะเขือเทศ|ฟักทอง|ตำลึง|คะน้า|กวางตุ้ง|ปวยเล้ง|spinach|vegetables?",
    "เส้นสปาเกตตี": r"(?:เส้น\s*)?สปาเก[ตต็]+ตี้|\bspaghetti\b",
    "เส้น": (
        r"(?<!เป็น)(?<!เป็น )(?<!ขูด)(?<!ซอย)(?<!ฉีก)(?<!หั่น)(?<!ตัด)เส้น"
        r"(?!สปาเก[ตต็]+ตี้)(?:หมี่|ก๋วยเตี๋ยว|ใหญ่|เล็ก|บะหมี่|วุ้นเส้น|ขนมจีน)?"
        r"|(?<!ซอส)พาสต้า|มักกะโรนี|noodles?|pasta"
    ),
    "แครอท": r"แครอ[ทต]|carrot",
    "กะหล่ำปลี": r"กะหล่ำปลี|cabbage",
    "แตงกวา": r"แตงกวา|cucumber",
    "มะเขือเทศ": r"มะเขือเทศ|tomato",
    "ฟักทอง": r"ฟักทอง|pumpkin",
    "มะม่วง": r"มะม่วง|mango",
    "มะนาว": r"มะนาว|lime",
    "น้ำผึ้ง": r"น้ำผึ้ง|honey",
    "หัวปลี": r"หัวปลี|ปลีกล้วย|\bbanana blossoms?\b|\bbanana flowers?\b",
    "กล้วย": r"(?<!พริก)(?<!พริก )(?<!ปลี)กล้วย|\bbananas?\b(?![\s-]+(?:peppers?|blossoms?|flowers?)\b)",
    "พริกกล้วย": r"พริก\s*กล้วย|\bbanana[\s-]+peppers?\b",
    "กะทิ": r"กะทิ|coconut milk",
    "ขนมปัง": r"(?<!เกล็ด)ขนมปัง|\bbread\b(?![\s-]*crumbs?\b)",
    "เห็ด": r"เห็ด|mushroom",
}

MEAT = frozenset(("หมู", "ไก่", "เนื้อวัว", "เนื้อแกะ", "เนื้อแพะ", "ไก่งวง", "เป็ด", "ปลา", "กุ้ง"))

METHODS = {
    "หม้อทอดไร้น้ำมัน": r"หม้อทอด(?:ไร้น้ำมัน|ลมร้อน)|air[ -]?fryer",
    "ทอด": (
        r"^\s*(?:(?:จากนั้น|เสร็จแล้ว|แล้วจึง)\s*)?ทอด(?!ไร้น้ำมัน|(?:ใน|ด้วย)หม้อทอดไร้น้ำมัน)"
        r"|(?:ลง|ไป|นำมา)ทอด(?!ไร้น้ำมัน|(?:ใน|ด้วย)หม้อทอดไร้น้ำมัน)"
        r"|ทอด(?:ให้|จน|พอ|เสร็จ|ในน้ำมัน|ด้วย(?:น้ำมัน|ไฟ))"
        r"|(?:^|[\s,;])ทอด(?!ไร้น้ำมัน|(?:ใน|ด้วย)หม้อทอดไร้น้ำมัน)(?=[\s\u0e00-\u0e7f])"
        r"|ตั้ง(?:น้ำมัน|กระทะ)[^\n]{0,100}ทอด"
    ),
    "ทอดน้ำมันท่วม": r"น้ำมัน(?:ให้)?ท่วม|ทอด(?:ด้วย)?น้ำมันท่วม|ทอดแบบน้ำมันท่วม|deep[\s-]?fry",
    "ผัด": r"(?:^|[\s]|ลง|ไป)ผัด(?:ให้|จน|กับ|ใน|ไฟ|[ ,]|$)|(?:^|[\s,;])ผัด(?=[\s\u0e00-\u0e7f])",
    "นึ่ง": r"นึ่ง(?:ให้|จน|ใน|ด้วย|ไฟ|ประมาณ|เป็นเวลา)|นำไปนึ่ง|ลงลังถึง|(?:^|[\s,;])นึ่ง(?=[\s\u0e00-\u0e7f])",
    "ต้ม": r"ต้ม(?:ให้|จน|ใน|ด้วย|ไฟ|ประมาณ)|นำไปต้ม|(?:ตั้งหม้อ|ตั้งน้ำ)[^\n]{0,80}เดือด|เคี่ยว|(?:^|[\s,;])ต้ม(?=[\s\u0e00-\u0e7f])",
    "อบ": r"เตาอบ|นำไปอบ|อบ(?:ที่อุณหภูมิ|ไฟ|จน|ประมาณ|เป็นเวลา)|แล้วอบ(?=\s*(?:หรือ|/|$))|(?:^|[\s,;])อบ(?=[\s\u0e00-\u0e7f])",
    "ปั่น": r"นำไปปั่น|เครื่องปั่น|ปั่น(?:ให้|จน|ละเอียด|เข้ากัน)",
}

TITLE_METHODS = {
    "ผัด": r"ผัด",
    "ทอด": r"ทอด|ไข่เจียว|ไข่ดาว|เฟรนช์ฟรายส์|แฮชบราวน์",
}

# General regional/national cuisine markers based solely on explicit cuisine terms.
REGION_EVIDENCE = {
    "อาหารเหนือ": r"อาหาร\s*(?:ภาค)?เหนือ|อาหารล้านนา|อาหารพื้นบ้านล้านนา|ภาคเหนือ|ล้านนา|แบบเหนือ|เครื่องแกง\s*เหนือ",
    "อาหารอีสาน": r"อาหาร\s*(?:ภาค)?อีสาน|แบบอีสาน|สไตล์อีสาน",
    "อาหารใต้": r"อาหาร\s*(?:ภาค)?ใต้|แบบใต้|เครื่องแกง\s*ใต้",
    "อาหารเกาหลี": r"อาหารเกาหลี|(?:แนว|สไตล์)เกาหลี|ซอสเกาหลี|\bkorean\b",
    "อาหารญี่ปุ่น": r"อาหารญี่ปุ่น|(?:แนว|สไตล์)ญี่ปุ่น|\bjapanese\b",
    "อาหารจีน": r"อาหารจีน|(?:แนว|สไตล์)จีน|\bchinese\b",
    "อาหารอินเดีย": r"อาหารอินเดีย|(?:แนว|สไตล์)อินเดีย|\bindian\b|พาเนียร์|มาซาลา|การัมมาซาลา|\bpaneer\b|\bmasala\b|\btandoori\b",
    "อาหารอิตาเลียน": r"อาหารอิตาเลียน|(?:แนว|สไตล์)อิตาเลียน|\bitalian\b",
}

KINDS = {
    "ซุป": r"ซดน้ำ|น้ำซด|แกงจืด|ต้มจืด|ต้มแซ่บ|ต้มยำ(?!แห้ง|ซอส)|ข้าวต้ม(?!แห้ง)|โจ๊ก|สุกี้น้ำ|ซุป|\bsoup\b",
    "ข้าวต้ม": r"ข้าวต้ม(?!แห้ง)|โจ๊ก",
    "โจ๊ก": r"โจ๊ก|ข้าวเละ(?:\s*ๆ)?|ข้าวเปื่อย|ข้าวบด",
    "ซุปน้ำใส": r"ต้มจืด|แกงจืด|น้ำใส|(?:น้ำ)?ซุปใส|clear soup",
    "เครื่องดื่ม": r"เครื่องดื่ม|น้ำปั่น|สมูทตี้|ชง|smoothie|mocktail|lemonade",
    "ของหวาน": r"ของหวาน|ขนมหวาน|ขนมเย็น|ข้าวต้มน้ำวุ้น|ข้าวต้ม[^\n]{0,20}(?:ช็อกโกแลต|โกโก้)|ทำขนม(?!ปัง)|dessert",
    "ของทานเล่น": r"ของ(?:กิน|ทาน)เล่น|อาหารว่าง|ไว้กินเล่น|เอาไว้กินเล่น|หยิบกินเล่น|แซนด์วิช|แซนวิช|sandwich|snack",
    "สลัด": r"สลัด|salad",
    "ขนมปัง": r"ขนมปัง|\bbread\b",
    "อาหารอินเดีย": r"อาหารอินเดีย|\bindian\b|พาเนียร์|มาซาลา|การัมมาซาลา|\bpaneer\b|\bmasala\b|\btandoori\b",
}

METADATA_KIND = {"เครื่องดื่ม", "ของหวาน", "ของทานเล่น"}

FORBIDDEN_ALIASES = {
    "เนื้อสัตว์": "เนื้อสัตว์",
    "เนื้อปลา": "ปลา",
    "น้ำปลา": "น้ำปลา",
    "ซอสจากปลา": "น้ำปลา",
    "ซอสปรุงรสจากปลา": "น้ำปลา",
    "ซอสปลา": "น้ำปลา",
    "เครื่องปรุงจากปลา": "น้ำปลา",
    "นมวัว": "นม",
    "น้ำซุป": "ซุป",
    "ขนมหวาน": "ของหวาน",
    "ตั้งกระทะน้ำมัน": "ทอด",
    "นมสด": "นม",
    "เตาอบ": "เตาอบ",
    "เตา": "เตา",
    "แกงกะทิ": "แกงกะทิ",
    "แกงไก่": "แกงไก่",
    "แกง": "แกง",
    "ปลาดิบ": "ปลาดิบ",
    "ผัดผัก": "ผัดผัก",
    "โจ๊ก": "ข้าวต้ม",
    "ต้มยำน้ำข้น": "ต้มยำน้ำข้น",
    "ต้มยำ": "ต้มยำ",
    "ต้มยำกุ้งน้ำข้น": "ต้มยำน้ำข้น",
    "ต้มยำทะเลน้ำข้น": "ต้มยำน้ำข้น",
    "ซอสครีม": "ซอสครีม",
    "ซอสใส่ครีม": "ซอสครีม",
    "ซอสที่ใส่ครีม": "ซอสครีม",
    "วิปปิ้งครีม": "ครีม",
    "เฮฟวี่ครีม": "ครีม",
    **{k: k for k in INGREDIENTS},
    **{k: k for k in METHODS},
    **{k: k for k in KINDS if k != "โจ๊ก"},
}

FORBIDDEN = "|".join(
    map(re.escape, sorted(FORBIDDEN_ALIASES, key=lambda term: (-len(term), term)))
)
NO_PREFIX = (
    r"ไม่\s*(?:อยาก(?:ได้|กิน|ใช้|ใส่|เติม)?|กิน|ทาน|ชอบ|เอา|ใส่|ใช้|มี|ต้อง|ใช่)?\s*"
    r"(?:แบบ(?:มี|ใส่)?)?\s*"
)
NO = re.compile(
    NO_PREFIX + rf"(?P<terms>(?:{FORBIDDEN})(?:\s*(?:กับ|และ|หรือ|,)\s*(?:{FORBIDDEN}))*)"
)
NO_SOUP_METHOD = re.compile(NO.pattern + r"\s*(?:เป็น|แบบ)\s*(?:น้ำ)?ซุป")
NO_STOVE = re.compile(
    r"(?:ไม่มี|ไม่(?:มี|ใช้))\s*(?:เตา(?:แก๊ส|ไฟฟ้า)?(?!อบ)|เตาหุงต้ม|stove|cooktop|stovetop)"
)
STOVETOP_METHODS = frozenset({"ต้ม", "นึ่ง", "ผัด", "ทอด", "ทอดน้ำมันท่วม"})
OPTIONAL = re.compile(
    r"ไม่ใส่ก็ได้|ไม่ใช้ก็ได้|ใส่หรือไม่ใส่|ถ้า(?:ชอบ|ต้องการ)|ไม่ต้องใช้|ไม่บังคับ|ตามสะดวก"
)
SUBSTITUTION_NOTE = re.compile(
    r"\([^()\n]*(?:ใช้\s*)?(?:แทน|ทดแทน|substitut(?:e|ed)|replac(?:e|ed))[^()\n]*\)",
    re.I,
)

INGREDIENT_ACTIONS = {
    "ครีม": r"(?:เติม|ใส่|เท|ผสม|ตี)\s*(?:วิปปิ้ง|เฮฟวี่|ซาวร์|ซอส)?ครีม(?!เทียม)",
    "กะทิ": r"(?:เติม|ใส่|เท|ผสม|เคี่ยว|คั้น)\s*(?:หัว|หาง)?กะทิ",
    "น้ำมัน": r"(?<!ไร้)น้ำมัน(?!หอย|ปลา|เครื่อง|หล่อลื่น)|\b(?:cooking|vegetable|olive|sesame) oil\b",
}
SAUCE_HEADING = re.compile(r"^\s*(?:#{2,4}\s+)?(?:ซอส[^\n]{0,45}|[^\n]{0,45}\bsauce)[ \t]*$", re.M)
CREAM_SAUCE = re.compile(r"ซอส(?:[^\s]{0,12})?ครีม(?!เทียม)|\bcream sauce\b")
PRIMARY_INGREDIENT = re.compile(r"ใช้\s*([^。\n]{1,120}?)\s*เป็นส่วนผสมหลัก")
PAIR_REQUEST = re.compile(
    r"(?:กับข้าว|เครื่องเคียง|อาหารเคียง)\s*(?:(?:ที่|ไว้|สำหรับ)\s*)?"
    r"(?:(?:รับประทาน|กิน|ทาน|เสิร์ฟ)\s*)?(?:คู่\s*(?:กับ)?|กับ)\s*"
    r"(?P<food>[^\n!?,]+?)(?=\s*(?:หน่อย|แล้ว|โดย|[!?,]|$))"
)
SERVING_WITH = re.compile(
    r"(?<!ไม่)(?:รับประทาน|กิน|(?<!รับประ)ทาน|เสิร์ฟ)\s*(?:คู่\s*(?:กับ)?|กับ)\s*"
    r"(?P<food>[^\n.!?]+)"
)


def strip_substitution_notes(text: str) -> str:
    """Remove parenthetical replacement notes before treating terms as ingredients."""
    return SUBSTITUTION_NOTE.sub(" ", normalize(text))


@dataclass(frozen=True)
class Intent:
    lexical_query: str
    excluded: frozenset[str]
    ingredients: frozenset[str]
    kinds: frozenset[str]
    methods: frozenset[str]
    exact_title: str | None
    pair_with: str | None = None


@dataclass(frozen=True)
class RecipeEvidence:
    ingredients: frozenset[str]
    kinds: frozenset[str]
    methods: frozenset[str]
    conflicts: frozenset[str]
    serving_mentions: tuple[str, ...] = ()
    ingredient_alternatives: tuple[tuple[frozenset[str], ...], ...] = ()
    method_alternatives: tuple[tuple[frozenset[str], ...], ...] = ()
    supplemental_methods: frozenset[str] = frozenset()
    title: str = ""
    regions: frozenset[str] = frozenset()
    primary_ingredients: frozenset[str] = frozenset()

    @cached_property
    def ingredient_support(self) -> frozenset[str]:
        """Ingredients named in the recipe or explicitly served alongside it."""
        supported = set(self.ingredients)
        for mention in self.serving_mentions:
            supported.update(matches(mention, INGREDIENTS))
        return frozenset(supported)

    def violations(self, excluded: frozenset[str]) -> frozenset[str]:
        conflicts = set((self.conflicts - self.methods) & excluded)
        conflicts.update(self.kinds & excluded)
        method_conflicts = set((self.methods | self.supplemental_methods) & excluded)
        for alternatives in self.method_alternatives:
            all_options = set().union(*alternatives)
            if any(not (option & excluded) for option in alternatives):
                method_conflicts.difference_update(all_options)
            else:
                method_conflicts.update(*(option & excluded for option in alternatives))
        conflicts.update(method_conflicts)
        if excluded:
            for alternatives in self.ingredient_alternatives:
                blocked = [option & excluded for option in alternatives]
                if all(blocked):
                    conflicts.update(*blocked)
        return frozenset(conflicts)

    def serves_with(self, food: str | None) -> bool:
        if not food:
            return False
        pattern = re.compile(r"(?:^|\s|และ|หรือ|กับ)\s*" + re.escape(food))
        return any(pattern.search(mention) for mention in self.serving_mentions)


def matches(text: str, patterns: dict[str, str]) -> frozenset[str]:
    return frozenset(key for key, pattern in patterns.items() if re.search(pattern, text, re.M))


def ingredient_conflicts(text: str) -> frozenset[str]:
    text = strip_substitution_notes(text)
    conflicts = set(matches(text, INGREDIENTS))
    if "ไข่เค็ม" in conflicts:
        conflicts.add("ไข่")
    if conflicts & MEAT:
        conflicts.add("เนื้อสัตว์")
    if re.search(r"กะปิ|shrimp\s+paste", text, re.I):
        conflicts.add("กุ้ง")
    return frozenset(conflicts)


def _extract_exclusions(text: str) -> set[str]:
    """Extract negated ingredients, kinds, and cooking methods from a query."""
    excluded: set[str] = set()
    if any("ต้ม" in re.findall(FORBIDDEN, hit["terms"]) for hit in NO_SOUP_METHOD.finditer(text)):
        excluded.add("ซุป")
    for hit in NO.finditer(text):
        following = text[hit.end():].lstrip()
        for term in re.findall(FORBIDDEN, hit["terms"]):
            if term == "ข้าว" and re.match(r"เป็นเม็ด(?:\s*ๆ)?(?:\s*ในน้ำ)?", following):
                continue
            if term in INGREDIENTS and re.match(r"เป็นชิ้น(?:\s*ๆ)?", following):
                continue
            if term == "เนื้อสัตว์" and text[hit.end():].startswith("เป็นชิ้น"):
                continue
            if term == "ไข่" and text[hit.end():].startswith("ล้วน"):
                continue
            excluded.add(FORBIDDEN_ALIASES[term])
    if NO_STOVE.search(text):
        excluded.update(STOVETOP_METHODS)
    return excluded


def _extract_positive_ingredients(positive: str, excluded: set[str]) -> set[str]:
    """Identify positive ingredient constraints from the non-negated query text."""
    ingredients = set(matches(positive, INGREDIENTS)) - excluded
    if "ข้าว" in ingredients and not re.search(
        r"(?:มี|เหลือ|ใช้|อยากใช้)\s*ข้าว(?:สวย|สาร|หอมมะลิ|กล้อง|เหนียว)?(?!โพด|โอ๊ต|โอ๊ตมีล)",
        positive,
    ):
        ingredients.discard("ข้าว")
    if re.search(r"(?:ทำ|อยากทำ|ขอสูตร)\s*ขนมปัง", positive):
        ingredients.discard("ขนมปัง")
    if "หมูสับ" in ingredients:
        ingredients.discard("หมู")
    if "ถั่วลูกไก่" in ingredients:
        ingredients.discard("ถั่ว")
    if "เนื้อสัตว์" in excluded:
        ingredients.difference_update(MEAT)
    return ingredients


def _extract_kinds(positive: str) -> frozenset[str]:
    """Extract requested dish/meal kinds while avoiding flavor-phrase false positives."""
    kind_text = positive
    if not re.search(r"(?:ทำ|อยากทำ|ขอสูตร|อยากได้)\s*(?:เมนู)?\s*(?:ขนมปัง|bread)", positive):
        kind_text = re.sub(r"ขนมปัง|\bbread\b", " ", kind_text, flags=re.I)
    kind_text = re.sub(r"(?:รส(?:ชาติ)?|กลิ่น)\s*ต้มยำ(?!แห้ง|ซอส)", " ", kind_text)
    kinds = matches(kind_text, KINDS)
    # Ingredient names like paneer/masala identify Indian dishes in the corpus,
    # but keep Indian cuisine as a filter only when the query asks for it explicitly.
    if "อาหารอินเดีย" in kinds and not re.search(r"อาหารอินเดีย|\bindian\b", kind_text):
        kinds = frozenset(kinds - {"อาหารอินเดีย"})
    return kinds


def interpret(question: str) -> Intent:
    text = normalize(question)
    excluded = _extract_exclusions(text)
    positive = NO_SOUP_METHOD.sub(" ", text)
    positive = NO.sub(" ", positive)
    positive = re.sub(r"เป็นชิ้น(?:\s*ๆ)?", " ", positive)
    for method in excluded.intersection(METHODS):
        positive = positive.replace(method, " ")

    ingredients = _extract_positive_ingredients(positive, excluded)
    kinds = _extract_kinds(positive)
    methods = {
        name
        for name in ("ต้ม", "นึ่ง", "อบ", "ผัด", "ปั่น", "ทอด")
        if name not in excluded
        and (
            re.search(r"(?:แบบ|นำไป|มาทำ|แล้ว|จะ|อยาก|ขอ|วิธี)" + name, positive)
            or re.search(r"(?:ของ|เมนู|อาหาร)" + name, positive)
        )
    }
    if "หม้อทอดไร้น้ำมัน" not in excluded and re.search(r"หม้อทอดไร้น้ำมัน|air[ -]?fryer", positive):
        methods.add("หม้อทอดไร้น้ำมัน")
    if "ซุป" in kinds and "ต้ม" not in excluded:
        methods.add("ต้ม")
    if "ปั่น" not in excluded and re.search(r"ปั่น(?:ให้)?เนียน|ใช้เครื่องปั่น", positive):
        methods.add("ปั่น")

    positive = " ".join(positive.split())
    lookup = re.fullmatch(
        r"(?:ขอสูตร\s*|วิธีทำ\s*|อยากทำ\s*)(.+?)(?:\s*หน่อย)?|(.+?)(?:ทำยังไง|ใส่อะไรบ้าง)",
        text.strip(),
    )
    title = None
    if lookup and not excluded:
        title_text = (lookup[1] or lookup[2]).strip()
        title_text = re.sub(r"\s*(?:กิน|ทาน|รับประทาน)(?:อาหาร)?(?:เอง)?$", "", title_text).strip()
        if not re.search(r"ที่ใช้|ที่ใส่", title_text):
            title = normalize_title(title_text) or None
    pairing = PAIR_REQUEST.search(positive)
    return Intent(
        positive or text,
        frozenset(excluded),
        frozenset(ingredients),
        kinds,
        frozenset(methods),
        title,
        pairing["food"].strip() if pairing else None,
    )


def _extract_method_evidence(title: str, mandatory: str, method_text: str) -> tuple[set[str], list]:
    actions = re.sub(r"\([^()\n]*(?:หรือจะ|ไม่ใส่ก็ได้|ไม่ต้องใช้)[^()\n]*\)", "", method_text)
    actions = "\n".join(line for line in actions.splitlines() if not OPTIONAL.match(line.strip()))
    actions = re.sub(r"(?:หาก|ถ้า)ใช้เตาอบ[^\n]*", "", actions)

    methods = set(matches(actions, METHODS))
    method_alternatives = []
    for line in actions.splitlines():
        choices = tuple(matches(choice, METHODS) for choice in re.split(r"\s*(?:หรือ|/)\s*", line))
        choices = tuple(choice for choice in choices if choice)
        if len(choices) > 1:
            method_alternatives.append(choices)
    if re.search(
        r"(?:น้ำมัน|เนย)[^\n]{0,30}สำหรับทอด|\(\s*ทอด(?:เป็น|ให้|จน)[^()\n]*\)",
        mandatory,
    ):
        methods.add("ทอด")
    if matches(mandatory + "\n" + actions, {"ทอดน้ำมันท่วม": METHODS["ทอดน้ำมันท่วม"]}):
        methods.update(("ทอด", "ทอดน้ำมันท่วม"))
    if (
        title.startswith("ไข่เจียว")
        and re.search(r"น้ำมัน(?:ให้)?ร้อน", actions)
        and re.search(r"เทไข่[^\n]{0,60}ลง(?:ใน)?(?:กระทะ|กะทะ)", actions)
    ):
        methods.add("ทอด")
    return methods, method_alternatives


def _extract_dish_conflicts(title: str, mandatory: str, actions: str, meal_type: str | None) -> set[str]:
    conflicts = set()
    if "เตาอบ" in actions:
        conflicts.add("เตาอบ")
    if re.search(
        r"เตา(?:แก๊ส|ไฟฟ้า)|ตั้งไฟ|ตั้ง[^\n]{0,40}(?:หม้อ|กระทะ)|บน(?:เตา|ไฟ)|"
        r"(?:ปรุง|เคี่ยว|ต้ม|ทอด|ผัด|นึ่ง)?[^\n]{0,40}ไฟ(?:กลาง|อ่อน|แรง)",
        actions,
    ):
        conflicts.add("เตา")
    if title.startswith("แกง") or re.search(r"^(?:ไก่|chicken)[^\n]{0,24}(?:คาราฮี|karahi|curry)", title, re.I):
        conflicts.add("แกง")
    if re.match(r"^ต้มยำ(?!ซอส)|^tom[ -]+yum\b(?![ -]+sauce\b)", title):
        conflicts.add("ต้มยำ")
    if "ปลาดิบ" in title or "ปลาดิบ" in mandatory:
        conflicts.add("ปลาดิบ")
    if title.startswith("ผัดผัก"):
        conflicts.add("ผัดผัก")
    if meal_type in METADATA_KIND:
        conflicts.add(meal_type)
    return conflicts


def recipe_evidence(document: dict) -> RecipeEvidence:
    title = normalize(document["title"])
    meal_type = recipe_meal_type(document)
    body = normalize(document["body"])
    raw_ingredients, raw_method = recipe_sections(
        {"category": document.get("category"), "body": body}
    )

    ingredient_text = strip_substitution_notes(raw_ingredients)
    ingredients = set(matches(title + "\n" + ingredient_text, INGREDIENTS))
    lines = [
        SUBSTITUTION_NOTE.sub(" ", line)
        for line in raw_ingredients.splitlines()
        if not OPTIONAL.search(line)
    ]
    mandatory = "\n".join(line for line in lines if "หรือ" not in line)
    alternatives = tuple(
        tuple(ingredient_conflicts(option) for option in line.split("หรือ"))
        for line in lines
        if "หรือ" in line
    )
    conflicts = set(ingredient_conflicts(mandatory))
    conflicts.update(ingredient_conflicts(title))

    required_actions = "\n".join(
        line for line in raw_method.splitlines() if "ไม่" not in line and "หรือ" not in line
    )
    support_actions = "\n".join(
        re.split(r"\s*(?:ถ้าหาก|หาก|ถ้า)\s*", line, maxsplit=1)[0]
        for line in raw_method.splitlines()
        if "ไม่" not in line
    )
    ingredients.update(matches(support_actions, INGREDIENT_ACTIONS))
    conflicts.update(matches(required_actions, INGREDIENT_ACTIONS))
    if "ครีม" in conflicts and (
        CREAM_SAUCE.search(title)
        or re.search(r"(?:พาสต้า|สปาเก[ตต็]+ตี้)[^\n]*ครีม", title)
        or any(
            "ครีม" in matches(raw_ingredients[heading.end():].strip().split("\n")[0], INGREDIENTS)
            for heading in SAUCE_HEADING.finditer(raw_ingredients)
        )
    ):
        conflicts.add("ซอสครีม")

    methods, method_alternatives = _extract_method_evidence(title, mandatory, raw_method)
    conflicts.update(methods)
    conflicts.update(_extract_dish_conflicts(title, mandatory, raw_method, meal_type))
    if "แกง" in conflicts and "ไก่" in conflicts:
        conflicts.add("แกงไก่")
    if title.startswith(("แกง", "ต้มยำ")) and "กะทิ" in conflicts:
        conflicts.add("แกงกะทิ")
    if "ต้มยำ" in conflicts and ("น้ำข้น" in title or "creamy" in title or conflicts & {"นม", "ครีม"}):
        conflicts.add("ต้มยำน้ำข้น")

    kinds = set(matches(title, KINDS))
    if meal_type == "ของทานเล่น" and re.search(r"ต้มยำ", title) and not re.match(
        r"^ต้มยำ(?!แห้ง|ซอส)", title
    ):
        kinds.discard("ซุป")
    if re.search(r"(?:กิน|ทาน|รับประทาน|เสิร์ฟ)\s*กับ\s*ซุป", title):
        kinds.discard("ซุป")
    if "ขนมปัง" in kinds and not re.match(
        r"^(?:ขนมปัง|เฟรนช์โทสต์|โทสต์|bread\b|baguette\b|toast\b)", title, re.I
    ):
        kinds.discard("ขนมปัง")
    if meal_type in METADATA_KIND or meal_type == "อาหารคาว":
        kinds.add(meal_type)
    if re.search(r"ขนม(?!ปัง|จีน|จีบ)|พุดดิ้ง|วุ้นผลไม้|บัวลอย|สังขยา", title):
        kinds.add("ของหวาน")
    if re.search(r"เฟรนช์ฟรายส์|แฮชบราวน์|มันฝรั่งเวดจ์|กะหรี่พัฟฟ์|ปอเปี๊ยะทอด|นักเก็ต", title):
        kinds.add("ของทานเล่น")

    serving_mentions = tuple(hit["food"].strip() for hit in SERVING_WITH.finditer(body))
    supplemental_methods = matches(title + "\n" + raw_ingredients, TITLE_METHODS)
    regions = matches(title + "\n" + body, REGION_EVIDENCE)
    main_match = PRIMARY_INGREDIENT.search(body)
    primary_ingredients = (
        matches(strip_substitution_notes(main_match[1]), INGREDIENTS)
        if main_match
        else frozenset()
    )
    return RecipeEvidence(
        frozenset(ingredients),
        frozenset(kinds),
        frozenset(methods),
        frozenset(conflicts),
        serving_mentions,
        alternatives,
        tuple(method_alternatives),
        supplemental_methods,
        title,
        regions,
        primary_ingredients,
    )


def evidence_score(intent: Intent, evidence: RecipeEvidence) -> float:
    score = 0.0
    if intent.ingredients:
        score += 2 * len(intent.ingredients & evidence.ingredient_support) / len(intent.ingredients)
    if intent.kinds & evidence.kinds:
        score += 2
    if intent.methods & evidence.methods:
        score += 1
    return score


def positive_match_tier(intent: Intent, evidence: RecipeEvidence) -> int:
    """Return 2 for all parsed positive constraints, 1 for partial support, 0 otherwise."""
    requested = len(intent.ingredients) + len(intent.kinds) + len(intent.methods)
    if not requested:
        return 0
    matched = (
        len(intent.ingredients & evidence.ingredient_support)
        + len(intent.kinds & evidence.kinds)
        + len(intent.methods & evidence.methods)
    )
    if matched == requested:
        return 2
    return 1 if matched else 0


def eligible_for_refill(intent: Intent, evidence: RecipeEvidence) -> bool:
    if evidence.violations(intent.excluded):
        return False
    ingredient_hits = len(intent.ingredients & evidence.ingredient_support)
    if intent.ingredients and not ingredient_hits:
        return False
    if intent.kinds and not (intent.kinds & evidence.kinds):
        return False
    if intent.methods and not (intent.methods & evidence.methods or intent.kinds & evidence.kinds):
        return False
    return bool(intent.kinds or intent.methods or len(intent.ingredients) >= 2 and ingredient_hits >= 2)
