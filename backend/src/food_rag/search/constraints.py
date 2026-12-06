"""Derive lightweight recipe evidence for candidate selection and evaluation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property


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
    # `ขาหมูสับชิ้น` means pork hock chopped into chunks, not minced pork.
    # Keep this specific ingredient from matching the shorter `หมูสับ` phrase.
    # Do not treat minced pork fat, liver, or cartilage as minced pork meat.
    # The match starts at `หมู`, so these exclusions prevent substring hits in
    # phrases such as `มันหมูบด` and `ตับหมูสับละเอียด`.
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
    "นม": r"ชานม|นม(?:สด|วัว|ข้น|ผง|ระเหย|พร่องมันเนย|ขาดมันเนย)|(?:^|[\s,:/(\-]|กับ|มี|ชุ่ม|ใส่|เติม)นม(?=$|[\s:/,)0-9])|(?<!coconut )(?<!soy )(?<!almond )(?<!oat )\b(?:evaporated )?milk\b",
    "แป้ง": r"แป้ง|flour|starch",
    "เนย": r"เนย(?!ถั่ว)|\bbutter\b",
    "ครีม": r"ครีม(?!เทียม)|\bcream\b",
    "โยเกิร์ต": r"โยเกิร์ต|yogurt|yoghurt",
    # Thai substring matching must not read "ผักชีสับ" (chopped coriander)
    # as the separate ingredient "ชีส".
    "ชีส": r"(?<!ผัก)ชีส(?!ับ)|เนยแข็ง|พาเนียร์|cheese|paneer",
    "กระเทียม": r"กระเทียม|garlic",
    "น้ำเชื่อม": r"น้ำเชื่อม|syrup",
    "เต้าหู้": r"เต้าหู้|tofu",
    "มันฝรั่ง": r"มันฝรั่ง|potato",
    "ถั่วลูกไก่": r"ถั่วลูกไก่|chickpea",
    "ถั่ว": r"ถั่ว|beans?|legumes?",
    # Do not count coriander (ผักชี/ผักชีฝรั่ง) as a requested vegetable.
    # Include common greens such as ตำลึง that do not contain the token ผัก.
    "ผัก": r"ผัก(?!ชี)|กะหล่ำปลี|แครอ[ทต]|แตงกวา|มะเขือเทศ|ฟักทอง|ตำลึง|คะน้า|กวางตุ้ง|ปวยเล้ง|spinach|vegetables?",
    "เส้นสปาเกตตี": r"(?:เส้น\s*)?สปาเก[ตต็]+ตี้|\bspaghetti\b",
    # Keep the noodle family as a broad class, but do not collapse a specific
    # spaghetti request into generic noodles. Also avoid treating pasta sauce
    # alone as a noodle ingredient.
    # "ฉีกเป็นเส้น" or "แครอทขูดเส้น" describes texture/shape, not noodles.
    "เส้น": r"(?<!เป็น)(?<!เป็น )(?<!ขูด)(?<!ซอย)(?<!ฉีก)(?<!หั่น)(?<!ตัด)เส้น(?!สปาเก[ตต็]+ตี้)(?:หมี่|ก๋วยเตี๋ยว|ใหญ่|เล็ก|บะหมี่|วุ้นเส้น|ขนมจีน)?|(?<!ซอส)พาสต้า|มักกะโรนี|noodles?|pasta",
    "แครอท": r"แครอ[ทต]|carrot",
    "กะหล่ำปลี": r"กะหล่ำปลี|cabbage",
    "แตงกวา": r"แตงกวา|cucumber",
    "มะเขือเทศ": r"มะเขือเทศ|tomato",
    "ฟักทอง": r"ฟักทอง|pumpkin",
    "มะม่วง": r"มะม่วง|mango",
    "มะนาว": r"มะนาว|lime",
    "น้ำผึ้ง": r"น้ำผึ้ง|honey",
    # Banana blossom (หัวปลี/ปลีกล้วย) is a different ingredient from banana fruit.
    "หัวปลี": r"หัวปลี|ปลีกล้วย|\bbanana blossoms?\b|\bbanana flowers?\b",
    "กล้วย": r"(?<!พริก)(?<!พริก )(?<!ปลี)กล้วย|\bbananas?\b(?![\s-]+(?:peppers?|blossoms?|flowers?)\b)",
    "พริกกล้วย": r"พริก\s*กล้วย|\bbanana[\s-]+peppers?\b",
    "กะทิ": r"กะทิ|coconut milk",
    # Breadcrumbs and panko are not sliced bread available to make a dish.
    # Avoid treating "เกล็ดขนมปัง" or English "bread crumbs" as bread.
    "ขนมปัง": r"(?<!เกล็ด)ขนมปัง|\bbread\b(?![\s-]*crumbs?\b)",
    "เห็ด": r"เห็ด|mushroom",
}
MEAT = frozenset(("หมู", "ไก่", "เนื้อวัว", "เนื้อแกะ", "เนื้อแพะ", "ไก่งวง", "เป็ด", "ปลา", "กุ้ง"))

# Strong method patterns require action text, rather than a word in the title.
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
# Explicit dish names also identify their cooking technique even when the
# method section uses a synonym or omits the same verb (e.g. ข้าวผัด described
# as คั่วไฟแรง, or ปลาช่อนทอด whose instructions don't repeat "ทอด").
TITLE_METHODS = {
    "ผัด": r"ผัด",
    "ทอด": r"ทอด|ไข่เจียว|ไข่ดาว|เฟรนช์ฟรายส์|แฮชบราวน์",
}
REGION_EVIDENCE = {
    "อาหารเหนือ": (
        r"อาหาร\s*(?:ภาค)?เหนือ|อาหารล้านนา|อาหารพื้นบ้านล้านนา|ภาคเหนือ|ล้านนา"
        r"|แบบเหนือ|คั่วเหนือ|เครื่องแกงเหนือ"
        # Curated dish alias: the Thai Food Culture Journal lists คั่วแคจิ้นไก่
        # among Tai Lue foods in Doi Saket, Chiang Mai. This is a named-dish
        # mapping, not a region inference from generic ingredients.
        r"|คั่วแค(?:จิ้น)?ไก่"
        # The Department of Livestock Development describes ข้าวกั้นจิ้น as
        # the Northern Thai name for ข้าวเลี้ยว; include its common aliases.
        # https://product.dld.go.th/webnew/images/Research/Kanyawich/1Development_of_Steamed_Rice_with_Pork_Blood_Product_Khao_Ngeaw.pdf
        r"|ข้าวกั้นจิ้น|ข้าวกั๊นจิ๊น|ข้าวเงี้ยว"
    ),
    "อาหารเกาหลี": r"อาหารเกาหลี|ซอสเกาหลี|ไก่ทอดเกาหลี|\bkorean\b",
}
KINDS = {
    "ซุป": r"ซดน้ำ|น้ำซด|แกงจืด|ต้มจืด|ต้มแซ่บ|ต้มยำ(?!แห้ง|ซอส)|ข้าวต้ม(?!แห้ง)|โจ๊ก|สุกี้น้ำ|ซุป|\bsoup\b",
    "ข้าวต้ม": r"ข้าวต้ม(?!แห้ง)|โจ๊ก",
    # Congee is distinct from rice grains served in broth. Include common
    # texture descriptions used in Thai requests and recipe titles.
    "โจ๊ก": r"โจ๊ก|ข้าวเละ(?:\s*ๆ)?|ข้าวเปื่อย|ข้าวบด",
    "ซุปน้ำใส": r"ต้มจืด|แกงจืด|น้ำใส|(?:น้ำ)?ซุปใส|clear soup",
    "เครื่องดื่ม": r"เครื่องดื่ม|น้ำปั่น|สมูทตี้|ชง|smoothie|mocktail|lemonade",
    "ของหวาน": r"ของหวาน|ขนมหวาน|ขนมเย็น|ข้าวต้มน้ำวุ้น|ข้าวต้ม[^\n]{0,20}(?:ช็อกโกแลต|โกโก้)|ทำขนม(?!ปัง)|dessert",
    "ของทานเล่น": r"ของ(?:กิน|ทาน)เล่น|อาหารว่าง|ไว้กินเล่น|เอาไว้กินเล่น|หยิบกินเล่น|แซนด์วิช|แซนวิช|sandwich|snack",
    "สลัด": r"สลัด|salad",
    "ข้าวซอย": r"ข้าวซอย",
    "เคบับ": r"เคบับ|kebab",
    "ขนมปัง": r"ขนมปัง|\bbread\b",
    "ไข่ตุ๋น": r"ไข่ตุ๋น",
    "อาหารอินเดีย": r"อาหารอินเดีย|indian|พาเนียร์|มาซาลา|โชเล|สินธี|สินธุ",
}
METADATA_KIND = {"เครื่องดื่ม", "ของหวาน", "ของทานเล่น"}
FORBIDDEN_ALIASES = {
    "เนื้อสัตว์": "เนื้อสัตว์", "เนื้อปลา": "ปลา", "น้ำปลา": "น้ำปลา",
    "ซอสจากปลา": "น้ำปลา", "ซอสปรุงรสจากปลา": "น้ำปลา", "ซอสปลา": "น้ำปลา",
    "เครื่องปรุงจากปลา": "น้ำปลา", "นมวัว": "นม",
    "น้ำซุป": "ซุป", "ขนมหวาน": "ของหวาน", "ตั้งกระทะน้ำมัน": "ทอด",
    "นมสด": "นม", "เตาอบ": "เตาอบ", "เตา": "เตา", "แกงกะทิ": "แกงกะทิ",
    "แกงไก่": "แกงไก่", "แกง": "แกง", "ปลาดิบ": "ปลาดิบ", "ผัดผัก": "ผัดผัก",
    "โจ๊ก": "ข้าวต้ม",
    "ต้มยำน้ำข้น": "ต้มยำน้ำข้น", "ต้มยำ": "ต้มยำ",
    "ต้มยำกุ้งน้ำข้น": "ต้มยำน้ำข้น", "ต้มยำทะเลน้ำข้น": "ต้มยำน้ำข้น",
    "ซอสครีม": "ซอสครีม", "ซอสใส่ครีม": "ซอสครีม", "ซอสที่ใส่ครีม": "ซอสครีม",
    "วิปปิ้งครีม": "ครีม", "เฮฟวี่ครีม": "ครีม",
    **{k: k for k in INGREDIENTS},
    **{k: k for k in METHODS},
    **{k: k for k in KINDS if k != "โจ๊ก"},
}
FORBIDDEN = "|".join(map(re.escape, sorted(FORBIDDEN_ALIASES, key=lambda term: (-len(term), term))))
NO_PREFIX = r"ไม่\s*(?:อยาก(?:ได้|กิน|ใช้|ใส่|เติม)?|กิน|ทาน|ชอบ|เอา|ใส่|ใช้|มี|ต้อง|ใช่)?\s*(?:แบบ(?:มี|ใส่)?)?\s*"
NO = re.compile(NO_PREFIX + rf"(?P<terms>(?:{FORBIDDEN})(?:\s*(?:กับ|และ|หรือ|,)\s*(?:{FORBIDDEN}))*)")
NO_SOUP_METHOD = re.compile(NO.pattern + r"\s*(?:เป็น|แบบ)\s*(?:น้ำ)?ซุป")
NO_STOVE = re.compile(
    r"(?:ไม่มี|ไม่(?:มี|ใช้))\s*(?:เตา(?:แก๊ส|ไฟฟ้า)?(?!อบ)|เตาหุงต้ม|stove|cooktop|stovetop)"
)
NO_STANDING_STIRFRY = re.compile(r"ไม่\s*อยาก\s*(?:จะ\s*)?ยืน\s*(?:ผัด|หน้าเตา)")
NO_FISH_AND_SAUCE = re.compile(
    r"ไม่\s*(?:กิน|ทาน|เอา|ใส่|ใช้)?\s*ปลา\s*(?:เลย)?\s*ทั้ง\s*เนื้อปลา\s*(?:และ|กับ)\s*(?:น้ำปลา|ซอส(?:ปรุงรส)?จากปลา|ซอสปลา)"
)
STOVETOP_METHODS = frozenset({"ต้ม", "นึ่ง", "ผัด", "ทอด", "ทอดน้ำมันท่วม"})
OPTIONAL = re.compile(r"ไม่ใส่ก็ได้|ไม่ใช้ก็ได้|ใส่หรือไม่ใส่|ถ้า(?:ชอบ|ต้องการ)|ไม่ต้องใช้|ไม่บังคับ|ตามสะดวก")
SUBSTITUTION_NOTE = re.compile(
    r"\([^()\n]*(?:ใช้\s*)?(?:แทน|ทดแทน|substitut(?:e|ed)|replac(?:e|ed))[^()\n]*\)", re.I,
)


def strip_substitution_notes(text: str) -> str:
    """Remove parenthetical replacement notes before treating terms as ingredients."""
    return SUBSTITUTION_NOTE.sub(" ", normalize(text))


INGREDIENT_ACTIONS = {
    "ครีม": r"(?:เติม|ใส่|เท|ผสม|ตี)\s*(?:วิปปิ้ง|เฮฟวี่|ซาวร์|ซอส)?ครีม(?!เทียม)",
    "กะทิ": r"(?:เติม|ใส่|เท|ผสม|เคี่ยว|คั้น)\s*(?:หัว|หาง)?กะทิ",
    "น้ำมัน": r"(?<!ไร้)น้ำมัน(?!หอย|ปลา|เครื่อง|หล่อลื่น)|\b(?:cooking|vegetable|olive|sesame) oil\b",
}
SAUCE_HEADING = re.compile(r"^\s*(?:#{2,4}\s+)?(?:ซอส[^\n]{0,45}|[^\n]{0,45}\bsauce)[ \t]*$", re.M)
CREAM_SAUCE = re.compile(r"ซอส(?:[^\s]{0,12})?ครีม(?!เทียม)|\bcream sauce\b")
HEADING = re.compile(r"^#{2,3}[ \t]+([^\n]+)", re.M)
BOOK_INGREDIENTS = re.compile(r"^[ \t]*(?:ส่วนประกอบ|ส่วนผสม)[^\n]*$", re.M)
BOOK_METHOD = re.compile(r"^[ \t]*(?:วิธีปรุง(?:ประกอบอาหาร)?|วิธีทำ|ขั้นตอน)[^\n]*$", re.M)
BOOK_FOOTER = re.compile(r"^[ \t]*(?:คุณค่าโภชนาการ|หมายเหตุ)[^\n]*$", re.M)
PRIMARY_INGREDIENT = re.compile(r"ใช้\s*([^。\n]{1,120}?)\s*เป็นส่วนผสมหลัก")
BOOK_MEAL_TYPES = {"อาหารว่าง": "ของทานเล่น", "อาหารจานหลัก": "อาหารคาว", "เครื่องดื่ม": "เครื่องดื่ม"}
PAIR_REQUEST = re.compile(
    r"(?:กับข้าว|เครื่องเคียง|อาหารเคียง)\s*(?:(?:ที่|ไว้|สำหรับ)\s*)?"
    r"(?:(?:รับประทาน|กิน|ทาน|เสิร์ฟ)\s*)?(?:คู่\s*(?:กับ)?|กับ)\s*"
    r"(?P<food>[^\n!?,]+?)(?=\s*(?:หน่อย|แล้ว|โดย|[!?,]|$))"
)
SERVING_WITH = re.compile(
    r"(?<!ไม่)(?:รับประทาน|กิน|(?<!รับประ)ทาน|เสิร์ฟ)\s*(?:คู่\s*(?:กับ)?|กับ)\s*"
    r"(?P<food>[^\n.!?]+)"
)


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
        # Method evidence includes all methods named in a recipe. If a source
        # explicitly offers alternatives ("fry or bake"), retain the recipe
        # when at least one of those choices satisfies the request.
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


def interpret(question: str) -> Intent:
    text = normalize(question)
    excluded: set[str] = set()
    fish_and_sauce = NO_FISH_AND_SAUCE.search(text)
    # Keep the predicate and its complement in the same negated span. Without
    # this, "ไม่ต้มเป็นน้ำซุป" incorrectly becomes a positive soup request.
    if any("ต้ม" in re.findall(FORBIDDEN, hit["terms"]) for hit in NO_SOUP_METHOD.finditer(text)):
        excluded.add("ซุป")
    for hit in NO.finditer(text):
        for term in re.findall(FORBIDDEN, hit["terms"]):
            following = text[hit.end():].lstrip()
            if term == "ข้าว" and re.match(r"เป็นเม็ด(?:\s*ๆ)?(?:\s*ในน้ำ)?", following):
                # This excludes rice-grain soup texture, not rice as an
                # ingredient; keep the positive porridge request searchable.
                continue
            if term in INGREDIENTS and re.match(r"เป็นชิ้น(?:\s*ๆ)?", following):
                # This is a texture preference (no chunks), not a ban on the
                # ingredient itself.
                continue
            if term == "เนื้อสัตว์" and text[hit.end():].startswith("เป็นชิ้น"):
                continue
            if term == "ไข่" and text[hit.end():].startswith("ล้วน"):
                continue
            excluded.add(FORBIDDEN_ALIASES[term])
    if fish_and_sauce:
        excluded.update(("ปลา", "น้ำปลา"))
    # A recipe that requires a stovetop action conflicts with an explicit
    # request for a room/appliance without a stove, even when its method
    # section never uses the literal word "เตา".
    if NO_STOVE.search(text):
        excluded.update(STOVETOP_METHODS)
    if NO_STANDING_STIRFRY.search(text):
        excluded.add("ผัด")
    positive = NO_SOUP_METHOD.sub(" ", text)
    positive = NO_FISH_AND_SAUCE.sub(" ", positive)
    positive = NO.sub(" ", positive)
    positive = NO_STANDING_STIRFRY.sub(" ", positive)
    positive = re.sub(r"เป็นชิ้น(?:\s*ๆ)?", " ", positive)
    # Prior complaints about excluded cooking techniques are not lexical targets.
    for method in excluded.intersection(METHODS):
        positive = positive.replace(method, " ")
    ingredients = set(matches(positive, INGREDIENTS)) - excluded
    if "ข้าว" in ingredients and not re.search(
        r"(?:มี|เหลือ|ใช้|อยากใช้)\s*ข้าว(?:สวย|สาร|หอมมะลิ|กล้อง|เหนียว)?(?!โพด|โอ๊ต|โอ๊ตมีล)",
        positive,
    ):
        # Mentioning a meal or rice dish is not a pantry claim.
        ingredients.discard("ข้าว")
    # In this construction, bread is the requested dish; the flour and yogurt
    # remain the ingredients the user has available.
    if re.search(r"(?:ทำ|อยากทำ|ขอสูตร)\s*ขนมปัง", positive):
        ingredients.discard("ขนมปัง")
    if "หมูสับ" in ingredients:
        ingredients.discard("หมู")
    if "ถั่วลูกไก่" in ingredients:
        ingredients.discard("ถั่ว")
    if "เนื้อสัตว์" in excluded:
        ingredients.difference_update(MEAT)
    kind_text = positive
    # Bread is commonly an ingredient on hand, not a request for bread recipes.
    if not re.search(r"(?:ทำ|อยากทำ|ขอสูตร|อยากได้)\s*(?:เมนู)?\s*(?:ขนมปัง|bread)", positive):
        kind_text = re.sub(r"ขนมปัง|\bbread\b", " ", kind_text, flags=re.I)
    # A soup name can also be used as a flavor description. Do not turn
    # "pasta with tom yum flavor" or "tom yum aroma" into a soup request.
    flavor_phrases = (
        (r"รส(?:ชาติ)?", KINDS["ข้าวซอย"]),
        (r"(?:รส(?:ชาติ)?|กลิ่น)", r"ต้มยำ(?!แห้ง|ซอส)"),
    )
    for markers, flavor_pattern in flavor_phrases:
        kind_text = re.sub(rf"{markers}\s*{flavor_pattern}", " ", kind_text)
    kinds = matches(kind_text, KINDS)
    # Paneer, masala, and chole can identify Indian recipes, but mentioning
    # one as an ingredient does not mean the user requires Indian cuisine.
    # Keep that cuisine as a filter only when the query states it explicitly.
    if "อาหารอินเดีย" in kinds and not re.search(r"อาหารอินเดีย|\bindian\b", kind_text):
        kinds = frozenset(kinds - {"อาหารอินเดีย"})
    methods = {name for name in ("ต้ม", "นึ่ง", "อบ", "ผัด", "ปั่น", "ทอด")
               if name not in excluded and (
                   re.search(r"(?:แบบ|นำไป|มาทำ|แล้ว|จะ|อยาก|ขอ|วิธี)" + name, positive)
                   or re.search(r"(?:ของ|เมนู|อาหาร)" + name, positive)
               )}
    if "หม้อทอดไร้น้ำมัน" not in excluded and re.search(r"หม้อทอดไร้น้ำมัน|air[ -]?fryer", positive):
        methods.add("หม้อทอดไร้น้ำมัน")
    if "ซุป" in kinds and "ต้ม" not in excluded:
        methods.add("ต้ม")
    if "ปั่น" not in excluded and re.search(r"ปั่น(?:ให้)?เนียน|ใช้เครื่องปั่น", positive):
        methods.add("ปั่น")
    if "ทอด" in excluded and "ไข่" in ingredients and not kinds and not methods:
        # Suggested alternatives must never reintroduce an excluded method.
        allowed = {"นึ่ง", "ต้ม"} - excluded
        methods.update(allowed)
        positive += " " + " ".join(sorted(allowed))
    positive = " ".join(positive.split())
    lookup = re.fullmatch(r"(?:ขอสูตร\s*|วิธีทำ\s*|อยากทำ\s*)(.+?)(?:\s*หน่อย)?|(.+?)(?:ทำยังไง|ใส่อะไรบ้าง)", text.strip())
    title = None
    if lookup and not excluded:
        title_text = (lookup[1] or lookup[2]).strip()
        title_text = re.sub(r"\s*(?:กิน|ทาน|รับประทาน)(?:อาหาร)?(?:เอง)?$", "", title_text).strip()
        title = normalize_title(title_text) or None
    pairing = PAIR_REQUEST.search(positive)
    return Intent(
        positive or text, frozenset(excluded), frozenset(ingredients), kinds, frozenset(methods), title,
        pairing["food"].strip() if pairing else None,
    )


def recipe_evidence(document: dict) -> RecipeEvidence:
    title = normalize(document["title"])
    meal_type = document.get("meal_type")
    body = normalize(document["body"])
    parts = {"ingredient": [], "method": []}
    if document.get("category") == "MenuFusion":
        meal_type = meal_type or BOOK_MEAL_TYPES.get(document.get("source_section"))
        ingredients_heading = BOOK_INGREDIENTS.search(body)
        method_heading = BOOK_METHOD.search(body, ingredients_heading.end()) if ingredients_heading else None
        if ingredients_heading and method_heading:
            footer = BOOK_FOOTER.search(body, method_heading.end())
            parts["ingredient"].append(body[ingredients_heading.end():method_heading.start()])
            parts["method"].append(body[method_heading.end():footer.start() if footer else None])
    if not parts["ingredient"] and not parts["method"]:
        headings = list(HEADING.finditer(body))
        for i, section in enumerate(headings):
            label = section[1].strip()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
            text = body[section.end():end]
            if label.startswith(("ส่วนผสม", "วัตถุดิบ", "เครื่องปรุง")):
                parts["ingredient"].append(text)
            if label.startswith(("การเตรียม", "วิธีปรุง", "วิธีทำ", "ขั้นตอน")):
                parts["method"].append(text)
    # A recipe title is reliable evidence for its named main ingredient (for
    # example, chicken kebab or spaghetti), even when a source omits it from
    # the structured ingredients heading.
    ingredient_text = strip_substitution_notes("\n".join(parts["ingredient"]))
    ingredients = set(matches(title + "\n" + ingredient_text, INGREDIENTS))
    # A required choice conflicts only when every documented alternative conflicts.
    lines = [SUBSTITUTION_NOTE.sub(" ", line) for part in parts["ingredient"]
             for line in part.splitlines() if not OPTIONAL.search(line)]
    mandatory = "\n".join(line for line in lines if "หรือ" not in line)
    alternatives = tuple(
        tuple(ingredient_conflicts(option) for option in line.split("หรือ"))
        for line in lines if "หรือ" in line
    )
    conflicts = set(ingredient_conflicts(mandatory))
    conflicts.update(ingredient_conflicts(title))
    if "ไส้กรอก" in mandatory and "ไส้กรอกหมู" in title:
        conflicts.update(("หมู", "เนื้อสัตว์"))
    actions = "\n".join(parts["method"])
    actions = re.sub(r"\([^()\n]*(?:หรือจะ|ไม่ใส่ก็ได้|ไม่ต้องใช้)[^()\n]*\)", "", actions)
    # A method paragraph can contain both a required action and a later
    # optional clause (for example, "ปรุง... ถ้าต้องการเพิ่ม..."). Keep the
    # required action unless the whole line itself is an optional instruction.
    actions = "\n".join(line for line in actions.splitlines() if not OPTIONAL.match(line.strip()))
    actions = re.sub(r"(?:หาก|ถ้า)ใช้เตาอบ[^\n]*", "", actions)
    # Some sources name the raw product in ingredients and the resulting dairy
    # or coconut milk only in a preparation instruction.
    required_actions = "\n".join(line for line in actions.splitlines() if "ไม่" not in line and "หรือ" not in line)
    support_actions = "\n".join(
        re.split(r"\s*(?:ถ้าหาก|หาก|ถ้า)\s*", line, maxsplit=1)[0]
        for line in actions.splitlines() if "ไม่" not in line
    )
    ingredients.update(matches(support_actions, INGREDIENT_ACTIONS))
    conflicts.update(matches(required_actions, INGREDIENT_ACTIONS))
    sauce_ingredients = "\n".join(parts["ingredient"])
    if "ครีม" in conflicts and (
        CREAM_SAUCE.search(title)
        or re.search(r"(?:พาสต้า|สปาเก[ตต็]+ตี้)[^\n]*ครีม", title)
        or any(
            "ครีม" in matches(sauce_ingredients[heading.end():].strip().split("\n")[0], INGREDIENTS)
            for heading in SAUCE_HEADING.finditer(sauce_ingredients)
        )
    ):
        conflicts.add("ซอสครีม")
    methods = set(matches(actions, METHODS))
    method_alternatives = []
    for line in actions.splitlines():
        choices = tuple(matches(choice, METHODS) for choice in re.split(r"\s*(?:หรือ|/)\s*", line))
        choices = tuple(choice for choice in choices if choice)
        if len(choices) > 1:
            method_alternatives.append(choices)
    if re.search(r"(?:น้ำมัน|เนย)[^\n]{0,30}สำหรับทอด|\(\s*ทอด(?:เป็น|ให้|จน)[^()\n]*\)", mandatory):
        methods.add("ทอด")
    if matches(mandatory + "\n" + actions, {"ทอดน้ำมันท่วม": METHODS["ทอดน้ำมันท่วม"]}):
        methods.update(("ทอด", "ทอดน้ำมันท่วม"))
    if (title.startswith("ไข่เจียว") and re.search(r"น้ำมัน(?:ให้)?ร้อน", actions)
            and re.search(r"เทไข่[^\n]{0,60}ลง(?:ใน)?(?:กระทะ|กะทะ)", actions)):
        methods.add("ทอด")
    conflicts.update(methods)
    if "เตาอบ" in actions:
        conflicts.add("เตาอบ")
    if re.search(
        r"เตา(?:แก๊ส|ไฟฟ้า)|ตั้งไฟ|ตั้ง[^\n]{0,40}(?:หม้อ|กระทะ)|บน(?:เตา|ไฟ)|"
        r"(?:ปรุง|เคี่ยว|ต้ม|ทอด|ผัด|นึ่ง)?[^\n]{0,40}ไฟ(?:กลาง|อ่อน|แรง)", actions,
    ):
        conflicts.add("เตา")
    if title.startswith("แกง") or re.search(r"^(?:ไก่|chicken)[^\n]{0,24}(?:คาราฮี|karahi|curry)", title, re.I):
        conflicts.add("แกง")
        # A substring check also matches ถั่วลูกไก่, which is a legume rather
        # than poultry. Use the same ingredient matcher as conflict detection.
        if "ไก่" in conflicts:
            conflicts.add("แกงไก่")
    if (title.startswith(("แกง", "ต้มยำ")) and "กะทิ" in conflicts):
        conflicts.add("แกงกะทิ")
    # A soup name describes the finished dish. Tom yum sauce in pasta is
    # neither tom yum soup nor a reason to prohibit boiling the pasta.
    if re.match(r"^ต้มยำ(?!ซอส)|^tom[ -]+yum\b(?![ -]+sauce\b)", title):
        conflicts.add("ต้มยำ")
        if "น้ำข้น" in title or "creamy" in title or conflicts & {"นม", "ครีม"}:
            conflicts.add("ต้มยำน้ำข้น")
    if "ปลาดิบ" in title or "ปลาดิบ" in mandatory:
        conflicts.add("ปลาดิบ")
    if title.startswith("ผัดผัก"):
        conflicts.add("ผัดผัก")
    if meal_type in METADATA_KIND:
        conflicts.add(meal_type)
    kinds = set(matches(title, KINDS))
    # MenuFusion source sections identify snack recipes. A tom-yum flavored
    # fried snack should not be treated as a soup just because the flavor is
    # named in the middle of its title.
    if meal_type == "ของทานเล่น" and re.search(r"ต้มยำ", title) \
            and not re.match(r"^ต้มยำ(?!แห้ง|ซอส)", title):
        kinds.discard("ซุป")
    # Avoid calling a side dish a soup/bread recipe just because its name says
    # it is eaten with one, or names bread as an accompaniment.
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
    # Use an explicit serving phrase from the source. Ingredient mentions also
    # occur in recipe text and alone do not establish an accompaniment.
    serving_mentions = tuple(hit["food"].strip() for hit in SERVING_WITH.finditer(body))
    supplemental_methods = matches(title + "\n" + "\n".join(parts["ingredient"]), TITLE_METHODS)
    regions = matches(title + "\n" + body, REGION_EVIDENCE)
    main_match = PRIMARY_INGREDIENT.search(body)
    primary_ingredients = matches(strip_substitution_notes(main_match[1]), INGREDIENTS) if main_match else frozenset()
    return RecipeEvidence(
        frozenset(ingredients), frozenset(kinds), frozenset(methods), frozenset(conflicts),
        serving_mentions, alternatives, tuple(method_alternatives), supplemental_methods, title,
        regions, primary_ingredients,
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
