"""Carry recipe preferences through a chat and check them against recipe evidence."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from ..search import constraints as rules
from . import conversation

SOFT = re.compile(r"เจ็บคอ|ระคายคอ|อาหาร(?:เนื้อ)?นุ่ม|เคี้ยวง่าย")
MORE = re.compile(
    r"^(?:แล้ว\s*)?(?:(?:ทำ|มี(?:อะไร)?|เอา|ขอ|อยากได้)\s*)?"
    r"(?:อย่างอื่น|(?:เมนู|สูตร|แบบ|ตัวเลือก|อัน)อื่น|อะไรอีก|เพิ่มอีก|อีก(?:สัก)?(?:เมนู|สูตร|อย่าง|แบบ)?)"
    r"(?:ได้)?(?:อีก)?(?:ไหม|มั้ย|มั๊ย|ล่ะ|ได้ไหม|ได้มั้ย|ได้บ้าง)?$"
)
RESET_TOPIC = re.compile(r"^(?:เปลี่ยนเรื่อง|เปลี่ยนหัวข้อ|ขอเรื่องใหม่)\s*")
HEALED = re.compile(r"หายเจ็บคอแล้ว|ไม่เจ็บคอแล้ว")
ALLERGY = re.compile(r"(?<!ไม่)(?<!ไม่ได้)แพ้\s*(?:อาหาร(?:อย่าง|ประเภท|เช่น)?\s*)?")
ALLERGENS = {
    "ไข่": r"ไข่(?!มุก|ปลา)|มายองเนส|เมอแรงก์|\beggs?\b|mayonnaise",
    "นม": r"นม(?!ถั่วเหลือง|ข้าว|โอ๊ต|อัลมอนด์)|เนย(?!ถั่ว)|ชีส|โยเกิร์ต|ครีม|เวย์|เคซีน|\b(?:milk|dairy|butter|cheese|cream|whey|casein)\b",
    "ถั่วลิสง": r"ถั่วลิสง|ถั่วดิน|\bpeanuts?\b",
    "ถั่วเหลือง": r"ถั่วเหลือง|เต้าหู้|เต้าเจี้ยว|ซีอิ๊ว|ซอสถั่วเหลือง|มิโซะ|\b(?:soy|tofu|miso)",
    "ถั่วเปลือกแข็ง": r"ถั่วเปลือกแข็ง|อัลมอนด์|อัลม่อน|มะม่วงหิมพานต์|วอลนัต|พิสตาชิโอ|แมคคาเดเมีย|ฮาเซลนัต|"
                        r"เฮเซลนัต|พีแคน|almond|cashew|walnut|pistachio|macadamia|hazelnut|pecan",
    "กุ้ง": r"กุ้ง|กะปิ|\b(?:shrimp|prawns?)\b",
    "ปู": r"(?<![ลก])ปู(?!น)|crab",
    "หอย": r"หอย|น้ำมันหอย|ออยสเตอร์|oyster|mussel|clam|scallop",
    "ปลาหมึก": r"ปลาหมึก|หมึกกล้วย|หมึกกระดอง|squid|calamari",
    "ปลา": r"ปลา(?!ย|น)|แซลมอน|ทูน่า|แอนโชวี่|\b(?:fish|salmon|tuna|anchov)",
    "อาหารทะเล": r"ทะเล|กุ้ง|กะปิ|ปลา(?!ย|น)|หมึก|หอย|(?<![ลก])ปู(?!น)|"
                    r"seafood|shrimp|prawn|fish|salmon|tuna|squid|oyster|crab",
    "ข้าวสาลี": r"สาลี|บะหมี่|พาสต้า|มักกะโรนี|ขนมปัง|ซีอิ๊ว|กลูเตน|\b(?:wheat|gluten|bread|pasta|flour)\b",
    "งา": r"งาขาว|งาดำ|น้ำมันงา|(?:^|[\s(])งา(?=[\s,)0-9]|$)|sesame|tahini",
}
ALLERGY_ALIASES = {
    **{name: name for name in ALLERGENS}, "นมวัว": "นม", "นมสด": "นม", "ผลิตภัณฑ์นม": "นม",
    "นมถั่วเหลือง": "ถั่วเหลือง", "ไข่ไก่": "ไข่", "ไข่เป็ด": "ไข่", "ไข่ขาว": "ไข่", "ไข่แดง": "ไข่",
    "แป้งสาลี": "ข้าวสาลี", "กลูเตน": "ข้าวสาลี",
    "ถั่ว": "ถั่ว", "งาดำ": "งา", "งาขาว": "งา", "เนื้อปลา": "ปลา", "น้ำปลา": "ปลา",
}
ALLERGENS["ถั่ว"] = r"ถั่ว|อัลมอนด์|มะม่วงหิมพานต์|วอลนัต|nut|bean|peanut|soy"
FOOD_EXCLUSIONS = {
    **rules.FORBIDDEN_ALIASES,
    "หมูกรอบ": "หมูกรอบ", "ของกรอบ": "ของกรอบ", "อาหารกรอบ": "ของกรอบ",
}
FOOD_ALTERNATIVES = "|".join(map(re.escape, sorted(FOOD_EXCLUSIONS, key=len, reverse=True)))
POST_EXCLUSION = re.compile(
    rf"(?:กิน|ทาน|ใส่|ใช้|เอา)\s*(?P<food>{FOOD_ALTERNATIVES})\s*ไม่(?:ได้|ไหว|ลง)"
)
PREFIX_EXCLUSION = re.compile(
    rf"(?:ไม่(?:ขอ|อยากกิน|อยากได้|กิน|ทาน|เอา|ใส่|ใช้)|งด|เลี่ยง)\s*"
    rf"(?P<food>(?:{FOOD_ALTERNATIVES})(?:\s*(?:กับ|และ|หรือ|,)\s*(?:{FOOD_ALTERNATIVES}))*)"
)
ALLERGY_ALTERNATIVES = "|".join(map(re.escape, sorted(ALLERGY_ALIASES, key=len, reverse=True)))
ALLERGY_ITEM = re.compile(rf"^(?P<item>{ALLERGY_ALTERNATIVES})")
ALLERGY_JOIN = re.compile(r"^\s*(?:กับ|และ|หรือ|[,/])\s*")
ALLERGY_STOP = re.compile(
    r"^\s*(?:$|[?!.]|กิน(?:อะไร|ได้|ไม่ได้)|มี|แต่|ใน|ขอ|ช่วย|แนะนำ|ใช้|อยาก|หา|ทำ|ให้|ต้อง|ด้วย|"
    r"แกง|ซุป|โจ๊ก|ข้าว|ครับ|ค่ะ|นะ)"
)
UNPARSED_EXCLUSION = re.compile(r"(?:ไม่(?:กิน|ทาน|ใส่|เอา|ใช้)|งด|เลี่ยง)|(?:กิน|ทาน|ใส่|ใช้)[^\n]{1,35}ไม่(?:ได้|ไหว|ลง)")
EMERGENCY = re.compile(r"หายใจไม่ออก|หายใจลำบาก|กลืนน้ำลายไม่ได้|น้ำลายไหลเพราะกลืนไม่ได้")
ALLERGY_DISCLOSURE = "คัดจากส่วนผสมที่สูตรระบุครับ เช็กฉลากของเครื่องปรุงและการสัมผัสปนกันด้วย โดยเฉพาะน้ำซุป ซอส และอุปกรณ์"
SOFT_TEXTURE = re.compile(r"นิ่ม|นุ่ม|เปื่อย|เละ|ปั่น[^\n]{0,40}(?:เนียน|ละเอียด)|บด[^\n]{0,35}(?:เนียน|ละเอียด)")
SOFT_TITLE_BLOCK = re.compile(r"กรอบ|ทอด|แห้ง|พริก|ต้มยำ|ต้มโคล้ง|น้ำวุ้น")
CHEWY_MAIN = re.compile(r"ปลาหมึก|คอหมู|ซี่โครง|กระดูกหมู|เอ็น(?:วัว|หมู)")
SOFT_SEASONING = re.compile(
    r"พริก(?!ไทย)|ซอสเผ็ด|น้ำส้มสายชู|น้ำมะนาว|มะขามเปียก|พริกไทย|หมี่กรอบ|กระเทียมเจียว|น้ำจิ้ม|ครูตองซ์|กรอบ"
)
MAIN_USE = re.compile(r"ผัด|โขลก|ปั่น|คลุก|หมัก|ผสม|ยัด|เคี่ยว|ตุ๋น|ต้ม|ใส่[^\n]{0,35}ลงไป")
FINISHING = re.compile(r"ปรุงรส|โรย|ตกแต่ง|เสิร์ฟคู่|กินคู่|ทานคู่")
FAMILIES = ("โจ๊ก", "ข้าวต้ม", "แกงจืด", "ซุป", "มันบด")
SWAP = re.compile(
    r"ใช้\s*(?P<replacement>[ก-๙a-z -]{2,35}?)\s*แทน\s*(?P<original>[ก-๙a-z -]{2,35}?)"
    r"(?=\s*(?:ได้(?:ไหม|มั้ย|หรือไม่)?|ในสูตร|ในเมนู|ได้หรือเปล่า|$))"
)


class ChatContext(BaseModel):
    meal: Literal["soft", "mild", "medical", "swallowing"] | None = None
    family: Literal["โจ๊ก", "ข้าวต้ม", "แกงจืด", "ซุป", "มันบด"] | None = None
    avoid: list[Annotated[str, Field(max_length=50)]] = Field(default_factory=list, max_length=18)
    avoid_spicy: bool = False
    allergens: list[Annotated[str, Field(max_length=40)]] = Field(default_factory=list, max_length=18)
    unknown_allergy: bool = False
    available_ingredients: list[Annotated[str, Field(max_length=60)]] = Field(default_factory=list, max_length=18)
    shown: list[Annotated[str, Field(max_length=64)]] = Field(default_factory=list, max_length=30)
    last_recipe_ids: list[Annotated[str, Field(max_length=64)]] = Field(default_factory=list, max_length=5)
    detail_question: str = Field(default="", max_length=500)
    topic: str = Field(default="", max_length=500)


def food_terms(text, previous):
    """Recognize both preposed and postposed exclusions before searching."""
    blocked = set(previous.avoid) & set(FOOD_EXCLUSIONS.values())
    interpreted = rules.interpret(text)
    allowed = text

    def postposed_exclusion(hit):
        blocked.update(FOOD_EXCLUSIONS[food] for food in re.findall(FOOD_ALTERNATIVES, hit["food"]))
        return " "

    def prefixed_exclusion(hit):
        foods = {FOOD_EXCLUSIONS[food] for food in re.findall(FOOD_ALTERNATIVES, hit["food"])}
        # Delegate Thai negation scope to the same parser used by retrieval.
        # This keeps texture/form preferences from becoming ingredient bans.
        accepted = foods if not hit.group().lstrip().startswith("ไม่") else foods & interpreted.excluded
        blocked.update(accepted)
        return " " if accepted == foods else hit.group()

    def general_exclusion(hit):
        foods = {rules.FORBIDDEN_ALIASES[food] for food in re.findall(rules.FORBIDDEN, hit["terms"])}
        accepted = foods & interpreted.excluded
        blocked.update(accepted)
        return " " if accepted == foods else hit.group()

    allowed = POST_EXCLUSION.sub(postposed_exclusion, allowed)
    allowed = PREFIX_EXCLUSION.sub(prefixed_exclusion, allowed)
    allowed = rules.NO.sub(general_exclusion, allowed)
    allergens = set(previous.allergens) & ALLERGENS.keys()
    unknown = False
    spans = []
    mentioned = False
    for mention in ALLERGY.finditer(allowed):
        mentioned = True
        start = mention.end()
        offset = start
        item = ALLERGY_ITEM.match(allowed[offset:])
        if not item:
            unknown = True
            continue
        while item:
            allergens.add(ALLERGY_ALIASES[item["item"]])
            offset += item.end()
            join = ALLERGY_JOIN.match(allowed[offset:])
            if join and not ALLERGY_STOP.match(allowed[offset + join.end():]):
                offset += join.end()
                item = ALLERGY_ITEM.match(allowed[offset:])
                if not item:
                    unknown = True
            else:
                if not ALLERGY_STOP.match(allowed[offset:]):
                    unknown = True
                break
        spans.append((mention.start(), offset))
    for begin, end in reversed(spans):
        allowed = allowed[:begin] + " " + allowed[end:]
    return " ".join(allowed.split()), sorted(blocked), sorted(allergens), (unknown if mentioned else previous.unknown_allergy)


def family_in(text):
    return next((kind for kind in FAMILIES if kind in text), None)


def requested_swap(text):
    match = SWAP.search(text)
    if match:
        return match["original"].strip(), match["replacement"].strip()
    return None


def substitution(engine, document, question, context):
    """Use a substitution only when its role and the remaining ingredient list agree."""
    title = document["title"]
    ingredients, method = engine.recipe_sections(document)
    if (title.startswith("แกงจืด") and "เต้าหู้ไข่" in ingredients
            and ("เต้าหู้ไข่" in question or "ไข่" in context.allergens)):
        old, new = "เต้าหู้ไข่", "เต้าหู้ขาว"
    elif (title.startswith(("ซุปฟักทอง", "ซุปแครอท")) and "เติมนม" in method
          and ("นม" in question or "นม" in context.allergens)):
        old, new = "นม", "น้ำซุปผักรสอ่อน"
    elif "นม" in question and any("นม" in line and "ไม่บังคับ" in line for line in ingredients.splitlines()):
        old, new = "นม", None
    else:
        return None

    body = document["body"].replace(old, new or "")
    check = rules.normalize(title.replace(old, new or "") + "\n" + body)
    if any(re.search(ALLERGENS[allergen], check, re.I | re.M) for allergen in context.allergens):
        return None
    modified = {**document, "title": title.replace(old, new or ""), "body": body}
    if rules.recipe_evidence(modified).violations(frozenset(context.avoid)):
        return None
    if new is None:
        return f"งด{old}ได้ครับ สูตร {title} ระบุว่าส่วนนี้ไม่บังคับ"
    reason = (
        "สูตรใส่เต้าหู้เป็นชิ้นในน้ำซุป ใช้เต้าหู้ขาวเป็นชิ้นเพื่อคงรูปแบบของเมนู"
        if old == "เต้าหู้ไข่" else "น้ำซุปผักใช้ปรับความข้นได้ รสจะมันน้อยลง"
    )
    return f"ลองใช้{new}แทน{old}ครับ {reason}"


def conflicts(engine, document, context):
    text = rules.normalize(document["title"] + "\n" + document["body"])
    if context.avoid_spicy and (conversation.CHILI_SEASONING.search(text) or "เผ็ด" in text):
        return True
    if context.allergens and not engine.recipe_sections(document)[0].strip():
        return True
    if any(re.search(ALLERGENS[food], text, re.I | re.M) for food in context.allergens):
        return True
    excluded = frozenset(context.avoid)
    if engine.evidence_by_key[document["recipe_key"]].violations(excluded):
        return True
    return any((food == "หมูกรอบ" and "หมูกรอบ" in text)
               or (food == "ของกรอบ" and "กรอบ" in text) for food in excluded)


def meal_options(engine, family, text, context, category):
    """Return recipes with no detected conflicts and clearly scoped modifications."""
    requested = rules.interpret(text).ingredients
    options = []
    for key, doc in engine.documents_by_key.items():
        if category and doc["category"] != category:
            continue
        title = doc["title"]
        kind = next((name for name in FAMILIES if title.startswith(name)), None)
        if kind is None or family and kind != family or SOFT_TITLE_BLOCK.search(title):
            continue
        if conflicts(engine, doc, context) or not requested <= engine.evidence_by_key[key].ingredient_support:
            continue
        ingredients, method = engine.recipe_sections(doc)
        if not ingredients.strip() or not method.strip():
            continue
        if context.meal == "soft" and ("มะเขือเทศ" in ingredients or CHEWY_MAIN.search(title)):
            continue
        if kind in {"แกงจืด", "ซุป", "มันบด"} and not SOFT_TEXTURE.search(ingredients + method):
            continue
        flags = set(SOFT_SEASONING.findall(ingredients + "\n" + method))
        changes = []
        for flag in sorted(flags):
            if flag == "พริก" or flag not in {"พริกไทย", "หมี่กรอบ", "กระเทียมเจียว", "น้ำจิ้ม", "ครูตองซ์"}:
                break
            if any(MAIN_USE.search(line) for line in ingredients.splitlines() if flag in line):
                break
            actions = [line for line in method.splitlines() if flag in line]
            if any(not FINISHING.search(line) or MAIN_USE.search(line) for line in actions):
                break
            if not actions and flag != "พริกไทย":
                break
            changes.append(flag)
        else:
            options.append((bool(changes), FAMILIES.index(kind), len(title), key, changes))
    options.sort(key=lambda row: row[:4])
    return [(key, changes) for _, _, _, key, changes in options]
