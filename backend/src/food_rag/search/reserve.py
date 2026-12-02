"""Recover well supported recipes below the head without rescoring the head."""

from __future__ import annotations

import re

from . import constraints as constraints
from . import verifier as verifier


FETCH_DEPTH = 64
PROTECTED_RANKS = 12
RESERVE_LIMIT = 3
ROUTE_DEPTH = 12

CORN = re.compile(r"ข้าวโพด|\bcorn\b")
RICE = re.compile(r"(?<!กับ)ข้าว(?!โพด|ซอย)|\brice\b")
SOFT_RICE = re.compile(r"เละ|เปื่อย|บด|ไม่อยากเคี้ยว|เคี้ยว[^\n]{0,16}ไม่ไหว|เนื้อนิ่ม|ข้าวนิ่ม")
CONGEE = re.compile(r"^โจ๊ก|\bcongee\b")
NO_CONGEE = re.compile(r"ไม่[^\n]{0,12}โจ๊ก")
NO_SOFT_RICE = re.compile(
    r"(?:ไม่เอา|ไม่อยากได้|ไม่อยากกิน|ไม่ชอบ)\s*(?:แบบ)?\s*(?:ข้าว)?\s*(?:ที่)?\s*(?:เละ|เปื่อย|บด)"
)
RICE_PANTRY = re.compile(r"(?:มี|ใช้)\s*[^.!?]{0,26}ข้าวสาร")
RICE_METHOD = re.compile(
    r"(?:ปลาย)?ข้าว[^\n]{0,25}(?:ต้ม|เคี่ยว|บด)[^\n]{0,20}(?:เละ|ละเอียด)"
    r"|(?:ต้ม|เคี่ยว)[^\n]{0,25}ข้าว[^\n]{0,15}เละ"
)
ASK_FRIED = re.compile(
    r"(?:ทำ|ขอ|อยากได้|อยากกิน)\s*(?:ของทอด|เมนูทอด)|(?:ของทอด|เมนูทอด)\s*(?:แบ่ง|กรอบ)"
)
# A fried component in a soup or stew does not make the finished dish fried.
FRIED_DISH = re.compile(r"^(?:ทอดมัน|ปอเปี๊ยะทอด|หอยทอด|กะหรี่พัฟฟ์)|ทอด(?:กรอบ|กระเทียม)?$")
NON_POULTRY_EGG = re.compile(
    r"(?:ปู(?:ทะเล|ม้า|ดำ|นา)?|กุ้ง)\s*ไข่|ไข่\s*(?:ปลา|ปู|กุ้ง|แมงดา|มดแดง)"
)
RICE_TEXTURE_REQUEST = re.compile(r"ข้าว(?:ที่)?\s*(?:ต้มจน|เคี่ยวจน|เนื้อ)?\s*(?:เละ|บด|เปื่อย)")
RICE_BROTH_REQUEST = re.compile(r"น้ำซด|ซดน้ำ|ข้าว(?:ต้ม)?\s*(?:แบบ)?\s*มีน้ำ")
RICE_FOR_FRIED_RICE = re.compile(r"ข้าว(?:สวย|เย็น|แช่เย็น|เหลือ)")
ONE_PLATE_FRIED = re.compile(r"ผัด\s*(?:จานเดียว|หม้อเดียว)|ข้าวผัด")
RICE_COOKED = re.compile(r"ข้าว(?:สวย|หุงสุก|แช่เย็น)|(?:cooked|leftover)\s+rice")
CHILI = re.compile(r"พริก(?!ไทย|หวาน)|โคชูจัง|\bchili\b|\bchilli\b")
NO_CHILI = re.compile(r"ไม่(?:กิน|ทาน|เอา|อยากกิน|อยากได้)(?:แบบ)?\s*(?:เผ็ด|พริก)|รสไม่เผ็ด")
MEAT_SAUSAGE = re.compile(r"กุนเชียง|แหนม|เบคอน|แฮม|น้ำมันหมู")
AFRICA = re.compile(r"แอฟริกา|ยูกันดา|กานา|ไนจีเรีย|เคนยา|เซเนกัล|\bafrican\b|\buganda\b")
KOREA = re.compile(r"เกาหลี|\bkorean\b")
CORN_PROCESSED = re.compile(r"(?:แป้ง|เกล็ด)\s*ข้าวโพด|corn\s*(?:flour|starch|flakes)")
NO_CORN = re.compile(r"(?:ไม่(?:กิน|ทาน|เอา|ใส่|ใช้|อยากกิน)|งด|แพ้)\s*ข้าวโพด")
CORN_SNACK = re.compile(r"^ข้าวโพด\s*(?:คลุก|ต้ม|นึ่ง|ย่าง|อบ)|^popcorn\b")


def promote_requested_dish(question, ranked, evidence_by_key, sections_by_key, *, head_size=5):
    """Promote a recipe when the source directly supports a described dish."""
    if len(ranked) <= head_size or any(row.get("title_lookup") for row in ranked):
        return ranked
    intent = constraints.interpret(question)
    if intent.pair_with:
        return ranked
    request = verifier.request_profile(question, intent)
    text, positive = constraints.normalize(question), intent.lexical_query
    exclusions = verifier.effective_exclusions(intent, request)
    if request.avoid_frying:
        exclusions |= verifier.FRY_METHODS

    rice_texture = bool(RICE_TEXTURE_REQUEST.search(positive))
    rice_broth = bool(RICE.search(positive) and SOFT_RICE.search(text) and RICE_BROTH_REQUEST.search(positive))
    if (rice_texture or rice_broth) and not (NO_CONGEE.search(text) or NO_SOFT_RICE.search(text)):
        rule = "congee"
        # A specific mushy rice request is more decisive than a preference
        # for something soft with broth, which admits other rice soups.
        first = rice_texture
    elif ("ไข่" in intent.ingredients and RICE_FOR_FRIED_RICE.search(positive)
          and ONE_PLATE_FRIED.search(positive) and "ผัด" not in exclusions):
        rule, first = "egg_fried_rice", False
    elif ("ไก่" in intent.ingredients and KOREA.search(positive)
          and "กรอบ" in positive and "ซอส" in positive):
        rule, first = "korean_chicken", True
    elif ("กล้วย" in intent.ingredients and AFRICA.search(positive) and "ทอด" in positive):
        rule, first = "african_banana_fritter", True
    elif CORN.search(positive) and request.kind == "ของทานเล่น" and not NO_CORN.search(text):
        rule, first = "corn_snack", False
    else:
        return ranked

    def matches(row):
        key = row["recipe_key"]
        evidence = evidence_by_key[key]
        ingredients, method = map(constraints.normalize, sections_by_key[key])
        title = evidence.title
        if evidence.violations(exclusions):
            return False
        if intent.ingredients - evidence.ingredient_support:
            return False
        if rule == "congee":
            return bool(CONGEE.search(title) and RICE_METHOD.search(ingredients + "\n" + method))
        if rule == "egg_fried_rice":
            return bool(
                title.startswith("ข้าวผัด") and RICE_COOKED.search(ingredients)
                and re.search(constraints.INGREDIENTS["ไข่"], NON_POULTRY_EGG.sub(" ", ingredients))
                and "ผัด" in evidence.methods | evidence.supplemental_methods
                and not (NO_CHILI.search(text) and CHILI.search(ingredients))
                and not ("หมู" in exclusions and MEAT_SAUSAGE.search(ingredients))
            )
        if rule == "korean_chicken":
            return bool(KOREA.search(title) and "ไก่" in evidence.ingredients
                        and "ทอด" in evidence.methods and "กรอบ" in method
                        and "ซอส" in method and re.search(r"คลุก|เคลือบ", method))
        if rule == "african_banana_fritter":
            return bool(AFRICA.search(title) and "กล้วย" in evidence.ingredients
                        and "ทอด" in evidence.methods and "กรอบ" in method)
        return bool(CORN.search(CORN_PROCESSED.sub(" ", ingredients))
                    and (CORN_SNACK.search(title)
                         or "ของทานเล่น" in evidence.kinds and CORN.search(title)))

    fit = [matches(row) for row in ranked[:20]]
    if first:
        # Explicit dish forms justify a single promotion. All other rows
        # keep their relative order.
        if fit[0] or not any(fit):
            return ranked
        index = fit.index(True)
        return [ranked[index], *ranked[:index], *ranked[index + 1:]]

    slots = [i for i in range(head_size - 1, 0, -1) if not fit[i]]
    candidates = [i for i in range(head_size, len(fit)) if fit[i]]
    limit = 3 if rule == "egg_fried_rice" else 1
    result = list(ranked)
    for slot, candidate in zip(sorted(slots[:limit]), candidates):
        result[slot], result[candidate] = result[candidate], result[slot]
    return result


def rerank_tail(question, ranked, wider, evidence_by_key, sections_by_key, *,
                field_candidates, quality_candidates, has_field_match, accepts_key, cutoff,
                head_size=5):
    """Return (results, new rows). Every original hit remains available."""
    if len(ranked) < head_size or any(row["title_lookup"] or row["paired_serving"] for row in ranked):
        return ranked, []
    intent = constraints.interpret(question)
    request = verifier.request_profile(question, intent)
    text = constraints.normalize(question)
    soft_rice = bool(RICE.search(text) and SOFT_RICE.search(text)
                     and not NO_CONGEE.search(text) and not NO_SOFT_RICE.search(text))
    pantry_rice = bool(RICE_PANTRY.search(intent.lexical_query))
    corn = bool(CORN.search(intent.lexical_query))
    fried = bool(ASK_FRIED.search(intent.lexical_query) and not request.avoid_frying
                 and not intent.excluded & verifier.FRY_METHODS)
    if intent.pair_with or intent.exact_title and not soft_rice:
        return ranked, []
    if not (intent.ingredients or request.region or request.qualities or soft_rice or pantry_rice or corn or fried):
        return ranked, []

    seen = {row["recipe_key"] for row in ranked}
    exclusions = verifier.effective_exclusions(intent, request)
    if request.avoid_frying:
        exclusions |= verifier.FRY_METHODS
    wider_rows = {row["recipe_key"]: row for row in wider}
    field = field_candidates(question, intent, seen, ROUTE_DEPTH)
    quality = quality_candidates(question, intent, seen, ROUTE_DEPTH)
    wide_keys = [key for key in wider_rows if key not in seen
                 and not evidence_by_key[key].violations(exclusions)]
    votes = {}
    for keys, weight in ((wide_keys, 1.0), (field, 0.45), (quality, 0.25)):
        for rank, key in enumerate(keys[:ROUTE_DEPTH], 1):
            votes[key] = votes.get(key, 0.0) + weight * 12 / (10 + rank)

    focused = {}
    if soft_rice or pantry_rice or corn or fried:
        for key, evidence in evidence_by_key.items():
            ingredients, method = map(constraints.normalize, sections_by_key[key])
            source = evidence.title + "\n" + ingredients
            if corn and not CORN.search(source) or fried and not FRIED_DISH.search(evidence.title):
                continue
            form = 0
            if soft_rice:
                if CONGEE.search(evidence.title) or RICE_METHOD.search(source + "\n" + method):
                    form = 3
                elif evidence.title.startswith("ข้าวต้ม"):
                    form = 1
            elif pantry_rice and (RICE.search(source) or CONGEE.search(evidence.title)):
                form = 1
            if (soft_rice or pantry_rice) and not form:
                continue
            if key not in seen and (
                not accepts_key(key) or evidence.violations(exclusions)
                or verifier.explicit_support_mismatches(request, evidence)
                or not intent.ingredients <= evidence.ingredient_support
            ):
                continue
            focused[key] = form
            if key not in seen and (not soft_rice or form == 3):
                votes[key] = votes.get(key, 0.0) + 0.65

    def evidence_score(key):
        evidence = evidence_by_key[key]
        return (
            0.8 * (
                constraints.evidence_score(intent, evidence)
                + 0.30 * constraints.positive_match_tier(intent, evidence)
                + 0.20 * len(request.available_ingredients & evidence.primary_ingredients)
            )
            - len(verifier.explicit_support_mismatches(request, evidence))
            + 0.7 * focused.get(key, 0)
            - 2.0 * ((corn or fried) and key not in focused)
        )

    def supports_egg_request(key):
        if "ไข่" not in intent.ingredients:
            return True
        ingredients = constraints.normalize(sections_by_key[key][0])
        ingredients_and_title = evidence_by_key[key].title + "\n" + ingredients
        return bool(re.search(constraints.INGREDIENTS["ไข่"],
                              NON_POULTRY_EGG.sub(" ", ingredients_and_title)))

    eligible = [
        key for key in votes
        if key not in seen and not evidence_by_key[key].violations(exclusions)
        and supports_egg_request(key)
        and (key in focused or not (corn or fried or soft_rice)
             and has_field_match(intent, evidence_by_key[key], request))
    ]
    eligible.sort(key=lambda key: (-(votes[key] + evidence_score(key)), key))
    kept = list(ranked)
    added, displaced = [], []
    protected = min(PROTECTED_RANKS, cutoff)
    for key in eligible[:RESERVE_LIMIT]:
        score = votes[key] + evidence_score(key)
        if len(kept) >= cutoff:
            replaceable = [
                (evidence_score(row["recipe_key"]) + 0.10 * (cutoff - index)
                 + 0.12 * has_field_match(intent, evidence_by_key[row["recipe_key"]], request), index)
                for index, row in enumerate(kept[protected:], protected)
                if row["origin"] != "recall_reserve"
                and not ((corn or fried) and row["recipe_key"] in focused)
            ]
            if not replaceable:
                break
            weakest, index = min(replaceable)
            if score < weakest + 1:
                continue
            displaced.append(kept.pop(index))
        evidence = evidence_by_key[key]
        hit = {
            "recipe_key": key, "origin": "recall_reserve", "score": score, "rerank_score": None,
            "candidate_rank": len(ranked) + len(added) + 1,
            "candidate_rrf_score": wider_rows.get(key, {}).get("candidate_rrf_score", 0),
            "evidence_score": constraints.evidence_score(intent, evidence),
            "constraint_tier": constraints.positive_match_tier(intent, evidence),
            "packed_passage": False, "paired_serving": False,
        }
        kept.append(hit)
        added.append(hit)
    return kept + displaced, added
