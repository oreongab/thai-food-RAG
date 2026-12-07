"""Generic requested-count extraction for recipe queries."""

from __future__ import annotations

import re

from . import constraints

COUNT = r"(?P<count>[1-5๑-๕]|หนึ่ง|สอง|สาม|สี่|ห้า)"
_COUNT_SUFFIX = re.compile(
    rf"\s+ขอ(?:สัก)?\s*{COUNT}\s*(?:สูตร|เมนู|ตัวเลือก|อย่าง)(?:ให้หน่อย|หน่อย)?[?.]?$"
)
_COUNT_PREFIX = re.compile(rf"ขอ(?:สัก)?\s*{COUNT}\s*(?=สูตร|เมนู|ตัวเลือก|อย่าง)")
SPELLED_COUNTS = {"หนึ่ง": 1, "สอง": 2, "สาม": 3, "สี่": 4, "ห้า": 5}


def extract_requested_count(question: str) -> int | None:
    """Extract an explicitly requested number of recipe results (1-5), if present."""
    text = " ".join(constraints.normalize(question).split())
    match = _COUNT_SUFFIX.search(text) or _COUNT_PREFIX.match(text)
    if not match:
        return None
    value = match["count"]
    return int(value) if value.isdecimal() else SPELLED_COUNTS[value]
