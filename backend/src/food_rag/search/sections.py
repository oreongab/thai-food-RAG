"""Shared corpus reading, section extraction, and hashing utilities."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from pathlib import Path

CORE_CATEGORIES = ("สูตรอาหารทั่วไป", "สูตรอาหารไทย", "สูตรอาหารนานาชาติ")

BOOK_INGREDIENTS = re.compile(r"^[ \t]*(?:ส่วนประกอบ|ส่วนผสม)[^\n]*$", re.M)
BOOK_METHOD = re.compile(r"^[ \t]*(?:วิธีปรุง(?:ประกอบอาหาร)?|วิธีทำ|ขั้นตอน)[^\n]*$", re.M)
BOOK_FOOTER = re.compile(r"^[ \t]*(?:คุณค่าโภชนาการ|หมายเหตุ)[^\n]*$", re.M)
HEADING = re.compile(r"^#{2,3}[ \t]+([^\n]+)", re.M)
BOOK_MEAL_TYPES = {
    "อาหารว่าง": "ของทานเล่น",
    "อาหารจานหลัก": "อาหารคาว",
    "เครื่องดื่ม": "เครื่องดื่ม",
}

_CHAPTER_RE = re.compile(r"(?ms)^## ([^\n]+)\n(.*?)(?=^## |\Z)")
_BOOK_SECTION_RE = re.compile(r"(?ms)^## ([^\n]+)\n(.*?)(?=^## |\Z)")
_BOOK_RECIPE_RE = re.compile(r"(?ms)^### ([^\n]+)\n(.*?)(?=^### |\Z)")


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recipe_meal_type(document: dict) -> str | None:
    """Resolve the normalized meal type for a recipe document."""
    return document.get("meal_type") or BOOK_MEAL_TYPES.get(document.get("source_section") or "")


def recipe_sections(document: dict) -> tuple[str, str]:
    """Extract (ingredients_text, method_text) from a recipe document body."""
    body = document["body"]
    if document.get("category") == "MenuFusion":
        ingredients_match = BOOK_INGREDIENTS.search(body)
        method_match = (
            BOOK_METHOD.search(body, ingredients_match.end()) if ingredients_match else None
        )
        if ingredients_match and method_match:
            footer = BOOK_FOOTER.search(body, method_match.end())
            return (
                body[ingredients_match.end():method_match.start()],
                body[method_match.end():footer.start() if footer else None],
            )

    ingredients: list[str] = []
    methods: list[str] = []
    headings = list(HEADING.finditer(body))
    for index, heading in enumerate(headings):
        label = heading[1].strip()
        stop = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        text = body[heading.end():stop]
        if label.startswith(("ส่วนผสม", "วัตถุดิบ", "เครื่องปรุง")):
            ingredients.append(text)
        elif label.startswith(("การเตรียม", "วิธีปรุง", "วิธีทำ", "ขั้นตอน")):
            methods.append(text)
    return "\n".join(ingredients), "\n".join(methods)


def read_recipe_documents(root: str | Path) -> list[dict]:
    """Read recipe documents directly from the dataset Markdown files."""
    root_path = Path(root)
    records: list[dict] = []
    for category in CORE_CATEGORIES:
        for path in sorted((root_path / "dataset" / category).glob("*.md")):
            relative = path.relative_to(root_path).as_posix()
            content = path.read_text(encoding="utf-8-sig")
            for match in _CHAPTER_RE.finditer(content):
                title = match.group(1).strip()
                body = match.group(2)
                records.append(
                    {
                        "recipe_key": f"{relative}::{title}",
                        "path": relative,
                        "title": title,
                        "category": category,
                        "meal_type": path.stem,
                        "source_section": None,
                        "body": body,
                    }
                )

    book_path = root_path / "dataset" / "MenuFusion.md"
    if book_path.is_file():
        relative = book_path.relative_to(root_path).as_posix()
        content = book_path.read_text(encoding="utf-8-sig")
        for section in _BOOK_SECTION_RE.finditer(content):
            section_name = section.group(1).strip()
            for match in _BOOK_RECIPE_RE.finditer(section.group(2)):
                title = match.group(1).strip()
                body = match.group(2)
                records.append(
                    {
                        "recipe_key": f"{relative}::{title}",
                        "path": relative,
                        "title": title,
                        "category": "MenuFusion",
                        "meal_type": None,
                        "source_section": section_name,
                        "body": body,
                    }
                )

    for doc in records:
        normalized_body = " ".join(unicodedata.normalize("NFKC", doc["body"]).casefold().split())
        doc["content_sha256"] = hashlib.sha256(normalized_body.encode("utf-8")).hexdigest()
    return records


def make_fallback_chunks(documents: list[dict]) -> list[dict]:
    """Create one chunk per document when prepared chunk artifacts are absent."""
    chunks: list[dict] = []
    for doc in documents:
        text = doc["body"].strip()
        identity = f"{doc['recipe_key']}::0::{hashlib.sha256(text.encode('utf-8')).hexdigest()}"
        chunks.append(
            {
                "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, identity)),
                "recipe_key": doc["recipe_key"],
                "path": doc["path"],
                "title": doc["title"],
                "category": doc["category"],
                "meal_type": doc["meal_type"],
                "chunk_index": 0,
                "text": text,
            }
        )
    return chunks
