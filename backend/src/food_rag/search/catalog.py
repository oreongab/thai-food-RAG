"""Lazy recipe catalog loader with manifest verification and Markdown fallback."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from . import constraints
from .embeddings import BGE_SPEC
from .sections import make_fallback_chunks, read_recipe_documents, recipe_sections, sha256_file

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "backend" / "retrieval"
MANIFEST_PATH = WORK / "index_manifest.json"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


@dataclass
class RecipeCatalog:
    """Prepared recipe corpus, parsed sections, and derived evidence."""

    root: Path
    work_dir: Path
    manifest: dict
    prepared_only: bool
    documents: list[dict]
    chunks: list[dict]
    lexical_config: dict
    documents_by_key: dict[str, dict] = field(init=False)
    chunks_by_id: dict[str, dict] = field(init=False)
    sections_by_key: dict[str, tuple[str, str]] = field(init=False)
    evidence_by_key: dict[str, constraints.RecipeEvidence] = field(init=False)
    title_by_key: dict[str, str] = field(init=False)
    normalized_title_by_key: dict[str, str] = field(init=False)
    keys_by_title: dict[str, list[str]] = field(init=False)
    field_keys: tuple[str, ...] = field(init=False)
    collection_name: str | None = field(init=False)

    def __post_init__(self) -> None:
        self.documents_by_key = {doc["recipe_key"]: doc for doc in self.documents}
        self.chunks_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.sections_by_key = {
            key: recipe_sections(doc) for key, doc in self.documents_by_key.items()
        }
        self.evidence_by_key = {
            key: constraints.recipe_evidence(doc) for key, doc in self.documents_by_key.items()
        }
        self.title_by_key = {
            key: constraints.normalize(doc["title"]) for key, doc in self.documents_by_key.items()
        }
        self.normalized_title_by_key = {
            key: constraints.normalize_title(doc["title"])
            for key, doc in self.documents_by_key.items()
        }
        keys_by_title: dict[str, list[str]] = defaultdict(list)
        for key, title in self.normalized_title_by_key.items():
            keys_by_title[title].append(key)
        self.keys_by_title = dict(keys_by_title)
        self.field_keys = tuple(self.documents_by_key)
        self.collection_name = (self.manifest.get("index") or {}).get("collection_name")


def load_catalog(root: Path = ROOT, work_dir: Path = WORK) -> RecipeCatalog:
    """Load prepared JSONL artifacts when present, or fall back to dataset Markdown."""
    manifest_path = work_dir / "index_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prepared_only = manifest.get("stage") == "prepared"
    if not prepared_only and (
        manifest.get("stage") != "indexed" or manifest.get("embedding") != BGE_SPEC
    ):
        raise RuntimeError("รัน 01_prepare_documents.ipynb เพื่อเตรียมคลังสูตร")

    for source in manifest["corpus"]["files"]:
        if sha256_file(root / source["path"]) != source["sha256"]:
            raise RuntimeError(
                "Markdown เปลี่ยนแล้ว ให้รัน Notebook 01 ใหม่ "
                f"แล้วตรวจว่าดัชนี dense ยังตรงกับ corpus หากใช้ neural: {source['path']}"
            )

    doc_artifact = manifest["artifacts"]["documents"]
    chunk_artifact = manifest["artifacts"]["chunks"]
    doc_path = work_dir / doc_artifact["file"]
    chunk_path = work_dir / chunk_artifact["file"]

    if doc_path.is_file() and chunk_path.is_file():
        if sha256_file(doc_path) != doc_artifact["sha256"]:
            raise RuntimeError("ไฟล์ documents ไม่ตรงกับ manifest ต้องสร้างใหม่")
        if sha256_file(chunk_path) != chunk_artifact["sha256"]:
            raise RuntimeError("ไฟล์ chunks ไม่ตรงกับ manifest ต้องสร้างใหม่")
        documents = _read_jsonl(doc_path)
        chunks = _read_jsonl(chunk_path)
        if (
            len(documents) != manifest["corpus"]["recipe_count"]
            or len(chunks) != manifest["chunking"]["chunk_count"]
        ):
            raise ValueError("จำนวน document/chunk ไม่ตรงกับ manifest")
    else:
        documents = read_recipe_documents(root)
        chunks = make_fallback_chunks(documents)
        prepared_only = True

    index_meta = manifest.get("index") or {}
    lexical_config = {
        "k1": index_meta.get("bm25_k1", 1.5),
        "b": index_meta.get("bm25_b", 0.75),
    }
    return RecipeCatalog(
        root=root,
        work_dir=work_dir,
        manifest=manifest,
        prepared_only=prepared_only,
        documents=documents,
        chunks=chunks,
        lexical_config=lexical_config,
    )


_CATALOG_LOCK = Lock()
_CATALOG: RecipeCatalog | None = None


def get_catalog() -> RecipeCatalog:
    """Return the singleton RecipeCatalog, loading it lazily on first access."""
    global _CATALOG
    if _CATALOG is None:
        with _CATALOG_LOCK:
            if _CATALOG is None:
                _CATALOG = load_catalog()
    return _CATALOG


def reset_catalog_cache() -> None:
    """Clear the cached catalog (primarily for isolated unit tests)."""
    global _CATALOG
    with _CATALOG_LOCK:
        _CATALOG = None
