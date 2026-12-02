"""Build and query a local inverted BM25 index for the prepared corpus.

This index contains derived recipe text statistics; source documents remain
the authority and the index can be rebuilt without models or network access.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..search import tokenization

PATH = Path(__file__).resolve().parents[4] / "data/indexes/local_bm25_postings.sqlite3"
SCHEMA = 1


@lru_cache(maxsize=1)
def identity(engine):
    return {"schema": SCHEMA, "build_id": engine.manifest["build_id"],
            "documents_sha256": engine.manifest["artifacts"]["documents"]["sha256"],
            "chunks_sha256": engine.manifest["artifacts"]["chunks"]["sha256"],
            "lexical_sha256": engine.manifest["artifacts"].get("lexical", {}).get("sha256"),
            "pythainlp": engine.version("pythainlp"), "rank_bm25": engine.version("rank-bm25"),
            "title_aliases": engine.TITLE_ALIAS_SEARCH,
            "indexer_sha256": engine.sha256_file(__file__),
            "engine_sha256": engine.sha256_file(engine.__file__),
            "tokenizer_sha256": engine.sha256_file(tokenization.__file__),
            "constraints_sha256": engine.sha256_file(engine.constraints.__file__)}


def build(engine, path=PATH):
    """Create a new database atomically; never alter the vector index manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    started = time.perf_counter()
    try:
        with closing(sqlite3.connect(temp)) as db, db:
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE postings (field INTEGER, term TEXT, doc INTEGER, score REAL, "
                       "PRIMARY KEY(field, term, doc)) WITHOUT ROWID")
            db.execute("INSERT INTO metadata VALUES (?, ?)", ("identity", json.dumps(identity(engine), sort_keys=True)))
            counts = []
            for field, index in enumerate((engine.title_bm25, engine.ingredient_bm25, engine.bm25)):
                lengths = np.asarray(index.doc_len, dtype=float)
                entries = []
                for doc, freqs in enumerate(index.doc_freqs):
                    for term, frequency in freqs.items():
                        idf = index.idf.get(term) or 0
                        score = idf * (frequency * (index.k1 + 1) /
                                       (frequency + index.k1 * (1 - index.b + index.b * lengths[doc] / index.avgdl)))
                        if score:
                            entries.append((field, term, doc, float(score)))
                db.executemany("INSERT INTO postings VALUES (?, ?, ?, ?)", entries)
                counts.append(len(entries))
            db.execute("INSERT INTO metadata VALUES (?, ?)", ("counts", json.dumps(counts)))
            result = db.execute("PRAGMA integrity_check").fetchone()[0]
            if result != "ok":
                raise ValueError(f"Index integrity check failed: {result}")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return {"path": str(path), "bytes": path.stat().st_size, "postings": counts,
            "seconds": time.perf_counter() - started, "identity": identity(engine)}


def scores(engine, tokens, path=PATH):
    """Return exact rank_bm25 field scores via indexed term postings."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError("ไม่พบ local BM25 index: รัน Notebook 02 ก่อน")
    indexes = (engine.title_bm25, engine.ingredient_bm25, engine.bm25)
    vectors = [np.zeros(index.corpus_size) for index in indexes]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM metadata WHERE key = 'identity'").fetchone()
        if not row or json.loads(row[0]) != identity(engine):
            raise RuntimeError("local BM25 index ไม่ตรง corpus หรือโค้ด: สร้าง index ใหม่")
        for term in tokens:
            for field in range(len(indexes)):
                for doc, score in db.execute(
                    "SELECT doc, score FROM postings WHERE field = ? AND term = ?", (field, term)
                ):
                    vectors[field][doc] += score
    return vectors
