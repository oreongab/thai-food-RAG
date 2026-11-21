from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from pythainlp.tokenize import word_tokenize
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents)
     if (path / "dataset").is_dir() and (path / "PLAN.md").is_file()),
    Path(__file__).resolve().parents[5],
)
WORK = ROOT / "backend" / "retrieval"
MANIFEST_PATH = WORK / "index_manifest.json"


class SearchResult(BaseModel):
    recipe_key: str
    title: str
    category: str
    meal_type: str | None
    source_section: str | None
    path: str
    score: float
    matched_chunk_id: str
    body: str
    citation: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[SearchResult]
    build_id: str


class RetrievalService:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self.work = root / "backend" / "retrieval"
        self.manifest = self._load_manifest()
        self.documents = self._load_jsonl(self.work / self.manifest["artifacts"]["documents"]["file"])
        self.chunks = self._load_jsonl(self.work / self.manifest["artifacts"]["chunks"]["file"])
        self.documents_by_key = {item["recipe_key"]: item for item in self.documents}
        self.chunks_by_id = {item["chunk_id"]: item for item in self.chunks}
        lexical = json.loads(
            (self.work / self.manifest["artifacts"]["lexical"]["file"]).read_text(
                encoding="utf-8"
            )
        )
        self.bm25 = BM25Okapi(lexical["tokens"], k1=lexical["k1"], b=lexical["b"])
        self.embedding_model = SentenceTransformer(
            self.manifest["embedding"]["model_id"],
            revision=self.manifest["embedding"]["revision"],
            device=os.getenv("EMBEDDING_DEVICE", "cpu"),
            cache_folder=str(self.work / "model_cache"),
            trust_remote_code=False,
        )
        qdrant_path = os.getenv("QDRANT_PATH")
        if qdrant_path:
            self.qdrant = QdrantClient(path=str(self.root / qdrant_path))
        else:
            self.qdrant = QdrantClient(
                url=os.getenv("QDRANT_URL", "http://localhost:6333"),
                api_key=os.getenv("QDRANT_API_KEY") or None,
                timeout=60,
            )
        self.collection_name = self.manifest["index"]["collection_name"]
        if not self.qdrant.collection_exists(self.collection_name):
            raise RuntimeError(f"ไม่พบ Qdrant collection: {self.collection_name}")

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _load_manifest(self) -> dict[str, Any]:
        if not MANIFEST_PATH.exists():
            raise RuntimeError("ยังไม่มี index_manifest.json; กรุณารัน notebook 01 และ 02")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if manifest.get("stage") != "indexed":
            raise RuntimeError("retrieval index ยังไม่พร้อมใช้งาน")
        for name in ("documents", "chunks", "lexical"):
            artifact = manifest["artifacts"][name]
            actual = hashlib.sha256(
                (self.work / artifact["file"]).read_bytes()
            ).hexdigest()
            if actual != artifact["sha256"]:
                raise RuntimeError(f"artifact ไม่ตรงกับ manifest: {artifact['file']}")
        return manifest

    @staticmethod
    def _tokens(text: str) -> list[str]:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        return [
            token
            for token in word_tokenize(normalized, engine="newmm", keep_whitespace=False)
            if any(character.isalnum() for character in token)
        ]

    def _collapse(
        self,
        hits: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for hit in hits:
            key = hit["recipe_key"]
            if key in seen:
                continue
            seen.add(key)
            results.append(hit)
            if len(results) == limit:
                break
        return results

    def _bm25(self, query: str, pool: int, limit: int) -> list[dict[str, Any]]:
        tokens = self._tokens(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), self.chunks[index]["chunk_id"]),
        )[:pool]
        hits = [
            {
                "recipe_key": self.chunks[index]["recipe_key"],
                "chunk_id": self.chunks[index]["chunk_id"],
                "score": float(scores[index]),
            }
            for index in order
            if scores[index] > 0
        ]
        return self._collapse(hits, limit)

    def _dense(self, query: str, pool: int, limit: int) -> list[dict[str, Any]]:
        # BGE-M3 ไม่ใช้ query prefix
        vector = self.embedding_model.encode(
            query.strip(),
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()
        points = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=pool,
            with_payload=True,
            with_vectors=False,
        ).points
        hits = [
            {
                "recipe_key": point.payload["recipe_key"],
                "chunk_id": str(point.id),
                "score": float(point.score),
            }
            for point in points
        ]
        return self._collapse(hits, limit)

    def search(self, query: str, mode: str = "hybrid", limit: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query ต้องไม่เป็นค่าว่าง")
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError("mode ต้องเป็น bm25, dense หรือ hybrid")
        pool = min(200, len(self.chunks))
        bm25_hits = self._bm25(query, pool, 20) if mode != "dense" else []
        dense_hits = self._dense(query, pool, 20) if mode != "bm25" else []
        if mode == "hybrid":
            ranked: dict[str, float] = {}
            evidence: dict[str, str] = {}
            for ranking in (dense_hits, bm25_hits):
                for rank, hit in enumerate(ranking, 1):
                    key = hit["recipe_key"]
                    ranked[key] = ranked.get(key, 0) + 1 / (60 + rank)
                    evidence.setdefault(key, hit["chunk_id"])
            hits = [
                {"recipe_key": key, "chunk_id": evidence[key], "score": score}
                for key, score in sorted(
                    ranked.items(), key=lambda item: (-item[1], item[0])
                )[:limit]
            ]
        else:
            hits = (bm25_hits or dense_hits)[:limit]
        return [
            SearchResult(
                recipe_key=hit["recipe_key"],
                title=self.documents_by_key[hit["recipe_key"]]["title"],
                category=self.documents_by_key[hit["recipe_key"]]["category"],
                meal_type=self.documents_by_key[hit["recipe_key"]]["meal_type"],
                source_section=self.documents_by_key[hit["recipe_key"]]["source_section"],
                path=self.documents_by_key[hit["recipe_key"]]["path"],
                score=hit["score"],
                matched_chunk_id=hit["chunk_id"],
                body=self.documents_by_key[hit["recipe_key"]]["body"].strip(),
                citation=(
                    f"{self.documents_by_key[hit['recipe_key']]['path']} — "
                    f"{self.documents_by_key[hit['recipe_key']]['title']}"
                ),
            )
            for hit in hits
        ]


app = FastAPI(title="Thai Food Retrieval API", version="0.1.0")
_service: RetrievalService | None = None


def get_service() -> RetrievalService:
    global _service
    if _service is None:
        try:
            _service = RetrievalService()
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return _service


@app.get("/health")
def health() -> dict[str, Any]:
    service = get_service()
    return {
        "status": "ok",
        "build_id": service.manifest["build_id"],
        "recipe_count": service.manifest["corpus"]["recipe_count"],
        "chunk_count": service.manifest["chunking"]["chunk_count"],
    }


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(min_length=1, description="ชื่อเมนู วัตถุดิบ หรือคำถาม"),
    mode: str = Query(default="hybrid"),
    limit: int = Query(default=5, ge=1, le=20),
) -> SearchResponse:
    service = get_service()
    try:
        results = service.search(q, mode=mode, limit=limit)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return SearchResponse(
        query=q,
        mode=mode,
        results=results,
        build_id=service.manifest["build_id"],
    )
