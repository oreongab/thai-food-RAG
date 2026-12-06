"""Shared retrieval pipeline for the web API and Notebook 03."""

from collections import defaultdict
from contextvars import ContextVar
from functools import lru_cache
from statistics import mean
import gzip
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
import re
import sys
from pathlib import Path
from threading import Lock, RLock
import time

from dotenv import load_dotenv
import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import BGEEncoder, BGE_SPEC, BGE_REVISION, BGE_WEIGHTS_FILE, BGE_WEIGHTS_REPO
from ..storage import qdrant_index
from .tokenization import REQUEST_WORDS, character_ngrams, lexical_tokens, query_terms
from . import lexical_scoring

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "backend" / "retrieval"
MANIFEST_PATH = WORK / "index_manifest.json"
load_dotenv(ROOT / ".env", override=False)
os.environ.setdefault("HF_MODULES_CACHE", str(WORK / "model_cache" / "modules"))

from . import constraints as constraints
from ..chat import conversation, preferences
from . import focused as focused
from .model_cache import GTE_ID, GTE_REVISION, GTE_CODE_REVISION, GTE_WEIGHTS_SHA256
from . import recall as recall
from . import reserve as reserve
from . import verifier as verifier

BGE_CACHE = Path(os.getenv("BGE_MODEL_CACHE") or WORK / "model_cache").expanduser()
BGE_BATCH_SIZE = int(os.getenv("BGE_BATCH_SIZE", "8"))
if BGE_BATCH_SIZE < 1:
    raise ValueError("BGE_BATCH_SIZE ต้องเป็นจำนวนเต็มบวก")


# Prepared corpus and its versioned artifacts

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
prepared_only = manifest.get("stage") == "prepared"
if not prepared_only and (manifest.get("stage") != "indexed" or manifest.get("embedding") != BGE_SPEC):
    raise RuntimeError("รัน 01_prepare_documents.ipynb เพื่อเตรียมคลังสูตร")
for source in manifest["corpus"]["files"]:
    if sha256_file(ROOT / source["path"]) != source["sha256"]:
        raise RuntimeError(f"Markdown เปลี่ยนแล้ว ให้รัน Notebook 01 ใหม่ แล้วตรวจว่าดัชนี dense ยังตรงกับ corpus หากใช้ neural: {source['path']}")
for name in ("documents", "chunks"):
    artifact = manifest["artifacts"][name]
    if sha256_file(WORK / artifact["file"]) != artifact["sha256"]:
        raise RuntimeError(f"ไฟล์ {name} ไม่ตรงกับ manifest ต้องสร้างใหม่")
documents = read_jsonl(WORK / manifest["artifacts"]["documents"]["file"])
chunks = read_jsonl(WORK / manifest["artifacts"]["chunks"]["file"])
if len(documents) != manifest["corpus"]["recipe_count"] or len(chunks) != manifest["chunking"]["chunk_count"]:
    raise ValueError("จำนวน document/chunk ไม่ตรงกับ manifest")

lexical_artifact = manifest["artifacts"].get("lexical")
lexical_path = WORK / lexical_artifact["file"] if lexical_artifact else None
if lexical_path is None or not lexical_path.is_file():
    # The lexical cache is generated and is absent in a fresh checkout.
    chunk_tokens = [lexical_tokens(chunk["title"] + "\n" + chunk["text"]) for chunk in chunks]
    index_metadata = manifest.get("index") or {}
    lexical = {
        "tokens": chunk_tokens,
        "k1": index_metadata.get("bm25_k1", 1.5),
        "b": index_metadata.get("bm25_b", 0.75),
    }
else:
    if sha256_file(lexical_path) != lexical_artifact["sha256"]:
        raise ValueError("lexical index ไม่ตรงกับ manifest")
    lexical = json.loads(lexical_path.read_text(encoding="utf-8"))
    if lexical["build_id"] != manifest["build_id"] or lexical["chunk_ids"] != [c["chunk_id"] for c in chunks]:
        raise ValueError("BM25 กับ dense index ใช้ chunks คนละชุด")
    for name in ("pythainlp", "rank-bm25"):
        if version(name) != manifest["packages"][name]:
            raise ValueError(f"รุ่น {name} ต่างจากตอนสร้าง lexical index")
documents_by_key = {d["recipe_key"]: d for d in documents}
chunks_by_id = {c["chunk_id"]: c for c in chunks}

# Dense encoder and vector storage

def load_embedding_model():
    check_neural_index()
    return BGEEncoder(BGE_CACHE, local_only=True)

embedding_model = None

def encode_query(question):
    global embedding_model
    text = question.strip()
    if not text:
        raise ValueError("กรุณาระบุคำถาม")
    with _MODEL_LOCK:
        if embedding_model is None:
            embedding_model = load_embedding_model()
    return embedding_model.encode([text])[0].tolist()

bm25 = BM25Okapi(lexical["tokens"], k1=lexical["k1"], b=lexical["b"])
collection_name = (manifest["index"] or {}).get("collection_name")
qdrant = None

def get_qdrant():
    """Open the configured vector store once per process."""
    global qdrant
    if qdrant is None:
        qdrant = qdrant_index.connect(
            manifest["index"], BGE_SPEC["dimension"], len(chunks)
        )
    return qdrant


@lru_cache(maxsize=1)
def check_neural_index():
    if prepared_only:
        raise RuntimeError("โหมด neural ต้องสร้างดัชนีด้วย Notebook 02 ก่อน")
    for name in ("torch", "onnxruntime", "transformers", "huggingface-hub", "numpy", "qdrant-client"):
        if version(name) != manifest["packages"][name]:
            raise ValueError(f"รุ่น {name} ต่างจากตอนสร้าง dense index")

# Candidate depth and ranking settings

FETCH_K = int(os.getenv("RETRIEVAL_FETCH_K", "40"))
RERANK_K = int(os.getenv("RETRIEVAL_RERANK_K", "20"))
TOP_K = 5
REFILL_LIMIT = 6
MIN_SUPPORTED = 8
FIELD_REFILL_LIMIT = int(os.getenv("RETRIEVAL_FIELD_REFILL_LIMIT", "4"))
FIELD_REFILL_TARGET = int(os.getenv("RETRIEVAL_FIELD_REFILL_TARGET", "6"))
EVIDENCE_RRF_WEIGHT = 0.0025
EVIDENCE_RERANK_WEIGHT = float(os.getenv("RETRIEVAL_EVIDENCE_RERANK_WEIGHT", "0.5"))
CHUNK_POOL = min(200, len(chunks))
RRF_K = 60
RERANKER_NAME = os.getenv("RETRIEVAL_RERANKER", "gte").strip().lower()
if RERANKER_NAME not in {"gte", "qwen", "bge"}:
    raise ValueError("RETRIEVAL_RERANKER ต้องเป็น gte, qwen หรือ bge")
SEARCH_METHOD = "anchored_constraint_filtered"
RERANKER_MODEL_ID = GTE_ID
RERANKER_REVISION = GTE_REVISION
RERANKER_CODE_REVISION = GTE_CODE_REVISION
RERANKER_WEIGHTS_SHA256 = GTE_WEIGHTS_SHA256
QWEN_TASK = ("Find Thai recipe documents that satisfy the user's requested dish, "
             "main ingredients, cooking method and explicit constraints.")
if RERANKER_NAME == "qwen":
    RERANKER_MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
    RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    RERANKER_CODE_REVISION = None
    RERANKER_WEIGHTS_SHA256 = "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"
elif RERANKER_NAME == "bge":
    RERANKER_MODEL_ID = recall.MODEL_ID
    RERANKER_REVISION = recall.REVISION
    RERANKER_CODE_REVISION = None
    RERANKER_WEIGHTS_SHA256 = recall.WEIGHTS_SHA256
RERANKER_MAX_LENGTH = 512
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "8"))
RANKING_POLICY = os.getenv("RETRIEVAL_RANKING_POLICY", recall.POLICY).strip()
if RANKING_POLICY not in {"gte_evidence_blend_tiebreak_v2", "constraint_tier_first_v1", verifier.POLICY, recall.POLICY}:
    raise ValueError(f"RETRIEVAL_RANKING_POLICY ไม่รองรับค่า {RANKING_POLICY!r}")
# BGE recall fusion is a second-stage retriever and can follow either GTE or Qwen.

USES_VERIFIER = RANKING_POLICY in {verifier.POLICY, recall.POLICY}
USE_RESERVE = (USES_VERIFIER and FIELD_REFILL_LIMIT > 0 and RERANK_K == 20
               and os.getenv("RETRIEVAL_RECALL_RESERVE", "1") == "1")
CANDIDATE_PRIOR_WEIGHT = float(os.getenv("RETRIEVAL_CANDIDATE_PRIOR", "0.25"))
RERANKER_PASSAGE_MODE = os.getenv("RETRIEVAL_PASSAGE_MODE", "full")
TITLE_ALIAS_SEARCH = os.getenv("RETRIEVAL_TITLE_ALIASES", "1").strip() == "1"
_category = ContextVar("recipe_category", default=None)
_meal_type = ContextVar("recipe_meal_type", default=None)
_time_budget = ContextVar("recipe_time_budget", default=None)
_candidate_limits = ContextVar("recipe_candidate_limits", default=None)
_search_mode_override = ContextVar("recipe_search_mode_override", default=None)
_body_weight_override = ContextVar("recipe_body_weight_override", default=None)
_lexical_fusion_override = ContextVar("recipe_lexical_fusion_override", default=None)
_local_index_override = ContextVar("recipe_local_index_override", default=None)
_lexical_channel = ContextVar("recipe_lexical_channel", default="standard")
_search_was_called = ContextVar("recipe_search_was_called", default=False)
_anchored_search_lock = RLock()
UNRESOLVED_INGREDIENT_PAIR = re.compile(r"(?:มี|ใช้|ใส่)\s*[^.!?。；;]{1,50}?(?:กับ|และ|[,，])[^.!?。；;]{1,50}")
RECIPE_DOMAIN_REQUEST = re.compile(r"เมนู|อาหาร|กับข้าว|สูตร|มื้อ|กิน|ทาน|รับประทาน")
MEAL_TYPE_FILTER = None
if not TOP_K <= RERANK_K <= FETCH_K:
    raise ValueError("RETRIEVAL_RERANK_K ต้องอยู่ระหว่าง TOP_K และ FETCH_K")
if not 1 <= FIELD_REFILL_TARGET <= FETCH_K:
    raise ValueError("RETRIEVAL_FIELD_REFILL_TARGET ต้องอยู่ระหว่าง 1 ถึง FETCH_K")
if not 0 <= FIELD_REFILL_LIMIT <= RERANK_K:
    raise ValueError("RETRIEVAL_FIELD_REFILL_LIMIT ต้องอยู่ระหว่าง 0 ถึง RERANK_K")
if not 0 <= EVIDENCE_RERANK_WEIGHT <= 1:
    raise ValueError("RETRIEVAL_EVIDENCE_RERANK_WEIGHT ต้องอยู่ระหว่าง 0 ถึง 1")
if not 0 <= CANDIDATE_PRIOR_WEIGHT <= 1:
    raise ValueError("RETRIEVAL_CANDIDATE_PRIOR ต้องอยู่ระหว่าง 0 ถึง 1")
if RERANKER_PASSAGE_MODE not in {"full", "evidence"}:
    raise ValueError("RETRIEVAL_PASSAGE_MODE ต้องเป็น full หรือ evidence")
if RERANKER_BATCH_SIZE < 1:
    raise ValueError("RERANKER_BATCH_SIZE ต้องเป็นจำนวนเต็มบวก")

def current_retrieval_config():
    return {
        "method": SEARCH_METHOD,
        "retrieval_mode": "lexical",
        "index_backend": "memory",
        "bm25f_index": "data/indexes/recipe_bm25f.json.gz",
        "fetch_k": LATEST_FETCH_K,
        "rerank_k": LATEST_RERANK_K,
        "top_k": TOP_K,
        "fusion_channels": list(LATEST_FUSION_CHANNELS),
        "fusion_head": LATEST_FUSION_HEAD,
        "fusion_persistence": LATEST_PERSIST,
        "broad_channel_weight": LATEST_BROAD_WEIGHT,
        "anchor_weight": LATEST_ANCHOR_WEIGHT,
        "anchor_policy": LATEST_ANCHOR_POLICY,
        "tail_mode": LATEST_TAIL_MODE,
        "constraints_sha256": sha256_file(constraints.__file__),
        "chat_preferences_sha256": sha256_file(preferences.__file__),
        "category_filter": _category.get(),
        "meal_type_filter": MEAL_TYPE_FILTER,
    }

def accepts(document):
    meal_type = document.get("meal_type") or constraints.BOOK_MEAL_TYPES.get(document.get("source_section"))
    return ((_category.get() is None or document["category"] == _category.get())
            and (_meal_type.get() is None or meal_type == _meal_type.get())
            and (MEAL_TYPE_FILTER is None or document["meal_type"] == MEAL_TYPE_FILTER)
            and (_time_budget.get() is None or conversation.fits_time(document["body"], _time_budget.get())))


def fetch_limit():
    limits = _candidate_limits.get()
    return limits[0] if limits else FETCH_K


def rerank_limit():
    limits = _candidate_limits.get()
    return limits[1] if limits else RERANK_K

def collapse_chunks(hits, limit=None):
    # hits เรียงคะแนนแล้ว เก็บ chunk แรก/ดีที่สุดต่อ recipe_key เหมือน hybrid baseline
    seen, recipes = set(), []
    for hit in hits:
        document = documents_by_key[hit["recipe_key"]]
        if hit["recipe_key"] not in seen and accepts(document):
            seen.add(hit["recipe_key"])
            recipes.append(hit)
    return recipes[:FETCH_K if limit is None else limit]

def search_bm25(question, *, limit=None):
    tokens = lexical_tokens(question)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    order = sorted((i for i, chunk in enumerate(chunks) if accepts(documents_by_key[chunk["recipe_key"]])),
                   key=lambda i: (-float(scores[i]), chunks[i]["chunk_id"]))[:CHUNK_POOL]
    hits = [{"recipe_key": chunks[i]["recipe_key"], "score": float(scores[i]), "chunk_id": chunks[i]["chunk_id"]}
            for i in order if scores[i] > 0]
    return collapse_chunks(hits, limit)

document_vectors = None

def load_document_vectors():
    artifact = manifest["artifacts"]["vectors"]
    path = WORK / artifact["file"]
    if sha256_file(path) != artifact["sha256"]:
        raise ValueError("ไฟล์ document vectors ไม่ตรงกับ manifest")
    vecs = np.load(path)
    if vecs.shape != (len(chunks), BGE_SPEC["dimension"]):
        raise ValueError("ขนาด document vectors ไม่ตรงกับ chunks")
    if not np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-5):
        raise ValueError("document vectors ต้อง normalized เพื่อคำนวณ cosine")
    return vecs

def dense_backend():
    backend = os.getenv("RETRIEVAL_DENSE_BACKEND", "local").strip().lower()
    if backend not in {"local", "qdrant"}:
        raise ValueError("RETRIEVAL_DENSE_BACKEND ต้องเป็น local หรือ qdrant")
    return backend


def search_dense(query_vector, *, local=False, limit=None):
    global document_vectors
    if local:
        if document_vectors is None:
            document_vectors = load_document_vectors()
        vector = np.asarray(query_vector, dtype=np.float32)
        length = float(np.linalg.norm(vector))
        if vector.shape != (BGE_SPEC["dimension"],) or not math.isfinite(length) or length == 0:
            raise ValueError("query vector ไม่ถูกต้อง")
        scores = document_vectors @ (vector / length)
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), chunks[i]["chunk_id"]))[:CHUNK_POOL]
        hits = [{"recipe_key": chunks[i]["recipe_key"], "chunk_id": chunks[i]["chunk_id"],
                 "score": float(scores[i])} for i in order]
    else:
        if not collection_name:
            raise RuntimeError("manifest ยังไม่ระบุ Qdrant collection")
        points = get_qdrant().query_points(collection_name=collection_name, query=query_vector,
                                           limit=CHUNK_POOL, with_payload=False, with_vectors=False).points
        hits = []
        for point in points:
            chunk_id = str(point.id)
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                raise ValueError("Qdrant คืน chunk ID ที่ไม่มีใน local chunks")
            hits.append({"recipe_key": chunk["recipe_key"], "score": float(point.score), "chunk_id": chunk_id})
        hits.sort(key=lambda row: (-row["score"], row["chunk_id"]))
    return collapse_chunks(hits, limit)

def fuse_rankings(dense, lexical, *, limit=None):
    # ใช้ RRF ระดับสูตรและน้ำหนักเท่ากันตาม hybrid baseline เดิม
    scores, evidence = defaultdict(float), {}
    for ranking in (dense, lexical):
        for rank, row in enumerate(ranking, 1):
            key = row["recipe_key"]
            scores[key] += 1.0 / (RRF_K + rank)
            evidence.setdefault(key, row["chunk_id"])
    ordered = sorted(scores, key=lambda key: (-scores[key], key))[:FETCH_K if limit is None else limit]
    return [{"recipe_key": key, "score": scores[key], "candidate_rrf_score": scores[key],
             "chunk_id": evidence[key], "candidate_rank": rank}
            for rank, key in enumerate(ordered, 1)]


evidence_by_key = {key: constraints.recipe_evidence(doc) for key, doc in documents_by_key.items()}
title_by_key = {key: constraints.normalize(doc["title"]) for key, doc in documents_by_key.items()}
normalized_title_by_key = {key: constraints.normalize_title(doc["title"])
                            for key, doc in documents_by_key.items()}
keys_by_title = defaultdict(list)
for key, title in normalized_title_by_key.items():
    keys_by_title[title].append(key)


def recipe_sections(document):
    body = document["body"]
    if document.get("category") == "MenuFusion":
        ingredients = constraints.BOOK_INGREDIENTS.search(body)
        method = constraints.BOOK_METHOD.search(body, ingredients.end()) if ingredients else None
        if ingredients and method:
            footer = constraints.BOOK_FOOTER.search(body, method.end())
            return (body[ingredients.end():method.start()],
                    body[method.end():footer.start() if footer else None])

    ingredients, methods = [], []
    headings = list(constraints.HEADING.finditer(body))
    for index, heading in enumerate(headings):
        label = heading[1].strip()
        stop = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        if label.startswith(("ส่วนผสม", "วัตถุดิบ", "เครื่องปรุง")):
            ingredients.append(body[heading.end():stop])
        elif label.startswith(("การเตรียม", "วิธีปรุง", "วิธีทำ", "ขั้นตอน")):
            methods.append(body[heading.end():stop])
    return "\n".join(ingredients), "\n".join(methods)


def has_field_match(intent, evidence, request=None):
    available_only = bool(request and verifier.is_available_ingredient_request(intent, request))
    ingredient_match = (intent.ingredients <= evidence.ingredient_support
                        or available_only and bool(request.available_ingredients
                                                   & evidence.ingredient_support))
    basic_match = (not evidence.violations(verifier.effective_exclusions(intent, request))
                   and ingredient_match
                   and (not intent.kinds or bool(intent.kinds & evidence.kinds))
                   and (not intent.methods or bool(intent.methods & evidence.methods)
                        or (intent.methods == {"ต้ม"} and "ซุป" in intent.kinds & evidence.kinds)))
    return basic_match and (not request or not verifier.explicit_support_mismatches(request, evidence))


sections_by_key = {key: recipe_sections(doc) for key, doc in documents_by_key.items()}

field_keys = tuple(documents_by_key)
title_normalizer = constraints.normalize_title if TITLE_ALIAS_SEARCH else constraints.normalize
title_bm25 = BM25Okapi([lexical_tokens(title_normalizer(documents_by_key[k]["title"])) for k in field_keys])
ingredient_bm25 = BM25Okapi([lexical_tokens(sections_by_key[k][0]) for k in field_keys])
title_char_bm25 = ingredient_char_bm25 = body_char_bm25 = None
_CHAR_INDEX_LOCK = Lock()

def ensure_character_indexes():
    """Build experimental character indexes only when that fusion is selected."""
    global title_char_bm25, ingredient_char_bm25, body_char_bm25
    if title_char_bm25 is not None:
        return
    with _CHAR_INDEX_LOCK:
        if title_char_bm25 is None:
            title_char_bm25 = BM25Okapi([
                character_ngrams(lexical_tokens(title_normalizer(documents_by_key[k]["title"])))
                for k in field_keys
            ])
            ingredient_char_bm25 = BM25Okapi([
                character_ngrams(lexical_tokens(sections_by_key[k][0])) for k in field_keys
            ])
            body_char_bm25 = BM25Okapi([character_ngrams(lexical_tokens(chunk["text"])) for chunk in chunks])


def search_mode():
    """Auto mode never downloads weights to serve a search request."""
    mode = (_search_mode_override.get() or os.getenv("RETRIEVAL_MODE", "auto")).strip().lower()
    if mode in {"lexical", "neural"}:
        return mode
    if mode != "auto":
        raise ValueError("RETRIEVAL_MODE ต้องเป็น auto, lexical หรือ neural")
    if prepared_only:
        return "lexical"
    required = [(BGE_WEIGHTS_REPO, BGE_REVISION, BGE_WEIGHTS_FILE)]
    if RERANKER_NAME != "bge":
        required.append((RERANKER_MODEL_ID, RERANKER_REVISION, "model.safetensors"))
    if RERANKER_NAME == "bge" or RANKING_POLICY == recall.POLICY:
        required.append((recall.MODEL_ID, recall.REVISION, "onnx/model_quantized.onnx"))
    for repo, revision, name in required:
        snapshot = BGE_CACHE / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        if not (snapshot / name).is_file():
            return "lexical"
    try:
        check_neural_index()
    except (PackageNotFoundError, ValueError):
        return "lexical"
    return "neural"


# Lexical retrieval: term scores, field fusion, then evidence reranking

def bm25_field_scores(tokens):
    """Read the same BM25 fields from memory or SQLite postings."""
    backend = (_local_index_override.get() or os.getenv("RETRIEVAL_LOCAL_INDEX", "memory")).strip().lower()
    if backend == "memory":
        return [index.get_scores(tokens) for index in (title_bm25, ingredient_bm25, bm25)]
    if backend == "sqlite":
        from ..storage import sqlite_postings

        return sqlite_postings.scores(sys.modules[__name__], tokens)
    raise ValueError("RETRIEVAL_LOCAL_INDEX ต้องเป็น memory หรือ sqlite")


def lexical_field_scores(tokens, required_ingredients):
    """Combine field scores at recipe level before applying recipe constraints."""
    fusion = (_lexical_fusion_override.get() or os.getenv("RETRIEVAL_LEXICAL_FUSION", "weighted_sum")).strip().lower()
    title_scores, ingredient_scores, chunk_scores = bm25_field_scores(tokens)
    if fusion == "weighted_sum":
        return lexical_scoring.weighted_sum(
            field_keys, chunks, title_scores, ingredient_scores, chunk_scores,
            lexical_scoring.body_weight(_body_weight_override.get() or os.getenv("RETRIEVAL_EXPERIMENT_BODY_WEIGHT", "1"),
                                        len(required_ingredients)),
        )
    if fusion not in {"weighted_rrf", "weighted_rrf_char"}:
        raise ValueError("RETRIEVAL_LEXICAL_FUSION ต้องเป็น weighted_sum, weighted_rrf หรือ weighted_rrf_char")

    def body_scores_by_recipe(scores):
        best = lexical_scoring.best_chunk_scores(chunks, scores.clip(min=0))
        return [best[key] for key in field_keys]

    channels = [
        (2.0, title_scores),
        (1.0, ingredient_scores),
        (1.0, body_scores_by_recipe(chunk_scores)),
    ]
    if fusion == "weighted_rrf_char":
        ensure_character_indexes()
        char_terms = character_ngrams(tokens)
        if char_terms:
            channels.extend([
                (0.5, title_char_bm25.get_scores(char_terms)),
                (0.5, ingredient_char_bm25.get_scores(char_terms)),
                (0.5, body_scores_by_recipe(body_char_bm25.get_scores(char_terms))),
            ])
    return lexical_scoring.weighted_rrf(field_keys, channels, RRF_K)


def _search_standard_evidence(question):
    """Score the ordinary lexical fields and verify recipe evidence."""
    intent = constraints.interpret(question)
    profile = verifier.request_profile(question, intent)
    excluded = verifier.effective_exclusions(intent, profile)
    tokens = query_terms(title_normalizer(intent.lexical_query))
    if not tokens:
        return []
    lexical_scores = lexical_field_scores(tokens, profile.required_ingredients)
    return rank_lexical_candidates(question, intent, profile, excluded, tokens, lexical_scores)


def search_local_evidence(question):
    """Dispatch the active lexical channel and mark that search was reached."""
    _search_was_called.set(True)
    channel = _lexical_channel.get()
    if channel == "bm25f":
        return search_bm25f(question)
    if channel == "bm25f_rrf":
        return search_bm25f_rrf(question)
    return _search_standard_evidence(question)


def _source_sha256(path):
    path = Path(path)
    if path.suffix != ".ipynb":
        return sha256_file(path)
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for cell in notebook["cells"]:
        metadata = {key: value for key, value in cell.get("metadata", {}).items() if key != "execution"}
        item = {"cell_type": cell["cell_type"], "metadata": metadata, "source": cell.get("source", [])}
        for key in ("id", "attachments"):
            if key in cell:
                item[key] = cell[key]
        cells.append(item)
    stable = {"nbformat": notebook["nbformat"], "nbformat_minor": notebook["nbformat_minor"],
              "metadata": notebook.get("metadata", {}), "cells": cells}
    raw = json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def load_bm25f_index():
    """Load the notebook-built field index and reject stale corpus or code."""
    path = ROOT / "data" / "indexes" / "recipe_bm25f.json.gz"
    if not path.is_file():
        raise RuntimeError("ไม่พบ BM25F index ให้รัน Notebook 02_build_indexes.ipynb ก่อน")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    expected = {
        "build_id": manifest["build_id"],
        "documents_sha256": manifest["artifacts"]["documents"]["sha256"],
        "chunks_sha256": manifest["artifacts"]["chunks"]["sha256"],
        "engine_sha256": sha256_file(Path(__file__)),
        "tokenizer_sha256": sha256_file(WORK.parent / "src" / "food_rag" / "search" / "tokenization.py"),
        "builder_sha256": _source_sha256(WORK / "02_build_indexes.ipynb"),
        "pythainlp": version("pythainlp"), "rank_bm25": version("rank-bm25"),
        "weights": [2.0, 1.0, 1.0], "k1": 1.5, "b": 0.75,
    }
    if payload.get("identity") != expected or payload.get("keys") != list(field_keys):
        raise RuntimeError("BM25F index เก่ากว่า corpus หรือโค้ดปัจจุบัน ให้รัน Notebook 02_build_indexes.ipynb ใหม่")
    return tuple(payload["keys"]), payload["postings"]


def search_bm25f(question):
    """Search the indexed title, ingredient, and recipe-body fields."""
    keys, postings = load_bm25f_index()
    lexical = _search_standard_evidence(question)
    intent = constraints.interpret(question)
    if intent.pair_with or any(row.get("title_lookup") for row in lexical):
        return lexical
    profile = verifier.request_profile(question, intent)
    excluded = verifier.effective_exclusions(intent, profile)
    tokens = query_terms(title_normalizer(intent.lexical_query))
    if not tokens:
        return lexical
    scores = np.zeros(len(keys))
    for token in tokens:
        for doc_id, value in postings.get(token, ()):
            scores[doc_id] += value
    scores /= scores.max() or 1
    ranked = []
    for index, key in enumerate(keys):
        evidence = evidence_by_key[key]
        if not accepts(documents_by_key[key]) or evidence.violations(excluded):
            continue
        if profile.kind in {"ซุป", "ข้าวต้ม"} and "ของหวาน" in evidence.kinds:
            continue
        match = constraints.evidence_score(intent, evidence)
        if profile.kind not in {None, "อาหารคาว"} and profile.kind not in intent.kinds and profile.kind in evidence.kinds:
            match += 2
        if profile.region and profile.region in evidence.regions:
            match += 2
        if not scores[index] and not match:
            continue
        ranked.append({"recipe_key": key,
                       "score": float(4 * scores[index] + match),
                       "origin": "bm25f", "title_lookup": False})
    ranked.sort(key=lambda row: (-row["score"], row["recipe_key"]))
    ranked = verifier.verify_ranking(question, intent, ranked[:fetch_limit()], evidence_by_key, sections_by_key)
    return verifier.prioritize_explicit_support(
        question, intent, ranked, evidence_by_key, sections_by_key)[:rerank_limit()]


def search_bm25f_rrf(question):
    """Fuse standard lexical evidence and indexed BM25F ranks."""
    lexical = _search_standard_evidence(question)
    intent = constraints.interpret(question)
    if intent.pair_with or any(row.get("title_lookup") for row in lexical):
        return lexical
    field_ranked = search_bm25f(question)
    scores = defaultdict(float)
    for channel in (lexical, field_ranked):
        for rank, row in enumerate(channel, 1):
            scores[row["recipe_key"]] += 1 / (RRF_K + rank)
    keys = sorted(scores, key=lambda key: (-scores[key], key))[:rerank_limit()]
    return [{"recipe_key": key, "score": scores[key], "origin": "bm25f_rrf"} for key in keys]


def rank_lexical_candidates(question, intent, profile, excluded, tokens, lexical_scores):
    """Add source evidence, apply exclusions, and rerank the candidate pool."""
    ranked = []
    for i, key in enumerate(field_keys):
        evidence = evidence_by_key[key]
        if profile.kind in {"ซุป", "ข้าวต้ม"} and "ของหวาน" in evidence.kinds:
            continue
        lexical_score = lexical_scores[key]
        match = constraints.evidence_score(intent, evidence)
        if profile.kind not in {None, "อาหารคาว"} and profile.kind not in intent.kinds \
                and profile.kind in evidence.kinds:
            match += 2
        if profile.region and profile.region in evidence.regions:
            match += 2
        if intent.pair_with and evidence.serves_with(intent.pair_with):
            match += 2
        # A parsed kind/ingredient/method can be strong candidate evidence even
        # when the recipe uses a synonym with no shared BM25 token (e.g. "Indian"
        # request vs. a recipe titled with "masala").
        if not lexical_score and not match:
            continue
        if not accepts(documents_by_key[key]) or evidence.violations(excluded):
            continue
        if not (intent.ingredients or intent.kinds or intent.methods or intent.pair_with
                or (profile.explicit_kind and profile.kind != "อาหารคาว")
                or profile.qualities or profile.region or intent.excluded):
            # An incidental word in an introduction or step is insufficient evidence of a dish.
            field_terms = [t for t in tokens if any(
                t in title_bm25.doc_freqs[index] or t in ingredient_bm25.doc_freqs[index]
                for index in range(len(field_keys))
            )]
            matched = sum(t in title_bm25.doc_freqs[i] or t in ingredient_bm25.doc_freqs[i]
                          for t in field_terms)
            if not field_terms or matched * 2 < len(field_terms):
                continue
        title = normalized_title_by_key[key]
        anchor = bool(intent.exact_title and title.startswith(intent.exact_title))
        ranked.append({"recipe_key": key, "score": float(lexical_score + match),
                       "origin": "lexical_evidence", "title_lookup": anchor,
                       "paired_serving": bool(intent.pair_with and evidence.serves_with(intent.pair_with))})
    # For an accompaniment request, the named food is the thing served with the
    # dish. Prefer explicit serving evidence before incidental token overlap.
    ranked.sort(key=lambda r: (not r["title_lookup"],
                               bool(intent.pair_with) and not r["paired_serving"],
                               -r["score"], r["recipe_key"]))
    ranked = verifier.verify_ranking(question, intent, ranked[:fetch_limit()], evidence_by_key, sections_by_key)
    return verifier.prioritize_explicit_support(question, intent, ranked, evidence_by_key, sections_by_key)[:rerank_limit()]


def find_field_candidates(question, intent, seen, limit):
    tokens = list(dict.fromkeys(lexical_tokens(title_normalizer(intent.lexical_query))))
    title_scores = title_bm25.get_scores(tokens).clip(min=0) if tokens else np.zeros(len(field_keys))
    ingredient_scores = ingredient_bm25.get_scores(tokens).clip(min=0) if tokens else np.zeros(len(field_keys))
    # Normalize per field so a longer ingredient list cannot dominate title matches.
    if title_scores.max() > 0:
        title_scores /= title_scores.max()
    if ingredient_scores.max() > 0:
        ingredient_scores /= ingredient_scores.max()
    scores = title_scores + ingredient_scores
    request = verifier.request_profile(question, intent) if USES_VERIFIER else None
    eligible = []
    for key, lexical_score in zip(field_keys, scores, strict=True):
        evidence = evidence_by_key[key]
        if (key in seen or not accepts(documents_by_key[key])
                or not has_field_match(intent, evidence, request)
                or evidence.violations(verifier.effective_exclusions(intent, request))):
            continue
        signals = verifier.candidate_signals(request, evidence, sections_by_key[key]) if request else {}
        if (request and request.kind == "ซุป" and "หมู" in request.excluded_ingredients
                and "ซุปน้ำใส" in intent.kinds and "มีหลักฐานซุปน้ำใส" not in signals):
            continue
        # Keep exact structured support in play even when BM25 has no shared
        # surface token (for example, an Indian cuisine request vs. "Sindhi").
        structural_score = 0.2 * constraints.evidence_score(intent, evidence)
        if request and request.region and request.region in evidence.regions:
            structural_score += 1.0
        if request and (request.qualities or request.kind == "ซุป"):
            structural_score += 0.5 * len(request.qualities & signals.keys())
            if "ใช้น้ำซุปผักตรงข้อไม่เอาหมู" in signals:
                structural_score += 1.5
        coverage, primary_coverage = (
            verifier.available_ingredient_coverage(request, evidence)
            if request and verifier.is_available_ingredient_request(intent, request) else (0, 0)
        )
        eligible.append((coverage, primary_coverage,
                         float(lexical_score) + structural_score, key))
    # Prefer recipes that use more of what the user has, then recipes where
    # those ingredients define the dish; use lexical evidence to break ties.
    eligible.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    return [key for _, _, _, key in eligible[:limit]]


def find_quality_candidates(question, intent, seen, limit):
    """Retrieve recipes with source evidence for requested serving qualities."""
    if not USES_VERIFIER or limit <= 0:
        return []
    request = verifier.request_profile(question, intent)
    if not request.qualities:
        return []
    matches = []
    for key, document in documents_by_key.items():
        if key in seen or not accepts(document):
            continue
        evidence = evidence_by_key[key]
        if evidence.violations(verifier.effective_exclusions(intent, request)) or not has_field_match(intent, evidence, request):
            continue
        signals = verifier.candidate_signals(request, evidence, sections_by_key[key])
        supported = request.qualities & signals.keys()
        if not supported:
            continue
        matches.append((len(supported) == len(request.qualities), len(supported),
                        sum(signals[item] for item in supported),
                        constraints.evidence_score(intent, evidence), key))
    matches.sort(key=lambda row: (not row[0], -row[1], -row[2], -row[3], row[4]))
    return [row[4] for row in matches[:limit]]


def find_candidates(question, query_vector, *, local):
    intent = constraints.interpret(question)
    title_anchor_keys = set()
    normalized_query_title = constraints.normalize_title(intent.exact_title or "")
    if TITLE_ALIAS_SEARCH and len(normalized_query_title.replace(" ", "")) >= 4:
        title_anchor_keys = {key for key, title in normalized_title_by_key.items()
                             if title == normalized_query_title or title.startswith(normalized_query_title)}
    title_anchor_keys = {key for key in title_anchor_keys if accepts(documents_by_key[key])}
    title_lookup = bool(title_anchor_keys)
    weight = 0.0 if title_lookup else EVIDENCE_RRF_WEIGHT
    fetch = max(FETCH_K, reserve.FETCH_DEPTH) if USE_RESERVE else FETCH_K
    dense = search_dense(query_vector, local=local, limit=fetch)
    lexical = search_bm25(question, limit=fetch)
    wide = fuse_rankings(dense[:FETCH_K], lexical[:FETCH_K])
    wider = fuse_rankings(dense, lexical, limit=fetch) if USE_RESERVE else []
    trace, eligible = [], []

    request = verifier.request_profile(question, intent) if USES_VERIFIER else None

    def supported(key, paired_serving):
        if intent.pair_with:
            return paired_serving
        evidence = evidence_by_key[key]
        if evidence.violations(verifier.effective_exclusions(intent, request)):
            return False
        if request and verifier.explicit_support_mismatches(request, evidence):
            return False
        if constraints.eligible_for_refill(intent, evidence):
            return True
        if request and request.qualities and has_field_match(intent, evidence):
            signals = verifier.candidate_signals(request, evidence, sections_by_key[key])
            return bool(request.qualities & signals.keys())
        return False

    def candidate_evidence(key):
        evidence = evidence_by_key[key]
        violations = evidence.violations(verifier.effective_exclusions(intent, request))
        paired_serving = evidence.serves_with(intent.pair_with)
        match = constraints.evidence_score(intent, evidence)
        anchored = key in title_anchor_keys
        tier = constraints.positive_match_tier(intent, evidence)
        return violations, paired_serving, match, anchored, tier

    for row in wide:
        key = row["recipe_key"]
        violations, paired_serving, match, anchored, tier = candidate_evidence(key)
        trace.append({"recipe_key": key, "origin": "hybrid", "wide_rank": row["candidate_rank"],
                      "conflicts": "|".join(sorted(violations)), "evidence_score": match,
                      "constraint_tier": tier,
                      "supported": not violations and supported(key, paired_serving),
                      "paired_serving": paired_serving})
        if not violations:
            eligible.append({**row, "origin": "hybrid", "evidence_score": match, "constraint_tier": tier,
                             "exact_title": anchored, "title_lookup": title_lookup,
                             "paired_serving": paired_serving})
    eligible.sort(key=lambda row: (not row["exact_title"], not row["paired_serving"],
                                   -(row["candidate_rrf_score"] + weight * row["evidence_score"]),
                                   row["candidate_rank"]))
    seeds = eligible[:RERANK_K]
    support = sum(supported(row["recipe_key"], row["paired_serving"]) for row in seeds)
    refill_limit = min(REFILL_LIMIT, max(0, MIN_SUPPORTED - support))
    if not (intent.pair_with or intent.kinds or intent.methods or len(intent.ingredients) >= 2 or intent.exact_title
            or request and (request.explicit_kind or request.region or len(request.required_ingredients) >= 2)):
        refill_limit = 0
    added = []
    if refill_limit:
        seen = {row["recipe_key"] for row in wide}
        refill = []
        for key, doc in documents_by_key.items():
            if key in seen or not accepts(doc):
                continue
            violations, paired_serving, match, anchored, tier = candidate_evidence(key)
            if (violations or request and verifier.explicit_support_mismatches(request, evidence_by_key[key])
                    or not (anchored or supported(key, paired_serving))):
                continue
            refill.append((key, anchored, paired_serving, match, tier))
        if refill:
            lexical_scores = bm25.get_scores(lexical_tokens(constraints.normalize_title(intent.lexical_query)))
            per_recipe = defaultdict(float)
            for chunk, score in zip(chunks, lexical_scores):
                key = chunk["recipe_key"]
                per_recipe[key] = max(per_recipe[key], float(score))
            refill.sort(key=lambda row: (not row[1], not row[2], -weight * row[3], -per_recipe[row[0]], row[0]))
            for key, anchored, paired_serving, match, tier in refill[:refill_limit]:
                added.append({"recipe_key": key, "candidate_rrf_score": 0.0, "origin": "refill",
                              "evidence_score": match, "constraint_tier": tier, "exact_title": anchored,
                              "title_lookup": title_lookup, "paired_serving": paired_serving})
                trace.append({"recipe_key": key, "origin": "refill", "wide_rank": None, "conflicts": "",
                              "evidence_score": match, "constraint_tier": tier, "supported": True,
                              "paired_serving": paired_serving})
    shortlist = eligible[:RERANK_K - len(added)] + added
    # Preserve the regular refill and displace only candidates without full field support.
    field_matches = []
    if (FIELD_REFILL_LIMIT and not title_lookup and not intent.pair_with
            and (intent.ingredients or intent.kinds or intent.methods
                 or request and (request.explicit_kind or request.region
                                or len(request.required_ingredients) >= 2))):
        request = verifier.request_profile(question, intent) if USES_VERIFIER else None
        def fully_supported(row):
            evidence = evidence_by_key[row["recipe_key"]]
            if not has_field_match(intent, evidence, request):
                return False
            if not request:
                return True
            if (verifier.is_available_ingredient_request(intent, request)
                    and not request.available_ingredients <= evidence.ingredient_support):
                return False
            signals = verifier.candidate_signals(request, evidence, sections_by_key[row["recipe_key"]])
            if request.kind == "ซุป" and "หมู" in request.excluded_ingredients:
                return "ใช้น้ำซุปผักตรงข้อไม่เอาหมู" in signals
            if not request.qualities:
                return True
            return request.qualities <= signals.keys()

        strong_support = [fully_supported(row) for row in shortlist]
        replaceable = [i for i in reversed(range(len(shortlist))) if not strong_support[i]]
        vacancies = RERANK_K - len(shortlist)
        limit = min(FIELD_REFILL_LIMIT, max(0, FIELD_REFILL_TARGET - sum(strong_support)),
                    vacancies + len(replaceable))
        if limit:
            seen = {row["recipe_key"] for row in shortlist}
            field_matches = find_quality_candidates(question, intent, seen, limit)
            remaining = limit - len(field_matches)
            if remaining:
                field_matches.extend(find_field_candidates(question, intent, seen | set(field_matches), remaining))
            displaced = set(replaceable[:max(0, len(field_matches) - vacancies)])
            shortlist = [row for i, row in enumerate(shortlist) if i not in displaced]
            existing = {row["recipe_key"]: row for row in eligible}
            for key in field_matches:
                match = constraints.evidence_score(intent, evidence_by_key[key])
                tier = constraints.positive_match_tier(intent, evidence_by_key[key])
                shortlist.append({**existing.get(key, {"recipe_key": key, "candidate_rrf_score": 0.0}),
                                  "origin": "field_refill", "evidence_score": match,
                                  "constraint_tier": tier, "exact_title": False,
                                  "title_lookup": False, "paired_serving": False})
                if key not in existing:
                    trace.append({"recipe_key": key, "origin": "field_refill", "wide_rank": None,
                                  "conflicts": "", "evidence_score": match, "constraint_tier": tier,
                                  "supported": True, "paired_serving": False})
    selected = {row["recipe_key"] for row in shortlist}
    promoted = set(field_matches)
    for row in trace:
        row["selected_for_rerank"] = row["recipe_key"] in selected
        row["selected_by_field"] = row["recipe_key"] in promoted
    shortlist = [{**row, "candidate_rank": rank} for rank, row in enumerate(shortlist, 1)]
    return shortlist, trace, wider

reranker_device = None
reranker_dtype = None
_MODEL_LOCK = Lock()


# Neural reranking: pack passages and score candidate pairs

@lru_cache(maxsize=1)
def _load_reranker():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    global bge_primary_reranker, reranker_tokenizer, reranker_device, reranker_dtype, reranker
    global qwen_prefix, qwen_suffix, qwen_yes, qwen_no
    reranker_cache = BGE_CACHE.expanduser().resolve()
    bge_primary_reranker = None
    if RERANKER_NAME == "bge":
        # Reuse the pinned local ONNX BGE reranker as the single cross-encoder stage.
        bge_primary_reranker = recall.BGEReranker(reranker_cache)
        reranker_tokenizer = bge_primary_reranker.tokenizer
        reranker_device, reranker_dtype, reranker = "cpu", "onnxruntime", None
    else:
        weights_path = hf_hub_download(RERANKER_MODEL_ID, "model.safetensors", revision=RERANKER_REVISION,
                                      cache_dir=reranker_cache, local_files_only=True, token=False)
        if sha256_file(weights_path) != RERANKER_WEIGHTS_SHA256:
            raise RuntimeError("checksum ของ weights ไม่ตรงกับโมเดลที่ล็อกไว้")
        # Resolve model files from the checksum-verified revision without Hub metadata requests.
        reranker_snapshot = Path(weights_path).parent.resolve()
        reranker_device = ("mps" if torch.backends.mps.is_available() else
                           "cuda" if torch.cuda.is_available() else "cpu")
        reranker_dtype = torch.float16 if reranker_device in {"mps", "cuda"} else torch.float32
        tokenizer_options = {"padding_side": "left"} if RERANKER_NAME == "qwen" else {}
        reranker_tokenizer = AutoTokenizer.from_pretrained(
            str(reranker_snapshot), cache_dir=reranker_cache, local_files_only=True,
            **tokenizer_options,
        )
        if RERANKER_NAME == "qwen":
            reranker = AutoModelForCausalLM.from_pretrained(
                str(reranker_snapshot), cache_dir=reranker_cache,
                local_files_only=True, torch_dtype=reranker_dtype,
            ).to(reranker_device).eval()
            qwen_prefix = reranker_tokenizer.encode(
                '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
                'and the Instruct provided. Note that the answer can only be "yes" or "no".'
                '<|im_end|>\n<|im_start|>user\n', add_special_tokens=False,
            )
            qwen_suffix = reranker_tokenizer.encode(
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False,
            )
            qwen_yes = reranker_tokenizer.convert_tokens_to_ids("yes")
            qwen_no = reranker_tokenizer.convert_tokens_to_ids("no")
        else:
            reranker = AutoModelForSequenceClassification.from_pretrained(
                RERANKER_MODEL_ID, revision=RERANKER_REVISION, code_revision=RERANKER_CODE_REVISION,
                cache_dir=reranker_cache, local_files_only=True, trust_remote_code=True,
                torch_dtype=reranker_dtype,
            ).to(reranker_device).eval()


def warm_reranker():
    with _MODEL_LOCK:
        _load_reranker()


def evidence_excerpt(text, budget, query_terms):
    offsets = reranker_tokenizer(text, add_special_tokens=False,
                                 return_offsets_mapping=True, verbose=False)["offset_mapping"]
    if len(offsets) <= budget:
        return text.strip()
    # Score verbatim windows, then restore their source order in the passage.
    windows = []
    for start in range(0, len(offsets), 64):
        spans = offsets[start:start + 64]
        excerpt = text[spans[0][0]:spans[-1][1]].strip()
        overlap = len(query_terms.intersection(lexical_tokens(excerpt)))
        windows.append((-overlap, start, spans))
    selected = []
    for _, start, spans in sorted(windows, key=lambda row: row[:2]):
        take = min(budget, len(spans))
        if take <= 0:
            break
        selected.append((start, text[spans[0][0]:spans[take - 1][1]].strip()))
        budget -= take + 2
    return "\n".join(excerpt for _, excerpt in sorted(selected) if excerpt)


def qwen_prompt(question, passage):
    return f"<Instruct>: {QWEN_TASK}\n<Query>: {question}\n<Document>: {passage}"


recall_reranker = None


def passage_header(document):
    return [document["title"], f"หมวด: {document['category']} / {document['meal_type'] or 'ไม่ระบุ'}"]


def full_passage(document):
    return "\n".join([*passage_header(document), document["body"]]).strip()


def reranker_passage(recipe_key, question, query_terms):
    document = documents_by_key[recipe_key]
    labels = passage_header(document)
    original = full_passage(document)
    if RERANKER_PASSAGE_MODE == "full":
        return original, False

    def pair_size(passage):
        if RERANKER_NAME == "qwen":
            ids = reranker_tokenizer(qwen_prompt(question, passage), add_special_tokens=False,
                                     verbose=False)["input_ids"]
            return len(qwen_prefix) + len(ids) + len(qwen_suffix)
        return len(reranker_tokenizer(question, passage, verbose=False)["input_ids"])

    if pair_size(original) <= RERANKER_MAX_LENGTH:
        return original, False
    ingredients, method = recipe_sections(document)
    if not ingredients.strip() or not method.strip():
        return original, False
    header = "\n".join(labels)
    budget = RERANKER_MAX_LENGTH - pair_size(f"{header}\nส่วนผสม\nวิธีปรุง") - 8
    if budget < 64:
        return original, False
    ingredient_size = len(reranker_tokenizer(ingredients, add_special_tokens=False,
                                             verbose=False)["input_ids"])
    ingredient_budget = min(ingredient_size, budget * 2 // 5)
    ingredients = evidence_excerpt(ingredients, ingredient_budget, query_terms)
    method = evidence_excerpt(method, budget - ingredient_budget, query_terms)
    packed = f"{header}\nส่วนผสม\n{ingredients}\nวิธีปรุง\n{method}"
    if pair_size(packed) > RERANKER_MAX_LENGTH:
        return original, False
    return packed, True


def score_pairs(question, batch):
    documents = [passage for passage, _ in batch]
    if RERANKER_NAME == "bge":
        return bge_primary_reranker.score(question, documents)
    if RERANKER_NAME == "qwen":
        prompts = [qwen_prompt(question, text) for text in documents]
        budget = RERANKER_MAX_LENGTH - len(qwen_prefix) - len(qwen_suffix)
        ids = reranker_tokenizer(prompts, add_special_tokens=False, truncation=True,
                                 max_length=budget)["input_ids"]
        encoded = reranker_tokenizer.pad(
            {"input_ids": [qwen_prefix + tokens + qwen_suffix for tokens in ids]},
            padding=True, return_tensors="pt",
        ).to(reranker_device)
        scores = reranker(**encoded, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
        return (scores[:, qwen_yes] - scores[:, qwen_no]).cpu().tolist()

    encoded = reranker_tokenizer(
        [question] * len(batch), documents, padding=True, truncation=True,
        max_length=RERANKER_MAX_LENGTH, return_tensors="pt",
    ).to(reranker_device)
    return reranker(**encoded).logits.flatten().float().cpu().tolist()


def rerank_candidates(question, candidates):
    import torch

    global recall_reranker
    warm_reranker()
    intent = constraints.interpret(question)
    ranked = []
    query_terms = set(lexical_tokens(question)) if RERANKER_PASSAGE_MODE == "evidence" else set()
    passages = [reranker_passage(row["recipe_key"], question, query_terms) for row in candidates]
    with torch.inference_mode():
        for start in range(0, len(candidates), RERANKER_BATCH_SIZE):
            batch = passages[start:start + RERANKER_BATCH_SIZE]
            logits = score_pairs(question, batch)
            if len(logits) != len(batch) or not all(math.isfinite(score) for score in logits):
                raise ValueError("reranker คืนค่า logit ไม่ถูกต้อง")
            for row, score, (_, packed) in zip(
                    candidates[start:start + len(batch)], logits, batch, strict=True):
                tier = constraints.positive_match_tier(intent, evidence_by_key[row["recipe_key"]])
                weight = 0.0 if row["title_lookup"] else EVIDENCE_RERANK_WEIGHT
                combined = score + weight * row["evidence_score"]
                ranked.append({**row, "constraint_tier": tier, "rerank_score": score,
                               "score": combined, "packed_passage": packed})
    if RANKING_POLICY == "constraint_tier_first_v1":
        ranked.sort(key=lambda row: (not row["exact_title"], not row["paired_serving"],
                                     -row["constraint_tier"], -row["score"],
                                     row["candidate_rank"]))
    else:
        ranked.sort(key=lambda row: (not row["exact_title"], not row["paired_serving"],
                                     -row["score"], -row["constraint_tier"],
                                     row["candidate_rank"]))
    if CANDIDATE_PRIOR_WEIGHT and not any(row["title_lookup"] or row["paired_serving"] for row in ranked):
        # Use candidate ordering as the weaker global ranking signal.
        def fusion_score(item):
            rerank_rank, row = item
            return 1 / (10 + rerank_rank) + CANDIDATE_PRIOR_WEIGHT / (10 + row["candidate_rank"])

        order = sorted(enumerate(ranked, 1), key=fusion_score, reverse=True)
        ranked = [{**row, "score": fusion_score((position, row))} for position, row in order]

    if USES_VERIFIER:
        # Preserve the complete pre-verifier order, including candidates outside the bounded head.
        ranked = [{**row, "rank_before_verifier": position}
                  for position, row in enumerate(ranked, 1)]
        ranked = verifier.verify_ranking(question, intent, ranked, evidence_by_key, sections_by_key)
    if (RANKING_POLICY == recall.POLICY and len(ranked) > TOP_K
            and not (intent.exact_title or intent.pair_with or any(row["title_lookup"] for row in ranked))):
        with _MODEL_LOCK:
            if recall_reranker is None:
                recall_reranker = recall.BGEReranker(BGE_CACHE)
        passages = [full_passage(documents_by_key[row["recipe_key"]]) for row in ranked[:recall.WINDOW]]
        ranked = [{**row, "rank_before_recall": position}
                  for position, row in enumerate(ranked, 1)]
        ranked = recall.fuse_head(ranked, recall_reranker.score(question, passages))
    if USES_VERIFIER:
        ranked = verifier.prioritize_explicit_support(question, intent, ranked, evidence_by_key, sections_by_key)
    return ranked

def apply_recall_reserve(question, ranked, trace, wider):
    core = [{**row, "rank_before_reserve": rank} for rank, row in enumerate(ranked, 1)]
    results, added = reserve.rerank_tail(
        question, core, wider, evidence_by_key, sections_by_key,
        field_candidates=find_field_candidates, quality_candidates=find_quality_candidates,
        has_field_match=has_field_match, accepts_key=lambda key: accepts(documents_by_key[key]),
        cutoff=RERANK_K,
    )
    trace_by_key = {row["recipe_key"]: row for row in trace}
    for hit in added:
        key = hit["recipe_key"]
        if key in trace_by_key:
            trace_by_key[key]["selected_by_reserve"] = True
        else:
            trace.append({
                "recipe_key": key, "origin": "recall_reserve", "wide_rank": None, "conflicts": "",
                "evidence_score": hit["evidence_score"], "constraint_tier": hit["constraint_tier"],
                "supported": True, "paired_serving": False, "selected_for_rerank": False,
                "selected_by_field": False, "selected_by_reserve": True,
            })
    return results, trace


def retrieve_with_timing(question, query_vector=None, *, local=False):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("กรุณาระบุคำถาม")
    check_neural_index()
    vector = encode_query(question) if query_vector is None else query_vector
    started = time.perf_counter()
    candidates, trace, wider = find_candidates(question, vector, local=local)
    candidate_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    results = rerank_candidates(question, candidates)
    rerank_ms = (time.perf_counter() - started) * 1000
    if USE_RESERVE:
        started = time.perf_counter()
        results, trace = apply_recall_reserve(question, results, trace, wider)
        results = reserve.promote_requested_dish(
            question, results, evidence_by_key, sections_by_key, head_size=TOP_K,
        )
        candidate_ms += (time.perf_counter() - started) * 1000
    return results, trace, candidate_ms, rerank_ms

def health_food_lookup(question, limit):
    """Select recipe types by explicit food preference, with source-based exclusions."""
    text = conversation.tidy(question)
    family = conversation.food_family(text)
    families = (family,) if family else conversation.MILD_FAMILIES
    intent = constraints.interpret(text)
    excluded = intent.excluded
    if re.search(r"ไม่ใส่|ไม่กิน|ไม่เอา|ไม่ใช้|งด|แพ้|ห้าม", text) and not excluded:
        return []
    if re.search(r"โซเดียม|โพแทสเซียม|ระดับ\s*[0-9๐-๙]|มิลลิกรัม", text):
        return []
    if "แพ้" in text:
        return []
    targets = intent.ingredients - excluded
    rows = []
    for key, doc in documents_by_key.items():
        if not accepts(doc):
            continue
        title = normalized_title_by_key[key]
        group = next((i for i, family_name in enumerate(families) if title.startswith(family_name)), None)
        if group is None or "แห้ง" in title or title.startswith("ข้าวต้มน้ำวุ้น"):
            continue
        evidence = evidence_by_key[key]
        ingredients, method = sections_by_key.get(key) or recipe_sections(doc)
        if not (ingredients.strip() and method.strip()) or evidence.violations(excluded):
            continue
        if not targets <= evidence.ingredient_support or conversation.CHILI_SEASONING.search(ingredients):
            continue
        rows.append((group, len(title), key))
    rows.sort()
    if family is None:
        # Offer one recipe from each requested type before filling with variants.
        first = {}
        for row in rows:
            first.setdefault(row[0], row)
        rows = list(first.values())
    return [row[2] for row in rows[:limit]]


def quick_recipe_lookup(question, limit):
    topic, count = conversation.lookup_topic(question)
    limit = min(limit, count) if count else limit
    exact = [key for key in keys_by_title.get(topic, ())
             if accepts(documents_by_key[key])]
    if exact:
        return "exact_title", exact[:limit]
    items = conversation.pantry_items(question)
    if len(items) >= 2:
        matches = []
        for key, doc in documents_by_key.items():
            if not accepts(doc) or not conversation.uses_items(sections_by_key[key][0], items):
                continue
            ingredients, method = sections_by_key[key]
            if not method.strip():
                continue
            evidence = evidence_by_key[key]
            named = sum(bool(re.search(constraints.INGREDIENTS.get(item, re.escape(item)), evidence.title))
                        for item in items)
            primary = sum(item in evidence.primary_ingredients for item in items)
            matches.append((-named, -primary, len(ingredients.splitlines()), key))
        return "pantry_evidence", [row[-1] for row in sorted(matches)[:limit]]
    if topic in conversation.MILD_FAMILIES:
        return "meal_type_evidence", health_food_lookup(topic, limit)
    if topic not in constraints.INGREDIENTS:
        return None
    matches = []
    for key, doc in documents_by_key.items():
        evidence = evidence_by_key[key]
        if not accepts(doc) or topic not in evidence.ingredient_support:
            continue
        if topic not in evidence.primary_ingredients and topic not in constraints.matches(
                evidence.title, {topic: constraints.INGREDIENTS[topic]}):
            continue
        ingredients, method = sections_by_key.get(key) or recipe_sections(doc)
        if not ingredients.strip() or not method.strip():
            continue
        matches.append((topic not in evidence.primary_ingredients,
                        not evidence.title.startswith(topic), len(evidence.title), key))
    if not matches:
        return None
    matches.sort()
    return "ingredient_evidence", [row[-1] for row in matches[:limit]]


def _retrieve_standard(question, query_vector=None, *, local=True, category=None, bypass_shortcuts=False):
    """Run the established recipe search path for one ranking channel."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("กรุณาระบุคำถาม")
    token = _category.set(category)
    budget = conversation.TIME_LIMIT.search(question)
    time_token = _time_budget.set(budget)
    try:
        if budget:
            question = conversation.TIME_LIMIT.sub("", question).strip() or "อาหาร"
        quick = None if bypass_shortcuts else quick_recipe_lookup(question, rerank_limit())
        if quick is not None:
            origin, keys = quick
            return [{"recipe_key": key, "score": 1 / rank, "origin": origin} for rank, key in enumerate(keys, 1)]
        if USES_VERIFIER and not bypass_shortcuts:
            catalog = documents_by_key if category is None and not budget and not MEAL_TYPE_FILTER and _meal_type.get() is None else {
                key: doc for key, doc in documents_by_key.items() if accepts(doc)
            }
            matches = focused.find_focused_recipe_matches(question, catalog, sections_by_key, evidence_by_key,
                                                         top_k=rerank_limit())
            if matches is not None:
                return matches
        if query_vector is None and search_mode() == "lexical":
            return search_local_evidence(question)
        return retrieve_with_timing(question, query_vector, local=local)[0]
    finally:
        _time_budget.reset(time_token)
        _category.reset(token)


LATEST_FUSION_HEAD = 20
LATEST_FETCH_K = 200
LATEST_RERANK_K = 100
LATEST_PERSIST = 0.75
LATEST_BROAD_WEIGHT = 0.5
LATEST_ANCHOR_WEIGHT = 0.25
LATEST_ANCHOR_POLICY = "broth_evidence_else_broad"
LATEST_TAIL_MODE = "union"
LATEST_FUSION_CHANNELS = ("shortcut_field_rrf", "adaptive_body", "bm25f", "shortcut_augmentation")


def _retrieve_channel(question, name, *, category=None):
    body_weight = "adaptive" if name in {"shortcut_field_rrf", "adaptive_body"} else "1"
    channel = "bm25f_rrf" if name == "shortcut_field_rrf" else "bm25f" if name == "bm25f" else "standard"
    previous_called = _search_was_called.set(False)
    channel_token = _lexical_channel.set(channel)
    body_token = _body_weight_override.set(body_weight)
    fusion_token = _lexical_fusion_override.set("weighted_sum")
    index_token = _local_index_override.set("memory")
    try:
        if name == "shortcut_augmentation":
            initial = _retrieve_standard(question, category=category)
            called = _search_was_called.get()
            if called and len(initial) >= LATEST_RERANK_K:
                return initial
            supplemental = _retrieve_standard(question, category=category, bypass_shortcuts=True)
            seen = {row["recipe_key"] for row in initial}
            return (initial + [row for row in supplemental if row["recipe_key"] not in seen])[:LATEST_RERANK_K]

        shortcut = _retrieve_standard(question, category=category)
        called = _search_was_called.get()
        if name != "shortcut_field_rrf" or called or (shortcut and shortcut[0].get("origin") == "exact_title"):
            return shortcut
        general = _retrieve_standard(question, category=category, bypass_shortcuts=True)
        scores = defaultdict(float)
        for channel_rows in (shortcut, general):
            for rank, row in enumerate(channel_rows, 1):
                scores[row["recipe_key"]] += 1 / (RRF_K + rank)
        keys = sorted(scores, key=lambda key: (-scores[key], key))
        rows_by_key = {row["recipe_key"]: row for row in [*general, *shortcut]}
        return [{**rows_by_key[key], "score": scores[key], "origin": "shortcut_field_rrf"}
                for key in keys[:LATEST_RERANK_K]]
    finally:
        _local_index_override.reset(index_token)
        _lexical_fusion_override.reset(fusion_token)
        _body_weight_override.reset(body_token)
        _lexical_channel.reset(channel_token)
        _search_was_called.reset(previous_called)


def _latest_profile(question, category):
    token = _category.set(category)
    try:
        intent = constraints.interpret(question)
        request = verifier.request_profile(question, intent)
        excluded = verifier.effective_exclusions(intent, request)
        direct = quick_recipe_lookup(question, LATEST_RERANK_K)
        focused_hits = None
        if not direct or direct[0] not in {"exact_title", "pantry_evidence"}:
            focused_hits = focused.find_focused_recipe_matches(
                question, documents_by_key, sections_by_key, evidence_by_key, top_k=LATEST_RERANK_K)
        preserve_order = bool(intent.pair_with or (direct and direct[0] == "exact_title"))
        return intent, request, excluded, preserve_order, direct, focused_hits
    finally:
        _category.reset(token)


def _latest_source_support(recipe_keys, intent, request):
    required = request.required_ingredients or request.available_ingredients or intent.ingredients
    scores = {}
    for key in recipe_keys:
        recipe = evidence_by_key[key]
        signals = []
        if required:
            signals.append(len(required & recipe.ingredients) / len(required))
        if intent.methods:
            signals.append(len(intent.methods & recipe.methods) / len(intent.methods))
        if request.explicit_kind and request.kind:
            signals.append(float(request.kind in recipe.kinds))
        if request.region:
            signals.append(float(request.region in recipe.regions))
        scores[key] = mean(signals) if signals else 0.0
    return scores


def _latest_fuse_head(channels, support):
    scores = defaultdict(float)
    for channel_index, channel in enumerate(channels):
        prefix = channel[:LATEST_FUSION_HEAD]
        if not prefix:
            continue
        channel_weight = LATEST_BROAD_WEIGHT if channel_index == 0 else 1.0
        discounts = [1 / math.log2(rank + 1) for rank in range(1, len(prefix) + 1)]
        channel_weight *= 1 + sum(discount * support[key]
                                  for key, discount in zip(prefix, discounts, strict=True)) / sum(discounts)
        for rank, key in enumerate(prefix, 1):
            scores[key] += LATEST_PERSIST ** (rank - 1) * channel_weight * (1 + support[key])
    return sorted(scores, key=lambda key: (-scores[key], key))[:LATEST_FUSION_HEAD]


def _latest_fuse_recipe_head(profile, rankings):
    intent, request, excluded, preserve_order = profile
    broad = rankings["shortcut_field_rrf"]
    if preserve_order:
        return broad[:LATEST_RERANK_K]
    candidate_keys = set().union(*(rankings[name] for name in LATEST_FUSION_CHANNELS))
    eligible = {key for key in candidate_keys if not evidence_by_key[key].violations(excluded)}
    channels = [[key for key in rankings[name] if key in eligible]
                for name in ("shortcut_field_rrf", "adaptive_body", "bm25f")]
    support = _latest_source_support(set().union(*(channel[:LATEST_FUSION_HEAD] for channel in channels)),
                                     intent, request)
    head = _latest_fuse_head(channels, support)
    augmented = [key for key in rankings["shortcut_augmentation"] if key in eligible]
    if LATEST_TAIL_MODE == "union":
        tail = list(dict.fromkeys([*channels[0], *augmented]))
    else:
        raise ValueError(f"ไม่รองรับ fusion tail mode {LATEST_TAIL_MODE!r}")
    return list(dict.fromkeys([*head, *tail]))[:LATEST_RERANK_K]


def retrieve_latest_recipes(question, query_vector=None, *, local=True, category=None):
    """Run Notebook 03's frozen local lexical fusion and shared user constraints."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("กรุณาระบุคำถาม")
    with _anchored_search_lock:
        limits_token = _candidate_limits.set((LATEST_FETCH_K, LATEST_RERANK_K))
        mode_token = _search_mode_override.set("lexical")
        category_token = _category.set(category)
        budget = conversation.TIME_LIMIT.search(question)
        budget_token = _time_budget.set(budget)
        try:
            search_question = conversation.TIME_LIMIT.sub("", question).strip() if budget else question
            search_question = search_question or "อาหาร"
            rankings = {}
            for name in LATEST_FUSION_CHANNELS:
                hits = _retrieve_channel(search_question, name, category=category)
                rankings[name] = [row["recipe_key"] for row in hits]
            intent, request, excluded, preserve_order, direct, focused_hits = _latest_profile(search_question, category)
            broad = rankings["shortcut_field_rrf"]
            pantry_items = conversation.pantry_items(search_question)
            pantry_match = quick_recipe_lookup(search_question, LATEST_RERANK_K)
            explicit_unknown_pantry = len(pantry_items) >= 2 and not (
                pantry_match and pantry_match[0] == "pantry_evidence"
            )
            explicit_unparsed_pair = bool(
                UNRESOLVED_INGREDIENT_PAIR.search(search_question)
                and not intent.ingredients and not request.available_ingredients and not request.required_ingredients
            )
            has_intent = bool(
                intent.ingredients or intent.kinds or intent.methods or intent.pair_with or intent.exact_title
                or request.explicit_kind or request.region or request.qualities
            )
            if (explicit_unknown_pantry or explicit_unparsed_pair
                    or (not has_intent and not rankings["shortcut_augmentation"]
                        and not RECIPE_DOMAIN_REQUEST.search(search_question))):
                final = []
            elif preserve_order:
                final = broad[:LATEST_RERANK_K]
            elif not has_intent and RECIPE_DOMAIN_REQUEST.search(search_question):
                # If a recipe request is clear but its equipment/timing phrasing
                # is not parsed, keep the broad lexical candidates. This fallback
                # never handles unknown pantry pairs or out-of-domain questions.
                final = broad[:LATEST_RERANK_K]
            else:
                final = _latest_fuse_recipe_head((intent, request, excluded, preserve_order), rankings)
                reranked = set(final)
                # When a user states a clear kind, region, or texture, anchor
                # fusion to the evidence-aware channel so the broad lexical
                # channel does not bury the explicit preference.
                use_intent_anchor = request.broth_style_requested
                anchor = (rankings["shortcut_augmentation"] if use_intent_anchor
                          else rankings["shortcut_field_rrf"])
                seed = [key for key in anchor if key in reranked][:LATEST_FUSION_HEAD]
                refined = final[:LATEST_FUSION_HEAD]
                base_scores = {key: LATEST_PERSIST ** index for index, key in enumerate(seed)}
                refined_scores = {key: LATEST_PERSIST ** index for index, key in enumerate(refined)}
                keys = list(dict.fromkeys([*seed, *refined]))
                keys.sort(key=lambda key: -(
                    (1 - LATEST_ANCHOR_WEIGHT) * base_scores.get(key, 0)
                    + LATEST_ANCHOR_WEIGHT * refined_scores.get(key, 0)
                ))
                final = list(dict.fromkeys([*keys[:LATEST_FUSION_HEAD], *final]))[:LATEST_RERANK_K]
            if final and not preserve_order:
                verified = verifier.verify_ranking(
                    search_question,
                    intent,
                    [{"recipe_key": key} for key in final],
                    evidence_by_key,
                    sections_by_key,
                    window=LATEST_FUSION_HEAD,
                )
                final = [row["recipe_key"] for row in verified]
            direct_rows = direct[1] if direct and direct[0] in {"exact_title", "pantry_evidence"} else focused_hits
            if direct_rows:
                direct_keys = [row["recipe_key"] if isinstance(row, dict) else row for row in direct_rows]
                _, requested_count = conversation.lookup_topic(search_question)
                focused_request = focused.parse_focused_request(search_question)
                requested_count = (focused_request.count if focused_request and focused_request.count
                                   else requested_count)
                if requested_count:
                    final = direct_keys[:requested_count]
                else:
                    final = list(dict.fromkeys([*direct_keys, *final]))[:LATEST_RERANK_K]
                # Keep exact pantry matches at the front (direct_keys), then retain
                # source-backed partial matches from the fused ranking. Those can
                # still be useful suggestions and are graded as relevant when the
                # recipe uses only part of the pantry and the user can add the rest.
            return _apply_latest_constraints(question, final)
        finally:
            _time_budget.reset(budget_token)
            _category.reset(category_token)
            _search_mode_override.reset(mode_token)
            _candidate_limits.reset(limits_token)


def _apply_latest_constraints(question, rows):
    _, avoid, allergens, unknown = preferences.food_terms(question, preferences.ChatContext())
    context = preferences.ChatContext(
        avoid=avoid, allergens=allergens, unknown_allergy=unknown,
        avoid_spicy=bool(conversation.AVOID_SPICY.search(question)),
    )
    if unknown:
        return []
    filtered = []
    for rank, row in enumerate(rows, 1):
        key = row["recipe_key"] if isinstance(row, dict) else row
        document = documents_by_key[key]
        if not accepts(document) or preferences.conflicts(sys.modules[__name__], document, context):
            continue
        filtered.append({"recipe_key": key, "score": float(row.get("score", 1 / rank)) if isinstance(row, dict) else 1 / rank,
                         "origin": row.get("origin", SEARCH_METHOD) if isinstance(row, dict) else SEARCH_METHOD})
    return filtered


def retrieve_recipes(question, query_vector=None, *, local=True, category=None):
    """Use the same locally evaluated retrieval method in the API and notebooks."""
    return retrieve_latest_recipes(question, query_vector=query_vector, local=local, category=category)
