"""Run a reproducible local retrieval matrix and score it at @5/@20/@100.

The lexical matrix is deliberately run in separate processes by its caller with
RETRIEVAL_MODE=lexical, FETCH_K=200, RERANK_K=100 and external inference keys
empty. Dense rows are included only when a matching, checksummed query-vector
cache already exists; this module never downloads model files.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np

from evaluation.experiments import bm25f_experiment, bm25f_rrf_experiment, lsa_experiment
from evaluation.experiments.depth_diagnostics import augmented_retrieve
from evaluation.scoring import score_at_k
from evaluation.judgments import read_csv, read_questions
from evaluation.review.reviewed_pool_comparison import load_review
from food_rag.api import app as api


ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "reports/evaluation/runs/local"
CUTOFFS = (5, 20, 100)
SPLITS = ("dev", "test")
REQUIRED_EMPTY_KEYS = ("OPENTYPHOON_API_KEY", "OPENROUTER_API_KEY", "QDRANT_API_KEY")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, fieldnames: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def environment(values: dict[str, str]):
    before = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def ensure_local_contract() -> None:
    nonempty = [key for key in REQUIRED_EMPTY_KEYS if os.getenv(key, "").strip()]
    if nonempty:
        raise RuntimeError(f"local benchmark refuses non-empty external keys: {nonempty}")
    if os.getenv("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("set HF_HUB_OFFLINE=1; this runner must not fetch model files")


def _ordered_rows(hits) -> list[str]:
    keys = [row["recipe_key"] for row in hits]
    if len(keys) != len(set(keys)):
        raise ValueError("retriever returned duplicate recipe keys")
    return keys


def _run_recipe_path(engine, question: str, search_fn=None):
    if search_fn is None:
        return engine.retrieve_recipes(question)
    with patch.object(engine, "search_local_evidence", side_effect=search_fn):
        return engine.retrieve_recipes(question)


def _make_method_runners(engine):
    base_search = engine.search_local_evidence
    bm25f_index = bm25f_experiment.make_index(engine)
    lsa_channel = lsa_experiment.make_channel(engine)

    def bm25f(question):
        return bm25f_experiment.search(engine, base_search, bm25f_index, question)

    def bm25f_rrf(question):
        return bm25f_rrf_experiment.fuse(engine, base_search, bm25f_index, question)

    def lsa(weight):
        return lambda question: lsa_experiment.hybrid_search(
            engine, base_search, lsa_channel, question, weight
        )

    return {
        "local_source_weighted_sum": {
            "description": "Serving lexical path: field BM25 weighted sum + source evidence/constraints",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": None,
        },
        "chunk_bm25": {
            "description": "Recipe-collapsed BM25 over prepared chunks; no verifier reranking",
            "env": {}, "kind": "chunk_bm25",
        },
        "bm25f": {
            "description": "Recipe-level BM25F over title, ingredients, and body; k1=1.5, b=.75, weights=2/1/1",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": bm25f,
        },
        "tfidf_lsa_rrf_w0": {
            "description": "TF-IDF/TruncatedSVD channel ablation weight 0 + lexical RRF k=60",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": lsa(0.0),
        },
        "tfidf_lsa_rrf_w025": {
            "description": "TF-IDF/TruncatedSVD channel + lexical RRF k=60, LSA weight=.25",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": lsa(0.25),
        },
        "tfidf_lsa_rrf_w1": {
            "description": "TF-IDF/TruncatedSVD channel + lexical RRF k=60, LSA weight=1",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": lsa(1.0),
        },
        "bm25f_rrf": {
            "description": "Equal RRF k=60 fusion of source-weighted lexical and recipe-level BM25F",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": bm25f_rrf,
        },
        "field_weighted_rrf": {
            "description": "Source lexical weighted field RRF k=60",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_rrf", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": None,
        },
        "field_weighted_rrf_char": {
            "description": "Source lexical weighted RRF k=60 with supporting character n-grams",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_rrf_char", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": None,
        },
        "adaptive_body": {
            "description": "Adaptive body-field weight, with title/ingredient emphasis for multi-ingredient requests",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "adaptive",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": None,
        },
        "body_weight_2": {
            "description": "Fixed body-field weight 2 ablation",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "2",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": None,
        },
        "coverage_only": {
            "description": "General ingredient coverage verifier feature; no query ID or eval label rules",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "1", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "search": None,
        },
        "dish_method_only": {
            "description": "Parsed dish-method signal in source evidence verifier",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "1"},
            "search": None,
        },
        "adaptive_coverage_dish_method": {
            "description": "Previously recorded combined lexical experiment: adaptive body + coverage + dish method",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "adaptive",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "1", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "1"},
            "search": None,
        },
        "shortcut_augmentation": {
            "description": "Evaluation-only fallback: preserve shortcut head and append deduplicated general-search candidates",
            "env": {"RETRIEVAL_LEXICAL_FUSION": "weighted_sum", "RETRIEVAL_EXPERIMENT_BODY_WEIGHT": "1",
                    "RETRIEVAL_EXPERIMENT_COVERAGE": "0", "RETRIEVAL_EXPERIMENT_DISH_METHOD": "0"},
            "kind": "shortcut_augmentation",
        },
    }


def _load_cached_dev_vectors(engine, split: str):
    question_path = ROOT / "evaluation/questions" / f"{split}.csv"
    question_sha = sha256(question_path)
    tag = f"{split}_bge_m3_{engine.manifest['build_id'][:16]}_{question_sha[:12]}"
    vector_path = engine.WORK / f"query_vectors_{tag}.npy"
    meta_path = vector_path.with_suffix(".json")
    if not vector_path.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = {"build_id": engine.manifest["build_id"], "question_sha256": question_sha,
                "input_type": "query", "status": "complete",
                "completed_count": len(read_questions(split)), "vectors_sha256": sha256(vector_path)}
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"cached BGE query vectors do not match {split} questions/corpus")
    vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (expected["completed_count"], engine.BGE_SPEC["dimension"]):
        raise ValueError(f"cached BGE query-vector shape is invalid for {split}")
    return vectors, meta


def _score_query(ordered: list[str], grades: dict[str, int], k: int) -> dict:
    score = score_at_k(ordered, grades, k)
    return {
        **score,
        "ndcg_complete": score["ndcg_fully_judged"],
        "mrr_exact": score["mrr_lower"] == score["mrr_upper"],
        "hit_count": score["hits"],
    }


def _summarize(per_query: list[dict]) -> dict:
    fields = ("precision_lower", "precision_upper", "precision_exact", "known_positive_recall",
              "ndcg_qrels_unknown_as_zero", "ndcg_complete", "mrr_lower", "mrr_upper",
              "returned", "unjudged", "known_positives", "hit_count")
    summary = {}
    for field in fields:
        values = [row[field] for row in per_query if row[field] is not None]
        summary[field] = {"mean": mean(values) if values else None, "n": len(values)}
    summary["mrr_exact_queries"] = sum(row["mrr_exact"] for row in per_query)
    summary["queries_with_k_results"] = sum(row["returned"] == row["cutoff"] for row in per_query)
    summary["queries_topk_fully_judged"] = sum(row["unjudged"] == 0 for row in per_query)
    summary["query_count"] = len(per_query)
    return summary


def _collect_recipe_rankings(engine, method_id: str, method: dict, split: str, run_dir: Path):
    questions = read_questions(split)
    rankings, timings = [], []
    if method.get("kind") == "cached_dense":
        cached = _load_cached_dev_vectors(engine, split)
        if cached is None:
            raise FileNotFoundError(f"no matching cached BGE query vectors for {split}; no model download attempted")
        vectors, vector_meta = cached
        for row, vector in zip(questions, vectors, strict=True):
            start = perf_counter()
            hits = engine.search_dense(vector, local=True, limit=100)
            timings.append({"query_id": row["ข้อ"], "elapsed_ms": round((perf_counter()-start)*1000, 3)})
            for rank, hit in enumerate(hits[:100], 1):
                rankings.append({"query_id": row["ข้อ"], "rank": rank, "recipe_key": hit["recipe_key"]})
        return rankings, timings, {"query_vectors_sha256": vector_meta["vectors_sha256"]}
    if method.get("kind") == "cached_hybrid_rrf":
        cached = _load_cached_dev_vectors(engine, split)
        if cached is None:
            raise FileNotFoundError(f"no matching cached BGE query vectors for {split}; no model download attempted")
        vectors, vector_meta = cached
        for row, vector in zip(questions, vectors, strict=True):
            start = perf_counter()
            dense = engine.search_dense(vector, local=True, limit=100)
            lexical = engine.search_bm25(row["คำถาม"], limit=100)
            hits = engine.fuse_rankings(dense, lexical, limit=100)
            timings.append({"query_id": row["ข้อ"], "elapsed_ms": round((perf_counter()-start)*1000, 3)})
            for rank, hit in enumerate(hits[:100], 1):
                rankings.append({"query_id": row["ข้อ"], "rank": rank, "recipe_key": hit["recipe_key"]})
        return rankings, timings, {"query_vectors_sha256": vector_meta["vectors_sha256"],
                                   "candidate_depth": 100, "rrf_k": engine.RRF_K}

    search_fn = method.get("search")
    env = {**method.get("env", {}), "RETRIEVAL_MODE": "lexical"}
    by_key = engine.documents_by_key
    with environment(env):
        for row in questions:
            start = perf_counter()
            if method.get("kind") == "chunk_bm25":
                hits = engine.search_bm25(row["คำถาม"], limit=100)
            elif method.get("kind") == "shortcut_augmentation":
                hits = augmented_retrieve(engine, row["คำถาม"])
            else:
                hits = _run_recipe_path(engine, row["คำถาม"], search_fn=search_fn)
            elapsed_ms = round((perf_counter()-start)*1000, 3)
            keys = _ordered_rows(hits)
            if len(keys) > 100 or any(key not in by_key for key in keys):
                raise ValueError(f"invalid results from {method_id}/{split}/{row['ข้อ']}")
            timings.append({"query_id": row["ข้อ"], "elapsed_ms": elapsed_ms})
            rankings.extend({"query_id": row["ข้อ"], "rank": rank, "recipe_key": key}
                            for rank, key in enumerate(keys, 1))
    return rankings, timings, {}


def _score_method(split: str, cases: list[dict], judgments: list[dict], rankings: list[dict],
                  method_id: str, output_dir: Path, cutoffs=CUTOFFS) -> dict:
    grades = defaultdict(dict)
    for row in judgments:
        if row.get("review_status") != "approved" or row.get("relevance_final", "") == "":
            continue
        grades[row["query_id"]][row["recipe_key"]] = int(row["relevance_final"])
    by_query = defaultdict(list)
    for row in rankings:
        rank = int(row["rank"])
        if rank < 1 or rank > 100 or not row["recipe_key"]:
            raise ValueError(f"ranking outside depth 1..100: {method_id}/{row}")
        by_query[row["query_id"]].append((rank, row["recipe_key"]))
    ordered_by_query = {}
    for query_id, items in by_query.items():
        if len({rank for rank, _ in items}) != len(items):
            raise ValueError(f"duplicate ranks in {method_id}/{query_id}")
        items.sort()
        keys = [key for _, key in items]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate recipe in {method_id}/{query_id}")
        ordered_by_query[query_id] = keys

    task_by_query = {row["query_id"]: row["task_type"] for row in cases}
    detail_rows, summary = [], {}
    for task_type in ("recommendation", "named_recipe"):
        query_ids = [qid for qid, task in task_by_query.items() if task == task_type]
        cutoff_summaries = {}
        for cutoff in cutoffs:
            rows = []
            for query_id in query_ids:
                result = _score_query(ordered_by_query.get(query_id, []), grades.get(query_id, {}), cutoff)
                detail = {"method": method_id, "split": split, "task_type": task_type,
                          "query_id": query_id, "cutoff": cutoff, **result}
                rows.append(detail)
                detail_rows.append(detail)
            cutoff_summaries[str(cutoff)] = _summarize(rows)
        summary[task_type] = cutoff_summaries
    fields = list(detail_rows[0]) if detail_rows else ["method", "split", "task_type", "query_id", "cutoff"]
    write_csv(output_dir / "per_query_metrics.csv", fields, detail_rows)
    return summary


def _load_archival_rankings(engine, run_id: str, file_name: str):
    run_dir = ROOT / "reports/evaluation/runs/dev" / run_id
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["build_id"] != engine.manifest["build_id"]:
        raise ValueError(f"archival ranking build mismatch: {run_id}")
    if manifest["question_sha256"] != sha256(ROOT / "evaluation/questions/dev.csv"):
        raise ValueError(f"archival ranking questions differ: {run_id}")
    file_path = run_dir / file_name
    expected = None
    for items in (manifest.get("ranking_files", {}).values(), manifest.get("candidate_ranking_files", {}).values()):
        for info in items:
            if info.get("file") == file_name:
                expected = info.get("sha256")
    if not expected or sha256(file_path) != expected:
        raise ValueError(f"archival ranking checksum mismatch: {run_id}/{file_name}")
    return read_csv(file_path), manifest


def run(output_dir: Path | None = None) -> Path:
    ensure_local_contract()
    if os.getenv("RETRIEVAL_MODE") != "lexical":
        raise RuntimeError("set RETRIEVAL_MODE=lexical before importing this matrix")
    engine, _ = api.catalog()
    if engine.FETCH_K != 200 or engine.RERANK_K != 100:
        raise RuntimeError(f"expected FETCH_K=200/RERANK_K=100, got {engine.FETCH_K}/{engine.RERANK_K}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_depth_matrix"
    output_dir = output_dir or (RUN_ROOT / run_id)
    output_dir.mkdir(parents=True, exist_ok=False)
    methods = _make_method_runners(engine)
    methods["cached_bge_dense_dev_only"] = {
        "description": "BGE-M3 dense candidate ranking from the exact cached dev query/document vectors; no model inference",
        "env": {}, "kind": "cached_dense", "scope": "dev only; test query cache is absent"}
    methods["cached_bge_bm25_rrf_dev_only"] = {
        "description": "BGE-M3 + BM25 equal RRF candidate ranking from the exact cached dev vectors",
        "env": {}, "kind": "cached_hybrid_rrf", "scope": "dev only; test query cache is absent"}

    labels_by_split = {}
    for split in SPLITS:
        labels_by_split[split] = load_review(engine, split)

    all_scores, run_methods, summary_rows = {}, {}, []
    for method_id, method in methods.items():
        print(f"[depth-matrix] method={method_id} start", flush=True)
        method_dir = output_dir / method_id
        method_dir.mkdir()
        run_methods[method_id] = {key: value for key, value in method.items() if key != "search"}
        all_scores[method_id] = {}
        for split in SPLITS:
            if method.get("scope") == "dev only" and split != "dev":
                all_scores[method_id][split] = {"status": "not_run", "reason": method["scope"]}
                continue
            try:
                print(f"[depth-matrix] method={method_id} split={split} start", flush=True)
                rankings, timings, extra = _collect_recipe_rankings(engine, method_id, method, split, output_dir)
            except FileNotFoundError as exc:
                all_scores[method_id][split] = {"status": "not_run", "reason": str(exc)}
                continue
            split_dir = method_dir / split
            split_dir.mkdir()
            write_csv(split_dir / "rankings.csv", ["query_id", "rank", "recipe_key"], rankings)
            write_csv(split_dir / "timings.csv", ["query_id", "elapsed_ms"], timings)
            cases, judgments = labels_by_split[split]
            scores = _score_method(split, cases, judgments, rankings, method_id, split_dir)
            max_rank = max((int(row["rank"]) for row in rankings), default=0)
            all_scores[method_id][split] = {"status": "complete", "returned": len(rankings),
                                            "question_count": len(read_questions(split)), "max_rank": max_rank,
                                            "extra": extra,
                                            "metrics": scores}
            print(f"[depth-matrix] method={method_id} split={split} saved rankings={len(rankings)}", flush=True)
            for task_type, cutoffs in scores.items():
                for cutoff, metrics in cutoffs.items():
                    flattened = {}
                    for key, item in metrics.items():
                        if isinstance(item, dict):
                            flattened[f"{key}_mean"] = item["mean"]
                            flattened[f"{key}_n"] = item["n"]
                    summary_rows.append({"method": method_id, "split": split, "task_type": task_type,
                                         "cutoff": cutoff, "max_saved_rank": max_rank, **flattened,
                                         "query_count": metrics["query_count"],
                                         "queries_topk_fully_judged": metrics["queries_topk_fully_judged"],
                                         "mrr_exact_queries": metrics["mrr_exact_queries"]})

    # Re-score the saved, checksummed historical neural run without pretending it was rerun.
    historical = {}
    archived_specs = (
        ("archived_gte_final_dev_legacy", "rankings_hybrid_cross_encoder.csv"),
        ("archived_bge_bm25_rrf_candidate_dev_top100", "candidate_rankings_bge_m3_bm25_rrf_top100.csv"),
    )
    for method_id, filename in archived_specs:
        rows, manifest = _load_archival_rankings(engine, "20261122T061037767728Z", filename)
        rankings = [{"query_id": row["query_id"], "rank": int(row["rank"]), "recipe_key": row["recipe_key"]}
                    for row in rows if int(row["rank"]) > 0]
        archive_dir = output_dir / "archival" / method_id / "dev"
        archive_dir.mkdir(parents=True)
        write_csv(archive_dir / "rankings.csv", ["query_id", "rank", "recipe_key"], rankings)
        cases, judgments = labels_by_split["dev"]
        depth = max((int(row["rank"]) for row in rankings), default=0)
        available_cutoffs = CUTOFFS if depth >= 100 else (5, 20)
        scores = _score_method("dev", cases, judgments, rankings, method_id, archive_dir,
                               cutoffs=available_cutoffs)
        historical[method_id] = {"status": "rescored_archival_not_rerun", "split": "dev",
                                 "max_saved_rank": depth, "source_run_id": "20261122T061037767728Z",
                                 "available_cutoffs": list(available_cutoffs),
                                 "source_manifest_sha256": sha256(ROOT / "reports/evaluation/runs/dev/20261122T061037767728Z/run_manifest.json"),
                                 "metrics": scores}
        for task_type, cutoffs in scores.items():
            for cutoff, metrics in cutoffs.items():
                flattened = {}
                for key, item in metrics.items():
                    if isinstance(item, dict):
                        flattened[f"{key}_mean"] = item["mean"]
                        flattened[f"{key}_n"] = item["n"]
                summary_rows.append({"method": method_id, "split": "dev", "task_type": task_type,
                                     "cutoff": cutoff, "max_saved_rank": depth, **flattened,
                                     "query_count": metrics["query_count"],
                                     "queries_topk_fully_judged": metrics["queries_topk_fully_judged"],
                                     "mrr_exact_queries": metrics["mrr_exact_queries"]})

    for entry in summary_rows:
        for key, value in list(entry.items()):
            if isinstance(value, float):
                entry[key] = round(value, 6)
    write_csv(output_dir / "summary.csv", list(summary_rows[0]), summary_rows)
    inventory_path = output_dir / "method_inventory.csv"
    inventory = [
        {"method_family": "lexical BM25 + source evidence", "status": "rerun_dev_test_to_100", "method_ids": "local_source_weighted_sum,chunk_bm25"},
        {"method_family": "field-aware lexical BM25F", "status": "rerun_dev_test_to_100", "method_ids": "bm25f"},
        {"method_family": "lexical rank fusion / semantic LSA", "status": "rerun_dev_test_to_100", "method_ids": "field_weighted_rrf,field_weighted_rrf_char,tfidf_lsa_rrf_w0,tfidf_lsa_rrf_w025,tfidf_lsa_rrf_w1,bm25f_rrf"},
        {"method_family": "source-backed constraint, weighting, and fallback variants", "status": "rerun_dev_test_to_100", "method_ids": "adaptive_body,body_weight_2,coverage_only,dish_method_only,adaptive_coverage_dish_method,shortcut_augmentation"},
        {"method_family": "BGE dense and BGE+BM25 candidate generation", "status": "cached_dev_only", "method_ids": "cached_bge_dense_dev_only,cached_bge_bm25_rrf_dev_only"},
        {"method_family": "GTE cross-encoder final ranking", "status": "archived_dev_top23_only; weights absent", "method_ids": "archived_gte_final_dev_legacy"},
        {"method_family": "BGE/Qwen reranker alternatives and BGE recall reranker", "status": "not_rerun; pinned weight files absent/empty", "method_ids": "not_available_offline"},
        {"method_family": "pairwise LTR", "status": "historical evaluation-only; no reproducible @100 prediction artifact", "method_ids": "not_recreated"},
        {"method_family": "pseudo-relevance feedback", "status": "removed after no material gain; exact implementation not retained", "method_ids": "not_recreated"},
    ]
    write_csv(inventory_path, list(inventory[0]), inventory)

    question_hashes = {split: sha256(ROOT / f"evaluation/questions/{split}.csv") for split in SPLITS}
    manifest = {
        "run_id": output_dir.name, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed_local_lexical_and_cached_dense; neural_reranker_reruns_blocked_by_missing_weights",
        "corpus_build": engine.manifest["build_id"], "recipe_count": len(engine.documents_by_key),
        "fetch_k": engine.FETCH_K, "rerank_k": engine.RERANK_K,
        "cutoffs": list(CUTOFFS), "retrieval_mode": engine.search_mode(),
        "external_api_keys_empty": {key: not os.getenv(key, "").strip() for key in REQUIRED_EMPTY_KEYS},
        "hf_hub_offline": os.getenv("HF_HUB_OFFLINE"), "question_sha256": question_hashes,
        "source_sha256": {
            "evaluation/experiments/depth_matrix.py": sha256(Path(__file__)),
            "evaluation/annotations/qrels.csv": sha256(ROOT / "evaluation/annotations/qrels.csv"),
            "evaluation/annotations/cases.csv": sha256(ROOT / "evaluation/annotations/cases.csv"),
            "evaluation/annotations/pooled_top5_20261127.csv": sha256(ROOT / "evaluation/annotations/pooled_top5_20261127.csv"),
            "evaluation/annotations/pooled_top5_20261128_ai.csv": sha256(ROOT / "evaluation/annotations/pooled_top5_20261128_ai.csv"),
            "backend/retrieval/documents.jsonl": sha256(engine.WORK / "documents.jsonl"),
        },
        "label_status": "original judgments plus AI single-review pooled labels; not an independent human gold set",
        "metric_notes": {
            "precision": "lower/upper bounds count unjudged results as nonrelevant/relevant; exact available when top-k is judged",
            "recall": "known-positive pool recall only, not corpus-wide recall",
            "ndcg_qrels_unknown_as_zero": "uses known qrels and treats unjudged results as grade 0; interpret with coverage",
            "ndcg_complete": "mean only over queries whose returned top-k is fully judged",
            "mrr": "lower/upper bounds reflect the first unjudged rank before any known relevant result",
        },
        "methods": run_methods, "historical_rescored": historical,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (output_dir / "scores.json").write_text(json.dumps(all_scores, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return output_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(run(args.output))
