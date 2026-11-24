from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from rank_bm25 import BM25Okapi
from pythainlp.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer


ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents)
     if (path / "dataset").is_dir() and (path / "PLAN.md").is_file()),
    None,
)
if ROOT is None:
    raise RuntimeError("Run from inside the repository")

WORK = ROOT / "backend" / "retrieval"
DOCUMENTS_PATH = WORK / "documents.jsonl"
MODEL_ID = "intfloat/multilingual-e5-small"
SESSIONS = ("dev",)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def passage_prefix(document: dict) -> str:
    meal = document["meal_type"] or document["source_section"] or "ไม่ระบุ"
    return (
        f"passage: {document['title']}\n"
        f"หมวด: {document['category']} / {meal}\n\n"
    )


def full_chunks(document: dict) -> list[str]:
    return [document["body"].strip()]


def heading_chunks(document: dict) -> list[str]:
    if document["category"] == "MenuFusion":
        return full_chunks(document)
    parts = re.split(r"(?m)(?=^### )", document["body"].strip())
    chunks = [part.strip() for part in parts if part.strip()]
    return chunks or full_chunks(document)


def paragraph_chunks(document: dict) -> list[str]:
    body = document["body"].strip()
    parts = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    return parts or [body]


def combined_full_heading(document: dict) -> list[str]:
    return [document["body"].strip(), *heading_chunks(document)]


def combined_full_paragraph(document: dict) -> list[str]:
    return [document["body"].strip(), *paragraph_chunks(document)]


def heading_with_title(document: dict) -> list[str]:
    heading = heading_chunks(document)
    title = document["title"].strip()
    if len(heading) <= 1:
        return heading
    return [f"{title}\n\n{part}" for part in heading]


def heading_context_paragraph(document: dict) -> list[str]:
    body = document["body"].strip()
    if document["category"] == "MenuFusion":
        return paragraph_chunks(document)

    heading = "เนื้อสูตร"
    pending: list[str] = []
    blocks: list[str] = []
    for line in body.splitlines():
        if re.match(r"^###\s+", line):
            if pending:
                blocks.append(
                    f"{document['title']}\n{heading}\n" + "\n".join(pending).strip()
                )
                pending = []
            heading = line.strip()
            continue
        if not line.strip():
            if pending:
                blocks.append(
                    f"{document['title']}\n{heading}\n" + "\n".join(pending).strip()
                )
                pending = []
            continue
        pending.append(line)
    if pending:
        blocks.append(
            f"{document['title']}\n{heading}\n" + "\n".join(pending).strip()
        )
    return blocks or paragraph_chunks(document)


def ingredients_instructions(document: dict) -> list[str]:
    body = document["body"].strip()
    if document["category"] == "MenuFusion":
        return [body]

    ingredients = re.search(
        r"(?ms)^###\s*[ก-๙A-Za-z]*ส่วนผสม.*?(?=^###\s|\Z)",
        body,
    )
    instructions = re.search(
        r"(?ms)^###\s*[ก-๙A-Za-z]*(?:วิธีปรุง|วิธีทำ).*?(?=^###\s|\Z)",
        body,
    )
    result = [body]
    for match in (ingredients, instructions):
        if match:
            text = match.group(0).strip()
            if text not in result:
                result.append(document["title"] + "\n" + text)
    return result


def full_heading_context_paragraph(document: dict) -> list[str]:
    return [document["body"].strip(), *heading_context_paragraph(document)]


def full_ingredients_instructions(document: dict) -> list[str]:
    return [document["body"].strip(), *ingredients_instructions(document)[1:]]


STRATEGIES = {
    "full": full_chunks,
    "heading": heading_chunks,
    "paragraph": paragraph_chunks,
    "full+heading": combined_full_heading,
    "full+paragraph": combined_full_paragraph,
    "heading+title": heading_with_title,
    "heading-context-paragraph": heading_context_paragraph,
    "full+heading-context-paragraph": full_heading_context_paragraph,
    "ingredients-instructions": ingredients_instructions,
    "full+ingredients-instructions": full_ingredients_instructions,
}


def lexical_tokens(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [
        token.strip().lower()
        for token in word_tokenize(text, engine="newmm", keep_whitespace=False)
        if token.strip()
    ]


def dcg(relevance: list[int]) -> float:
    return sum((2 ** grade - 1) / math.log2(rank + 2)
               for rank, grade in enumerate(relevance))


def evaluate(ranked_keys: list[str], qrels: dict[str, int]) -> dict[str, float]:
    grades = [qrels.get(key, 0) for key in ranked_keys[:20]]
    ideal = sorted(qrels.values(), reverse=True)[:5]
    ndcg_5 = dcg(grades[:5]) / dcg(ideal) if dcg(ideal) > 0 else 0.0

    positive = {key for key, grade in qrels.items() if grade >= 2}
    retrieved_20 = set(ranked_keys[:20]) & positive
    recall_20 = len(retrieved_20) / len(positive) if positive else 0.0

    reciprocal_rank = 0.0
    for rank, key in enumerate(ranked_keys[:10], 1):
        if qrels.get(key, 0) >= 2:
            reciprocal_rank = 1.0 / rank
            break

    strict_hit = 1.0 if ranked_keys and qrels.get(ranked_keys[0], 0) == 3 else 0.0
    precision_5 = sum(qrels.get(key, 0) >= 2 for key in ranked_keys[:5]) / 5
    return {
        "ndcg@5": ndcg_5,
        "pooled_recall@20": recall_20,
        "mrr@10": reciprocal_rank,
        "p@5": precision_5,
        "strict_hit@1": strict_hit,
    }


def main() -> None:
    # Dev-only experiment: target 60 qrels and reuse the CPU cache.
    # This run deliberately skips test questions and reranker work.
    documents = read_jsonl(DOCUMENTS_PATH)
    if len(documents) < 1299:
        raise RuntimeError(f"Expected corpus, got {len(documents)} documents")

    questions: dict[str, dict[str, str]] = {}
    dev_ids: set[str] = set()
    for session in SESSIONS:
        rows = read_csv(ROOT / "evaluation" / "questions" / f"{session}.csv")
        for row in rows:
            dev_ids.add(row["ข้อ"])
            questions[row["ข้อ"]] = row

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in read_csv(ROOT / "evaluation" / "annotations" / "qrels.csv"):
        query_id = row["ข้อ"]
        if query_id not in dev_ids:
            continue
        if row["สถานะ"] != "ยืนยันแล้ว":
            continue
        key = row["ตำแหน่งสูตร"]
        grade = int(row["ความเกี่ยวข้อง"])
        qrels[query_id][key] = max(qrels[query_id].get(key, 0), grade)

    if not qrels:
        raise RuntimeError("No approved dev qrels found")

    print(f"Corpus: {len(documents)} recipes")
    print(f"Dev questions: {len(questions)}")
    print(f"Questions with qrels: {len(qrels)}")

    model = SentenceTransformer(
        MODEL_ID,
        device="cpu",
        cache_folder=str(WORK / "model_cache"),
    )

    all_results = {}
    selected_names = os.getenv("CHUNK_STRATEGIES")
    if selected_names:
        selected = set(name.strip() for name in selected_names.split(","))
        strategies = {
            name: chunker
            for name, chunker in STRATEGIES.items()
            if name in selected
        }
    else:
        strategies = STRATEGIES

    for strategy_name, chunker in strategies.items():
        chunks: list[dict] = []
        for document in documents:
            prefix = passage_prefix(document)
            for chunk_index, text in enumerate(chunker(document)):
                text = text.strip()
                if not text:
                    continue
                chunks.append({
                    "recipe_key": document["recipe_key"],
                    "text": text,
                    "embedding_text": prefix + text,
                })

        passage_texts = [chunk["embedding_text"] for chunk in chunks]
        passage_vectors = model.encode(
            passage_texts,
            prompt="",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=32,
        )

        query_ids = sorted(questions, key=lambda value: int(value))
        query_texts = ["query: " + questions[query_id]["คำถาม"].strip()
                       for query_id in query_ids]
        query_vectors = model.encode(
            query_texts,
            prompt="",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=32,
        )

        dense_scores = np.asarray(query_vectors @ passage_vectors.T)

        bm25_corpus = [lexical_tokens(chunk["text"]) for chunk in chunks]
        bm25 = BM25Okapi(bm25_corpus, k1=1.5, b=0.75)

        per_query = {}
        for query_index, query_id in enumerate(query_ids):
            qrel = qrels.get(query_id)
            if not qrel:
                continue

            dense_chunk_scores = dense_scores[query_index]
            dense_recipe_scores: dict[str, float] = defaultdict(float)
            for chunk_index, chunk in enumerate(chunks):
                key = chunk["recipe_key"]
                dense_recipe_scores[key] = max(
                    dense_recipe_scores[key],
                    float(dense_chunk_scores[chunk_index]),
                )

            dense_ranking = sorted(
                dense_recipe_scores,
                key=dense_recipe_scores.get,
                reverse=True,
            )

            bm25_chunk_scores = bm25.get_scores(
                lexical_tokens("query: " + questions[query_id]["คำถาม"])
            )
            bm25_recipe_scores: dict[str, float] = defaultdict(float)
            for chunk_index, chunk in enumerate(chunks):
                key = chunk["recipe_key"]
                bm25_recipe_scores[key] = max(
                    bm25_recipe_scores[key],
                    float(bm25_chunk_scores[chunk_index]),
                )
            bm25_ranking = sorted(
                bm25_recipe_scores,
                key=bm25_recipe_scores.get,
                reverse=True,
            )

            rrf_scores: dict[str, float] = defaultdict(float)
            rrf_k = 60
            for rank, key in enumerate(dense_ranking, 1):
                rrf_scores[key] += 1.0 / (rrf_k + rank)
            for rank, key in enumerate(bm25_ranking, 1):
                rrf_scores[key] += 1.0 / (rrf_k + rank)
            rrf_ranking = sorted(
                rrf_scores,
                key=rrf_scores.get,
                reverse=True,
            )

            per_query[query_id] = {
                "dense": evaluate(dense_ranking, qrel),
                "bm25": evaluate(bm25_ranking, qrel),
                "rrf": evaluate(rrf_ranking, qrel),
            }

        for mode in ("dense", "bm25", "rrf"):
            metric_names = ("ndcg@5", "pooled_recall@20", "mrr@10",
                            "p@5", "strict_hit@1")
            averaged = {
                metric: float(np.mean([
                    values[mode][metric]
                    for values in per_query.values()
                ]))
                for metric in metric_names
            }
            all_results[(strategy_name, mode)] = averaged

        print(
            f"{strategy_name:16s} chunks={len(chunks):5d}",
            "dense=",
            {k: round(v, 4) for k, v in all_results[(strategy_name, "dense")].items()},
            "bm25=",
            {k: round(v, 4) for k, v in all_results[(strategy_name, "bm25")].items()},
        )

    output = WORK / "chunk_experiment_results.json"
    existing = {}
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
    serializable = {
        f"{strategy}/{mode}": metrics
        for (strategy, mode), metrics in all_results.items()
    }
    # Keep older strategy rows so a focused rerun does not erase the
    # comparison report; rows selected for this run replace old values.
    serializable = {**existing, **serializable}
    output.write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
