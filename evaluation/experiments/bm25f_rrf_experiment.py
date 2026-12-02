"""Evaluate rank fusion of existing retrieval and the recipe-level BM25F channel."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from evaluation import run_local
from evaluation.experiments import bm25f_experiment
from food_rag.api import app as api

RRF_K = 60


def fuse(engine, original, index, question):
    lexical = original(question)
    intent = engine.constraints.interpret(question)
    if intent.pair_with or any(row.get("title_lookup") for row in lexical):
        return lexical
    field_ranked = bm25f_experiment.search(engine, original, index, question)
    scores = {}
    for channel in (lexical, field_ranked):
        for rank, row in enumerate(channel, 1):
            key = row["recipe_key"]
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
    keys = sorted(scores, key=lambda key: (-scores[key], key))[:engine.RERANK_K]
    return [{"recipe_key": key, "score": scores[key], "origin": "bm25f_rrf_experiment"}
            for key in keys]


def run(suites):
    engine, _ = api.catalog()
    index = bm25f_experiment.make_index(engine)
    original = engine.search_local_evidence
    api.retrieve_cached.cache_clear()
    try:
        with patch.object(engine, "search_local_evidence", side_effect=lambda q: fuse(engine, original, index, q)):
            report, directory = run_local.run(suites)
    finally:
        api.retrieve_cached.cache_clear()
    report["experiment"] = {
        "method": "lexical_bm25f_rrf", "rrf_k": RRF_K, "weights": [1, 1],
        "bm25f_script_sha256": hashlib.sha256(Path(bm25f_experiment.__file__).read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "bm25f_build_seconds": index[2],
    }
    (directory / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(run_local.summary_table(report))
    print("experiment:", json.dumps(report["experiment"], ensure_ascii=False))
    print(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", choices=run_local.SUITES)
    args = parser.parse_args()
    run(args.suite or ["dev"])
