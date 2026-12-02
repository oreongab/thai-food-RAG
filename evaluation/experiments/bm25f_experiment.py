"""Evaluate a recipe-level BM25F retriever without a pretrained model."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from evaluation import run_local
from food_rag.api import app as api

FIELD_WEIGHTS = (2.0, 1.0, 1.0)
K1 = 1.5
B = 0.75


def make_index(engine):
    start = time.perf_counter()
    keys = tuple(engine.field_keys)
    docs = []
    lengths = [[], [], []]
    df = Counter()
    for key in keys:
        doc = engine.documents_by_key[key]
        fields = (doc["title"], engine.sections_by_key[key][0], doc["body"])
        tokens = [engine.lexical_tokens(field) for field in fields]
        freqs = [Counter(field) for field in tokens]
        for i, field in enumerate(tokens):
            lengths[i].append(len(field))
        df.update(set().union(*(freq.keys() for freq in freqs)))
        docs.append(freqs)
    means = [sum(field) / len(field) or 1 for field in lengths]
    postings = defaultdict(list)
    for doc, freqs in enumerate(docs):
        terms = set().union(*(freq.keys() for freq in freqs))
        for term in terms:
            tf = sum(FIELD_WEIGHTS[i] * freqs[i].get(term, 0) /
                     (1 - B + B * lengths[i][doc] / means[i]) for i in range(3))
            idf = math.log1p((len(keys) - df[term] + 0.5) / (df[term] + 0.5))
            postings[term].append((doc, idf * tf * (K1 + 1) / (K1 + tf)))
    return keys, dict(postings), time.perf_counter() - start


def search(engine, original, index, question):
    keys, postings, _ = index
    initial = original(question)
    intent = engine.constraints.interpret(question)
    if intent.pair_with or any(row.get("title_lookup") for row in initial):
        return initial
    profile = engine.verifier.request_profile(question, intent)
    excluded = engine.verifier.effective_exclusions(intent, profile)
    tokens = [token for token in dict.fromkeys(engine.lexical_tokens(engine.title_normalizer(intent.lexical_query)))
              if token not in engine.REQUEST_WORDS]
    if not tokens:
        return initial
    scores = np.zeros(len(keys))
    for token in tokens:
        for doc, score in postings.get(token, ()):
            scores[doc] += score
    scores /= scores.max() or 1
    ranked = []
    for i, key in enumerate(keys):
        evidence = engine.evidence_by_key[key]
        if not engine.accepts(engine.documents_by_key[key]) or evidence.violations(excluded):
            continue
        if profile.kind in {"ซุป", "ข้าวต้ม"} and "ของหวาน" in evidence.kinds:
            continue
        match = engine.constraints.evidence_score(intent, evidence)
        if profile.kind not in {None, "อาหารคาว"} and profile.kind not in intent.kinds and profile.kind in evidence.kinds:
            match += 2
        if profile.region and profile.region in evidence.regions:
            match += 2
        if not scores[i] and not match:
            continue
        ranked.append({"recipe_key": key, "score": float(4 * scores[i] + match),
                       "origin": "bm25f_experiment", "title_lookup": False})
    ranked.sort(key=lambda row: (-row["score"], row["recipe_key"]))
    ranked = engine.verifier.verify_ranking(question, intent, ranked[:engine.FETCH_K],
                                            engine.evidence_by_key, engine.sections_by_key)
    return engine.verifier.prioritize_explicit_support(question, intent, ranked,
                                                        engine.evidence_by_key,
                                                        engine.sections_by_key)[:engine.RERANK_K]


def run(suites):
    engine, _ = api.catalog()
    index = make_index(engine)
    original = engine.search_local_evidence
    api.retrieve_cached.cache_clear()
    try:
        with patch.object(engine, "search_local_evidence", side_effect=lambda q: search(engine, original, index, q)):
            report, directory = run_local.run(suites)
    finally:
        api.retrieve_cached.cache_clear()
    report["experiment"] = {
        "method": "bm25f", "training_data": "recipe corpus only", "k1": K1, "b": B,
        "field_weights": FIELD_WEIGHTS, "indexed_recipes": len(index[0]),
        "vocabulary_terms": len(index[1]), "postings": sum(map(len, index[1].values())),
        "build_seconds": index[2], "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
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
