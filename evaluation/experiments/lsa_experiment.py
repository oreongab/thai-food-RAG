"""Evaluate a corpus-trained LSA channel fused with the local serving retriever.

The SVD is fitted only on recipe documents, never on benchmark questions or
judgments. This experimental runner does not change the serving default.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from evaluation import run_local
from food_rag.api import app as api

COMPONENTS = 64
SEED = 42
DEPTH = 40
RRF_K = 60


def make_channel(engine):
    keys = tuple(engine.field_keys)
    # Repeat the title once to retain recipe-name importance. Every other
    # token comes from the indexed recipe text; no query labels are used.
    texts = [engine.documents_by_key[key]["title"] + "\n" +
             engine.documents_by_key[key]["title"] + "\n" +
             engine.documents_by_key[key]["body"] for key in keys]
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(tokenizer=engine.lexical_tokens, token_pattern=None,
                                 lowercase=False, sublinear_tf=True, dtype=np.float32)
    matrix = vectorizer.fit_transform(texts)
    model = TruncatedSVD(n_components=COMPONENTS, random_state=SEED)
    vectors = normalize(model.fit_transform(matrix), copy=False)
    elapsed = time.perf_counter() - started
    return keys, vectorizer, model, vectors, matrix.shape, elapsed


def hybrid_search(engine, original, channel, question, dense_weight):
    keys, vectorizer, model, vectors, _, _ = channel
    lexical = original(question)
    intent = engine.constraints.interpret(question)
    # Keep named lookups and explicitly sourced accompaniment matches anchored.
    if intent.pair_with or any(row.get("title_lookup") for row in lexical):
        return lexical
    query = vectorizer.transform([intent.lexical_query])
    if not query.nnz:
        return lexical
    embedding = normalize(model.transform(query), copy=False)[0]
    cosine = vectors @ embedding
    profile = engine.verifier.request_profile(question, intent)
    excluded = engine.verifier.effective_exclusions(intent, profile)
    dense = []
    for position in np.argsort(-cosine, kind="stable"):
        index = int(position)
        if cosine[index] <= 0:
            break
        key = keys[index]
        if not engine.accepts(engine.documents_by_key[key]):
            continue
        if engine.evidence_by_key[key].violations(excluded):
            continue
        dense.append(key)
        if len(dense) == DEPTH:
            break
    scores = {}
    for rank, row in enumerate(lexical, 1):
        key = row["recipe_key"]
        scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
    for rank, key in enumerate(dense, 1):
        if dense_weight:
            scores[key] = scores.get(key, 0.0) + dense_weight / (RRF_K + rank)
    merged = sorted(scores, key=lambda key: (-scores[key], key))[:engine.FETCH_K]
    ranked = [{"recipe_key": key, "score": scores[key], "origin": "lsa_rrf_experiment",
               "title_lookup": False} for key in merged]
    ranked = engine.verifier.verify_ranking(question, intent, ranked,
                                            engine.evidence_by_key, engine.sections_by_key)
    return engine.verifier.prioritize_explicit_support(question, intent, ranked,
                                                        engine.evidence_by_key,
                                                        engine.sections_by_key)[:engine.RERANK_K]


def run(suites, dense_weight):
    engine, _ = api.catalog()
    channel = make_channel(engine)
    original = engine.search_local_evidence
    api.retrieve_cached.cache_clear()
    try:
        with patch.object(engine, "search_local_evidence", side_effect=lambda q: hybrid_search(engine, original, channel, q, dense_weight)):
            report, directory = run_local.run(suites)
    finally:
        api.retrieve_cached.cache_clear()
    _, vectorizer, model, vectors, shape, elapsed = channel
    report["experiment"] = {
        "method": "tfidf_lsa_rrf", "training_data": "recipe corpus only", "components": COMPONENTS,
        "seed": SEED, "svd_iterations": model.n_iter, "rrf_k": RRF_K, "dense_depth": DEPTH,
        "dense_weight": dense_weight,
        "sklearn": sklearn.__version__, "scipy": scipy.__version__, "numpy": np.__version__,
        "document_term_shape": list(shape), "document_vectors_bytes": vectors.nbytes,
        "components_bytes": model.components_.nbytes, "vocabulary_terms": len(vectorizer.vocabulary_),
        "fit_seconds": elapsed, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (directory / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(run_local.summary_table(report))
    print("experiment:", json.dumps(report["experiment"], ensure_ascii=False))
    print(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", choices=run_local.SUITES)
    parser.add_argument("--dense-weight", type=float, default=1.0, choices=(0.0, 0.25, 1.0))
    args = parser.parse_args()
    run(args.suite or ["dev"], args.dense_weight)
