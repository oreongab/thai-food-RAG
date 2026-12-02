"""Small offline checks for general retrieval experiment mechanics."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.experiments import bm25f_experiment, bm25f_rrf_experiment, lsa_experiment


class FakeEngine:
    field_keys = ("a", "b")
    documents_by_key = {
        "a": {"title": "egg", "body": "oil"},
        "b": {"title": "salt", "body": "oil"},
    }
    sections_by_key = {"a": ("salt", ""), "b": ("egg", "")}

    @staticmethod
    def lexical_tokens(text):
        return text.split()


class RetrievalExperimentTests(unittest.TestCase):
    def test_bm25f_weights_a_title_match_before_ingredient_match(self):
        keys, postings, _ = bm25f_experiment.make_index(FakeEngine())
        self.assertEqual(keys, ("a", "b"))
        egg = {keys[i]: score for i, score in postings["egg"]}
        self.assertGreater(egg["a"], egg["b"])
        self.assertEqual({keys[i] for i, _ in postings["oil"]}, {"a", "b"})

    def test_lsa_hybrid_preserves_explicit_exclusions(self):
        with patch.dict(os.environ, RETRIEVAL_MODE="lexical", RETRIEVAL_LOCAL_INDEX="memory",
                        OPENTYPHOON_API_KEY="", OPENROUTER_API_KEY="", HF_HUB_OFFLINE="1"):
            from food_rag.search import engine
            channel = lsa_experiment.make_channel(engine)
            question = "อยากได้ซุปผัก ไม่เอาหมู"
            intent = engine.constraints.interpret(question)
            profile = engine.verifier.request_profile(question, intent)
            excluded = engine.verifier.effective_exclusions(intent, profile)
            results = lsa_experiment.hybrid_search(engine, engine.search_local_evidence, channel, question, 1.0)
            self.assertTrue(results)
            self.assertEqual(len(results), len({hit["recipe_key"] for hit in results}))
            for hit in results:
                self.assertFalse(engine.evidence_by_key[hit["recipe_key"]].violations(excluded))

    def test_rrf_fuses_rankings_and_keeps_exact_lookup_anchored(self):
        engine = SimpleNamespace(RERANK_K=20, constraints=SimpleNamespace(
            interpret=lambda _: SimpleNamespace(pair_with=None)))
        lexical = [{"recipe_key": "a"}, {"recipe_key": "b"}]
        other = [{"recipe_key": "b"}, {"recipe_key": "c"}]
        with patch.object(bm25f_experiment, "search", return_value=other):
            results = bm25f_rrf_experiment.fuse(engine, lambda _: lexical, None, "query")
        self.assertEqual([hit["recipe_key"] for hit in results], ["b", "a", "c"])
        exact = [{"recipe_key": "a", "title_lookup": True}]
        with patch.object(bm25f_experiment, "search", side_effect=AssertionError("unexpected")):
            self.assertEqual(bm25f_rrf_experiment.fuse(engine, lambda _: exact, None, "query"), exact)


if __name__ == "__main__":
    unittest.main()
