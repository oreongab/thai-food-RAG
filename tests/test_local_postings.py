"""Offline checks for the rebuildable local BM25 postings index."""

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class LocalPostingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(os.environ, RETRIEVAL_MODE="lexical", OPENTYPHOON_API_KEY="",
                             OPENROUTER_API_KEY="", HF_HUB_OFFLINE="1")
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        from food_rag.search import engine as retrieval_engine
        from food_rag.storage import sqlite_postings as local_postings
        cls.postings = local_postings
        cls.engine = retrieval_engine
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path = Path(cls.temp.name) / "index.sqlite3"
        local_postings.build(retrieval_engine, cls.path)

    def test_index_scores_match_memory_for_thai_queries(self):
        for question in ("มีไข่กับข้าวสวย ทำอะไรดี", "อาหารอินเดียไม่ใส่ไก่", "เมนูที่ไม่มีคำนี้คริปโตไนต์"):
            tokens = self.engine.lexical_tokens(question)
            actual = self.postings.scores(self.engine, tokens, self.path)
            for result, bm25 in zip(actual, (self.engine.title_bm25, self.engine.ingredient_bm25,
                                            self.engine.bm25), strict=True):
                np.testing.assert_array_equal(result, bm25.get_scores(tokens))

    def test_noodles_are_not_confused_with_shredded_ingredients(self):
        evidence = self.engine.evidence_by_key
        shredded = next(value for key, value in evidence.items() if key.endswith("::ยำจิ้นไก่ (แบบเหนือ)"))
        soup = next(value for key, value in evidence.items() if key.endswith("::สุกี้น้ำไก่"))
        self.assertNotIn("เส้น", shredded.ingredient_support)
        self.assertIn("เส้น", soup.ingredient_support)

    def test_accompaniment_search_prefers_documented_serving_relationships(self):
        for food in ("ข้าวต้ม", "ข้าวสวย"):
            question = f"อยากได้กับข้าวไว้กินกับ{food} ไม่เอาแกง"
            results = self.engine.search_local_evidence(question)
            self.assertTrue(results)
            for hit in results[:5]:
                evidence = self.engine.evidence_by_key[hit["recipe_key"]]
                self.assertTrue(evidence.serves_with(food), evidence.title)
                self.assertFalse(evidence.violations(frozenset({"แกง"})))

    def test_negated_soup_preparation_is_not_a_positive_soup_request(self):
        for question in ("มีไข่กับผัก อยากได้เมนูไม่ต้มเป็นน้ำซุป",
                         "มีไข่และตับหมู อยากได้เมนูไม่ทอดหรือต้มเป็นน้ำซุป"):
            intent = self.engine.constraints.interpret(question)
            self.assertIn("ซุป", intent.excluded)
            self.assertNotIn("ซุป", intent.kinds)
            self.assertFalse(intent.methods & intent.excluded)
        positive = self.engine.constraints.interpret("อยากได้ซุปไข่ที่ไม่ทอด")
        self.assertIn("ซุป", positive.kinds)
        question = "มีตับหมูอยู่นิดหน่อย อยากเอามาทำกับไข่ให้นุ่ม ๆ มีผักด้วย แต่ไม่อยากทอดหรือต้มเป็นน้ำซุป"
        intent = self.engine.constraints.interpret(question)
        results = self.engine.retrieve_recipes(question)
        self.assertIn("ไข่ตุ๋น", [self.engine.documents_by_key[hit["recipe_key"]]["title"] for hit in results[:5]])
        for hit in results[:5]:
            evidence = self.engine.evidence_by_key[hit["recipe_key"]]
            self.assertFalse(evidence.violations(intent.excluded), evidence.title)

    def test_rebuild_is_deterministic_and_stale_index_is_rejected(self):
        second = self.path.with_name("second.sqlite3")
        self.postings.build(self.engine, second)
        self.assertEqual(self.engine.sha256_file(self.path), self.engine.sha256_file(second))
        with sqlite3.connect(second) as db:
            db.execute("UPDATE metadata SET value = '{}' WHERE key = 'identity'")
        with self.assertRaisesRegex(RuntimeError, "ไม่ตรง"):
            self.postings.scores(self.engine, ["ไข่"], second)


if __name__ == "__main__":
    unittest.main()
