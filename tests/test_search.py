"""Tests for lazy catalog loading, lexical/hybrid search, and Qdrant validation."""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from food_rag.api import app as api
from food_rag.chat import conversation
from food_rag.search import catalog as search_catalog
from food_rag.search import engine as search_engine
from food_rag.search import hybrid
from food_rag.storage import qdrant_index


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(
            os.environ,
            RETRIEVAL_MODE="lexical",
            RETRIEVAL_WEB_MODE="lexical",
            RETRIEVAL_DENSE_BACKEND="local",
            OPENTYPHOON_API_KEY="",
            HF_HUB_OFFLINE="1",
        )
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.client = TestClient(api.app)
        cls.addClassCleanup(cls.client.close)
        cls.engine, cls.docs = api.catalog()
        api.retrieve_cached.cache_clear()

    def search(self, q, **params):
        response = self.client.get("/api/search", params={"q": q, **params})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["results"]

    def test_engine_lazy_import_does_not_load_catalog_until_accessed(self):
        search_engine.reset_caches()
        self.addCleanup(search_engine.reset_caches)
        self.assertIsNone(search_catalog._CATALOG)
        self.assertIsNone(search_engine._LEXICAL_INDEX)
        self.assertEqual(search_engine.SEARCH_METHOD, "anchored_constraint_filtered")
        self.assertIsNone(search_catalog._CATALOG)
        self.assertGreater(len(search_engine.documents), 1000)
        self.assertIsNotNone(search_catalog._CATALOG)

    def test_true_rank1_hybrid_fusion_allows_dense_hits_in_top5(self):
        question = "มีไข่ ทำอะไรกินดี"
        lexical = self.engine.retrieve_latest_recipes(question)
        lexical_keys = [row["recipe_key"] for row in lexical]
        self.assertGreaterEqual(len(lexical_keys), 15)
        # Pick a valid recipe outside the top 20 lexical hits, boosted to #1 by dense.
        dense_candidate = next(
            doc
            for doc in self.engine.documents
            if doc["recipe_key"] not in set(lexical_keys[:20])
        )
        dense = [{"recipe_key": dense_candidate["recipe_key"], "score": 0.99}]
        with patch.object(self.engine, "encode_query", return_value=[0]), patch.object(
            self.engine, "search_dense", return_value=dense
        ):
            fused = hybrid.hybrid_search(self.engine, question)
        self.assertIn(dense_candidate["recipe_key"], fused[:5])

    def test_qdrant_url_validation_respects_allowed_hosts(self):
        self.assertEqual(
            qdrant_index.validate_qdrant_url("http://127.0.0.1:6333"),
            "http://127.0.0.1:6333",
        )
        with self.assertRaises(ValueError):
            qdrant_index.validate_qdrant_url("https://example.cloud.qdrant.io", free_cloud_confirmed=False)
        self.assertEqual(
            qdrant_index.validate_qdrant_url(
                "https://custom.qdrant.example",
                free_cloud_confirmed=True,
                allowed_hosts="custom.qdrant.example",
            ),
            "https://custom.qdrant.example",
        )
        with self.assertRaises(ValueError):
            qdrant_index.validate_qdrant_url(
                "https://other.qdrant.example",
                free_cloud_confirmed=True,
                allowed_hosts="custom.qdrant.example",
            )
        with self.assertRaises(ValueError):
            qdrant_index.validate_qdrant_url("http://user:pass@127.0.0.1:6333")

    def test_named_recipe_and_variant_rank_as_distinct_titles(self):
        for question, expected in (
            ("ขอวิธีทำกะเพราหมูสับ", "ผัดกะเพราหมูสับ"),
            ("ขอวิธีทำผัดกะเพราหมูสับ", "ผัดกะเพราหมูสับ"),
            ("ขอวิธีทำกะเพราหมูสับไข่เค็ม", "กะเพราหมูสับไข่เค็ม"),
        ):
            with self.subTest(question=question):
                self.assertEqual(self.search(question)[0]["recipe_name"], expected)

    def test_search_count_category_and_source(self):
        results = self.search("มีไข่ ทำอะไรกินดี", top_k=12, category="สูตรอาหารไทย")
        self.assertEqual(len(results), 12)
        self.assertTrue(all(r["category"] == "สูตรอาหารไทย" for r in results))
        for r in results:
            self.assertIn(r["recipe_name"], self.client.get(r["source_url"]).text)
        self.assertEqual(self.client.get("/api/recipes/not-present/source").status_code, 404)

    def test_simple_request_uses_available_recipe_evidence(self):
        results = self.search("ขอเมนูง่ายๆ", top_k=10, search_type="simple")
        self.assertTrue(results)
        for row in results:
            self.assertTrue(row["ingredients"].strip())
            self.assertTrue(row["instructions"].strip())
            self.assertNotIn("ไฟฟ้า", row["recipe_name"])

    def test_simple_candidates_rank_by_source_ingredients_and_actions(self):
        candidates = hybrid.simple_recipe_candidates(self.engine, None, None)
        complexities = [
            hybrid.recipe_complexity(self.engine, self.engine.documents_by_key[key])
            for key, _ in candidates
        ]
        self.assertTrue(complexities)
        self.assertEqual(complexities, sorted(complexities))

    def test_simpler_alternative_requires_no_more_ingredients_actions_or_text(self):
        class Engine:
            @staticmethod
            def recipe_sections(document):
                return document["ingredients"], document["instructions"]

        engine = Engine()
        baseline = {"ingredients": "- a\n- b\n- c", "instructions": "ต้มน้ำให้เดือด\nใส่ไข่ลงไป\nแช่น้ำเย็น"}
        fewer_steps = {"ingredients": "- a\n- b\n- c", "instructions": "ต้มไข่\nแช่น้ำเย็น"}
        more_steps = {
            "ingredients": "- a\n- b\n- c",
            "instructions": (
                "ตั้งหม้อใส่น้ำแล้วรอให้น้ำเดือด\nจากนั้นใส่ไข่ลงไปต้มจนสุกเต็มที่\n"
                "ยกไข่ขึ้นจากหม้อแล้วนำไปแช่ในน้ำเย็น\nปอกเปลือกไข่ออกก่อนจัดเสิร์ฟ"
            ),
        }
        more_ingredients = {"ingredients": "- a\n- b\n- c\n- d", "instructions": "ต้มไข่"}
        one_long_paragraph = {
            "ingredients": "- a\n- b\n- c",
            "instructions": (
                "ปอกเปลือกแล้วฝานแช่น้ำปูนใส ลอกออก ฝานรังเมล็ดและยาง ใส่น้ำตาลเคี่ยวจนเหนียว "
                "ห้ามคนและเอียงกระทะให้น้ำตาลทั่ว"
            ),
        }
        threshold = hybrid.recipe_complexity(engine, baseline)
        self.assertEqual(threshold[0], 3)
        self.assertEqual(threshold[2], len("".join(baseline["instructions"].split())))
        self.assertGreater(threshold[1], 0)
        self.assertTrue(hybrid.is_structurally_simpler(engine, fewer_steps, threshold))
        self.assertFalse(hybrid.is_structurally_simpler(engine, more_steps, threshold))
        self.assertFalse(hybrid.is_structurally_simpler(engine, more_ingredients, threshold))
        self.assertFalse(hybrid.is_structurally_simpler(engine, one_long_paragraph, threshold))

    def test_retrieval_discards_candidates_that_are_not_structurally_simpler(self):
        ranked = sorted(
            (doc for doc in self.engine.documents if hybrid.recipe_complexity(self.engine, doc)),
            key=lambda doc: hybrid.recipe_complexity(self.engine, doc),
        )
        previous = ranked[len(ranked) // 2]
        baseline = hybrid.recipe_complexity(self.engine, previous)
        fewer_steps = next(doc for doc in ranked if hybrid.is_structurally_simpler(self.engine, doc, baseline))
        more_steps = next(
            doc
            for doc in ranked
            if not hybrid.is_structurally_simpler(self.engine, doc, baseline) and doc is not previous
        )
        with patch.object(
            api,
            "retrieve_cached",
            return_value=((more_steps["recipe_key"], "mock"), (fewer_steps["recipe_key"], "mock")),
        ):
            results = api.find_documents(
                self.engine,
                "สูตรง่าย",
                top_k=10,
                simpler_than=hybrid.recipe_complexity(self.engine, previous),
            )
        self.assertEqual([key for key, _ in results], [fewer_steps["recipe_key"]])

    def test_simple_hybrid_retrieves_dense_when_lexical_is_empty(self):
        doc = self.engine.documents[0]
        dense = [{"recipe_key": doc["recipe_key"], "score": 0.9}]
        with patch.object(self.engine, "retrieve_latest_recipes", return_value=[]), patch.object(
            self.engine, "quick_recipe_lookup", return_value=None
        ), patch.object(self.engine, "encode_query", return_value=[0]), patch.object(
            self.engine, "search_dense", return_value=dense
        ) as search:
            keys = api.guarded_hybrid(self.engine, "เมนูง่าย", simple=True)
        search.assert_called_once()
        self.assertIn(doc["recipe_key"], keys)

    def test_hybrid_excludes_dense_results_from_another_category(self):
        category = "สูตรอาหารไทย"
        question = "มีไข่ ทำอะไรกินดี"
        lexical = self.engine.retrieve_latest_recipes(question, category=category)
        lexical_keys = {row["recipe_key"] for row in lexical}
        other = next(
            document
            for document in self.engine.documents
            if document["category"] != category and document["recipe_key"] not in lexical_keys
        )
        dense = [{"recipe_key": other["recipe_key"], "score": 0.99}]
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"), patch.object(
            self.engine, "search_dense", return_value=dense
        ), patch.object(self.engine, "encode_query", return_value=[0]):
            api.retrieve_cached.cache_clear()
            results = self.search(question, top_k=20, category=category)
        self.assertTrue(results)
        self.assertTrue(all(row["category"] == category for row in results))
        self.assertNotIn(other["recipe_key"], [row["recipe_key"] for row in results])

    def test_hybrid_excludes_dense_results_from_another_meal_type(self):
        question = "มีไข่ ทำอะไรกินดี"
        other = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "เครื่องดื่ม")
        dense = [{"recipe_key": other["recipe_key"], "score": 0.99}]
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"), patch.object(
            self.engine, "search_dense", return_value=dense
        ), patch.object(self.engine, "encode_query", return_value=[0]):
            api.retrieve_cached.cache_clear()
            results = self.search(question, top_k=20, meal_type="อาหารคาว")
        self.assertTrue(results)
        self.assertTrue(all(row["meal_type"] == "อาหารคาว" for row in results))
        self.assertNotIn(other["recipe_key"], [row["recipe_key"] for row in results])

    def test_meal_type_filter_combines_with_category_and_isolated_cache(self):
        for meal_type in ("อาหารคาว", "ของหวาน", "เครื่องเคียง", "เครื่องดื่ม", "ของทานเล่น"):
            with self.subTest(meal_type=meal_type):
                results = self.search(
                    "ขอเมนูง่ายๆ",
                    top_k=10,
                    category="สูตรอาหารไทย",
                    meal_type=meal_type,
                    search_type="simple",
                )
                self.assertTrue(results)
                self.assertTrue(
                    all(
                        row["meal_type"] == meal_type and row["category"] == "สูตรอาหารไทย"
                        for row in results
                    )
                )
        results = self.search("ขอเมนูง่ายๆ", top_k=10, search_type="simple")
        self.assertTrue(results)

    def test_broad_patient_menu_query_uses_recipes_from_catalog(self):
        question = "มีเมนูแนะนำสำหรับคนป่วยมั้ย"
        expected = self.engine.health_food_lookup(question, 3)
        results = self.search(question, top_k=3)
        self.assertEqual([row["recipe_key"] for row in results], expected)
        self.assertTrue(all(key in self.engine.documents_by_key for key in expected))

    def test_guarded_hybrid_keeps_source_health_candidates_ahead_of_weak_dense_hits(self):
        question = "มีเมนูแนะนำสำหรับคนป่วยมั้ย"
        expected = self.engine.health_food_lookup(question, 3)
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"), patch.object(
            self.engine, "encode_query", return_value=[0]
        ), patch.object(self.engine, "search_dense", return_value=[]):
            api.retrieve_cached.cache_clear()
            results = self.search(question, top_k=3)
        self.assertEqual([row["recipe_key"] for row in results], expected)

    def test_find_documents_filters_meal_type_before_applying_top_k(self):
        valid = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "อาหารคาว")
        invalid = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "เครื่องดื่ม")
        hits = ((invalid["recipe_key"], "dense"), (valid["recipe_key"], "lexical"))
        with patch.object(api, "retrieve_cached", return_value=hits), patch.object(
            api, "matching_recipe_titles", return_value=[]
        ):
            result = api.find_documents(self.engine, "คำถามค้นทั่วไป", top_k=1, meal_type="อาหารคาว")
        self.assertEqual(result, ((valid["recipe_key"], "lexical"),))

    def test_paraphrases_for_two_ingredients_and_method_return_relevant_recipes(self):
        phrases = (
            "ขอเมนูผัดที่ใช้กุยช่ายกับถั่วงอก",
            "มีถั่วงอกกับกุยช่าย เอาไปผัดอะไรได้บ้าง",
            "ผัดอะไรได้บ้างถ้ามีกุยช่ายกับถั่วงอก",
        )
        for phrase in phrases:
            with self.subTest(phrase=phrase):
                results = self.search(phrase, top_k=5)
                self.assertTrue(results)
                top = results[0]
                self.assertIn("กุยช่าย", top["ingredients"] + top["recipe_name"])
                self.assertIn("ถั่วงอก", top["ingredients"] + top["recipe_name"])

    def test_pantry_exact_matches_stay_first_and_support_reversed_order(self):
        question = "มีเต้าหู้กับกระเทียม ทำอะไรกินดี"
        result = self.search(question)
        self.assertTrue(result)
        self.assertEqual(
            [r["id"] for r in result],
            [r["id"] for r in self.search("มีกระเทียมกับเต้าหู้ ทำอะไรกินดี")],
        )
        self.assertTrue(
            all("เต้าหู้" in r["ingredients"] and "กระเทียม" in r["ingredients"] for r in result)
        )

    def test_pantry_search_removes_action_connectors_from_ingredient_names(self):
        question = "มีวุ้นเส้นกับหมูยอ เอามาทำอะไรดี"
        self.assertEqual(conversation.pantry_items(question), ["วุ้นเส้น", "หมูยอ"])
        result = self.search(question)
        self.assertTrue(result)
        self.assertIn("ยำวุ้นเส้นหมูยอ", [recipe["recipe_name"] for recipe in result])
        exact_matches = [
            conversation.uses_items(recipe["ingredients"], ["วุ้นเส้น", "หมูยอ"])
            for recipe in result
        ]
        exact_positions = [index for index, matched in enumerate(exact_matches) if matched]
        self.assertTrue(exact_positions)
        self.assertEqual(exact_positions, list(range(len(exact_positions))))
        self.assertTrue(any(not matched for matched in exact_matches))

    def test_broth_and_cuisine_phrases_use_general_signals(self):
        korean = self.search("เพื่อนจะมากินข้าว อยากทำของทอดแนวเกาหลี รสหวาน ๆ เผ็ด ๆ")
        self.assertEqual(korean[0]["recipe_name"], "ไก่ทอดซอสเกาหลี")
        brothy = self.search("อยากได้กับข้าวน้ำ ๆ ทำหม้อเดียวไว้แบ่งกันทั้งบ้าน")
        self.assertTrue(brothy)
        self.assertTrue(
            any("ซุป" in self.engine.evidence_by_key[r["recipe_key"]].kinds for r in brothy[:5])
        )
        soft_rice = self.search("ช่วงนี้ไม่อยากเคี้ยวเยอะ อยากได้ข้าวแบบมีน้ำซดด้วย")
        soft_names = [recipe["recipe_name"] for recipe in soft_rice]
        self.assertTrue(any("ข้าวต้ม" in name or "โจ๊ก" in name for name in soft_names[:5]))


if __name__ == "__main__":
    unittest.main()
