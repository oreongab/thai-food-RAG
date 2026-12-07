"""Tests for Thai query constraint parsing and recipe evidence extraction."""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from food_rag.api import app as api
from food_rag.search import constraints as retrieval_constraints


class ConstraintTests(unittest.TestCase):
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
        cls.engine, _ = api.catalog()
        api.retrieve_cached.cache_clear()

    def search(self, q, **params):
        response = self.client.get("/api/search", params={"q": q, **params})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["results"]

    def test_cooking_oil_and_oyster_sauce_exclusions_are_distinct(self):
        self.assertIn("น้ำมัน", retrieval_constraints.interpret("ขออาหารไม่ใช้น้ำมัน").excluded)
        self.assertEqual(
            retrieval_constraints.interpret("ไม่ใส่น้ำมันหอย").excluded,
            frozenset({"น้ำมันหอย"}),
        )
        oil = retrieval_constraints.recipe_evidence(
            {"title": "ตัวอย่าง", "body": "## ส่วนผสม\n- น้ำมันพืช\n## วิธีทำ\nใส่น้ำมัน"}
        )
        oyster = retrieval_constraints.recipe_evidence(
            {"title": "ตัวอย่าง", "body": "## ส่วนผสม\n- น้ำมันหอย\n## วิธีทำ\nปรุงรส"}
        )
        self.assertTrue(oil.violations(frozenset({"น้ำมัน"})))
        self.assertFalse(oyster.violations(frozenset({"น้ำมัน"})))
        self.assertTrue(oyster.violations(frozenset({"น้ำมันหอย"})))
        results = self.search("อยากทำอาหารโดยไม่ใช้น้ำมัน", top_k=5)
        self.assertTrue(results)
        self.assertTrue(
            all(
                not self.engine.evidence_by_key[row["recipe_key"]].violations(frozenset({"น้ำมัน"}))
                for row in results
            )
        )

    def test_rice_texture_request_is_not_parsed_as_a_rice_ban(self):
        question = "อยากกินข้าวเละ ๆ ตอนเช้า ไม่เอาข้าวเป็นเม็ดในน้ำ"
        intent = retrieval_constraints.interpret(question)
        self.assertNotIn("ข้าว", intent.excluded)
        self.assertIn("โจ๊ก", intent.kinds)
        names = [recipe["recipe_name"] for recipe in self.search(question)]
        self.assertEqual(names[0], "โจ๊กหมู")

        pantry_intent = retrieval_constraints.interpret("มีข้าวสวยกับปลา ทำอะไรกินดี")
        self.assertIn("ข้าว", pantry_intent.ingredients)

    def test_tom_yum_flavor_does_not_force_soup_ranking(self):
        snack_query = (
            "อยากทำกุ้งให้หยิบกินเล่น ได้กลิ่นต้มยำด้วย แต่ไม่เอาแบบน้ำซุป อยากมีผักอยู่ในชิ้นเดียวกัน"
        )
        snack_intent = retrieval_constraints.interpret(snack_query)
        self.assertNotIn("ซุป", snack_intent.kinds)
        self.assertIn("ซุป", snack_intent.excluded)
        snack_key = "dataset/MenuFusion.md::คาราเกะต้มยำกุ้ง"
        self.assertNotIn("ซุป", self.engine.evidence_by_key[snack_key].kinds)
        snack = self.search(snack_query)
        self.assertEqual(snack[0]["recipe_name"], "คาราเกะต้มยำกุ้ง")

        pasta_query = "อยากได้พาสต้ารสต้มยำที่มีทั้งเส้นกับแป้งห่อไส้กุ้ง ไม่เอาต้มยำน้ำข้นราดข้าว"
        pasta_intent = retrieval_constraints.interpret(pasta_query)
        self.assertNotIn("ซุป", pasta_intent.kinds)
        pasta = self.search(pasta_query)
        self.assertEqual(pasta[0]["recipe_name"], "Pasta Tom Yum with Ravioli Shrimp Mousse")

    def test_negated_joak_is_removed_from_the_requested_recipe_kinds(self):
        query = "อยากได้เมนูนิ่ม ๆ ที่ไม่ใช่โจ๊ก"
        intent = retrieval_constraints.interpret(query)
        self.assertIn("ข้าวต้ม", intent.excluded)
        self.assertFalse({"ซุป", "ข้าวต้ม"} & intent.kinds)
        names = [recipe["recipe_name"] for recipe in self.search(query)]
        self.assertNotIn("โจ๊กหมู", names[:5])
        self.assertNotIn("โจ๊กหมูสับเห็ดหอม", names[:5])
        self.assertNotIn("ปูนิ่มผัดผงกะหรี่", names[:5])

    def test_structured_kind_can_retrieve_source_synonyms_without_shared_token(self):
        result = self.search("อยากลองอาหารอินเดียที่ไม่ใช่แกงไก่")
        names = [recipe["recipe_name"] for recipe in result]
        self.assertIn("พาเนียร์บัตเตอร์มาซาลา", names)
        self.assertTrue(all("แกงไก่" not in name for name in names))

    def test_experimental_dish_method_does_not_promote_a_fried_garlic_side_step(self):
        with patch.dict(
            os.environ,
            RETRIEVAL_EXPERIMENT_BODY_WEIGHT="adaptive",
            RETRIEVAL_EXPERIMENT_COVERAGE="1",
            RETRIEVAL_EXPERIMENT_DISH_METHOD="1",
        ):
            api.retrieve_cached.cache_clear()
            try:
                names = [
                    recipe["recipe_name"]
                    for recipe in self.search(
                        "จะทำของทอดแบ่งเพื่อน อยากให้มีผักในชิ้นนั้นด้วย ไม่เอากุ้งกับปลาหมึก แล้วก็ไม่มีเตาอบ"
                    )
                ]
            finally:
                api.retrieve_cached.cache_clear()
        self.assertIn("ปอเปี๊ยะทอด", names[:5])
        self.assertNotIn("แกงผักไสซายีสไตล์สินธี", names[:3])

    def test_book_categories_map_to_filter_types(self):
        self.assertEqual(api.recipe_meal_type({"source_section": "อาหารว่าง"}), "ของทานเล่น")
        self.assertEqual(api.recipe_meal_type({"source_section": "อาหารจานหลัก"}), "อาหารคาว")


if __name__ == "__main__":
    unittest.main()
