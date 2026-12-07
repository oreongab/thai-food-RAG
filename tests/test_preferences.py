"""Tests for allergen checks, dietary preferences, and general substitution behavior."""

import os
import unittest
from unittest.mock import patch

from food_rag.chat import conversation, preferences
from food_rag.search import engine as search_engine


class PreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(
            os.environ,
            RETRIEVAL_MODE="lexical",
            OPENTYPHOON_API_KEY="",
            HF_HUB_OFFLINE="1",
        )
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.engine = search_engine

    def test_form_restrictions_do_not_ban_the_ingredient(self):
        examples = (
            ("อยากได้ไข่ตุ๋นแบบมีผัก ไม่ใช่ไข่ล้วน ๆ", "ไข่"),
            ("ไม่ชอบผักเป็นชิ้น อยากได้ซุปปั่น", "ผัก"),
            ("ไม่เอาเนื้อสัตว์เป็นชิ้น", "เนื้อสัตว์"),
        )
        for text, ingredient in examples:
            with self.subTest(text=text):
                cleaned, avoid, _, _ = preferences.food_terms(text, preferences.ChatContext())
                self.assertNotIn(ingredient, avoid)
                self.assertIn(ingredient, cleaned)

    def test_explicit_ingredient_bans_still_apply(self):
        for text, ingredient in (
            ("ไม่ใส่ไข่", "ไข่"),
            ("ไม่กินหมู", "หมู"),
            ("งดปลา", "ปลา"),
            ("กินกุ้งไม่ได้", "กุ้ง"),
        ):
            with self.subTest(text=text):
                _, avoid, _, _ = preferences.food_terms(text, preferences.ChatContext())
                self.assertIn(ingredient, avoid)

    def test_multiple_allergens_are_preserved_and_block_detected_ingredients(self):
        _, _, allergens, unknown = preferences.food_terms(
            "แพ้กุ้งและนม อยากได้เมนูไข่", preferences.ChatContext()
        )
        self.assertEqual(set(allergens), {"กุ้ง", "นม"})
        self.assertFalse(unknown)
        context = preferences.ChatContext(allergens=allergens)
        for ingredient in ("กุ้ง", "กะปิ", "นม", "เนย"):
            document = next(
                doc
                for doc in self.engine.documents
                if ingredient in self.engine.recipe_sections(doc)[0]
            )
            self.assertTrue(preferences.conflicts(self.engine, document, context))

    def test_optional_ingredient_substitution_from_recipe_text(self):
        optional_milk_doc = next(
            doc
            for doc in self.engine.documents
            if "ไข่คน" in doc["title"] and "ไม่บังคับ" in doc["body"]
        )
        note = preferences.substitution(
            self.engine,
            optional_milk_doc,
            "ไม่มีนม ใช้อะไรแทนได้บ้าง",
            preferences.ChatContext(),
        )
        self.assertIsNotNone(note)
        self.assertIn("ไม่บังคับ", note)

        # Required ingredients without an optional marker do not produce a substitution note.
        non_optional = {
            "title": "แกงจืดเต้าหู้หมูสับ",
            "body": "### ส่วนผสม\n- เต้าหู้ไข่ 1 หลอด\n- หมูสับ 100 กรัม\n### วิธีปรุง\nต้มจนสุก",
            "category": "สูตรอาหารไทย",
            "meal_type": "อาหารคาว",
        }
        self.assertIsNone(
            preferences.substitution(
                self.engine,
                non_optional,
                "แพ้ไข่ ใช้อะไรแทนเต้าหู้ไข่",
                preferences.ChatContext(allergens=["ไข่"]),
            )
        )

    def test_time_budget_uses_total(self):
        limit = conversation.TIME_LIMIT.search("ไม่เกิน 10 นาที")
        self.assertFalse(conversation.fits_time("ต้ม 3 นาที พัก 5 นาที", limit))
        self.assertFalse(conversation.fits_time("เวลารวม 5–15 นาที", limit))
        self.assertTrue(conversation.fits_time("เวลารวม 5–10 นาที", limit))

    def test_soft_and_mild_meal_options_honor_allergens(self):
        context = preferences.ChatContext(meal="soft", allergens=["ไข่"])
        options = preferences.meal_options(self.engine, None, "", context, None)
        for key, _ in options[:10]:
            doc = self.engine.documents_by_key[key]
            self.assertFalse(preferences.conflicts(self.engine, doc, context))


if __name__ == "__main__":
    unittest.main()
