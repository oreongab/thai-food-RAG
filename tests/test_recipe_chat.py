"""Offline API regression scenarios using the actual recipe index."""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from food_rag.chat import conversation, preferences
from food_rag.search import constraints as retrieval_constraints
from food_rag.api import app as api
from food_rag.llm.grounded_chat import MissingRecipeCitation, answer_from_recipes


class RecipeChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(os.environ, RETRIEVAL_MODE="lexical", RETRIEVAL_WEB_MODE="lexical", RETRIEVAL_DENSE_BACKEND="local",
                             OPENTYPHOON_API_KEY="", HF_HUB_OFFLINE="1")
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.client = TestClient(api.app)
        cls.addClassCleanup(cls.client.close)
        cls.engine, cls.docs = api.catalog()
        api.retrieve_cached.cache_clear()

    def setUp(self):
        self.state = {}

    def say(self, question, **other):
        response = self.client.post("/api/chat", json={"question": question, **self.state, **other})
        self.assertEqual(response.status_code, 200, response.text)
        reply = response.json()
        self.state = {"context": reply["context"], "pending": reply["pending"]}
        for source in reply["citations"]:
            self.assertIn(source["id"], self.docs)
            self.assertEqual(self.docs[source["id"]]["title"], source["recipe_name"])
        return reply

    def search(self, q, **params):
        response = self.client.get("/api/search", params={"q": q, **params})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["results"]

    def test_recommendation_uses_grounded_provider_when_configured(self):
        class Provider:
            def generate(self, messages):
                self.messages = messages
                return {"text": "ลองทำเมนูจากสูตรที่พบครับ [S1]", "model": "mock-model"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertEqual(reply["model"], "mock-model")
        self.assertTrue(reply["citations"])
        self.assertIn(reply["citations"][0]["recipe_name"], provider.messages[-1]["content"])
        self.assertIn("[S1]", reply["answer"])

    def test_general_question_uses_llm_with_recent_history_without_recipe_citations(self):
        class Provider:
            def generate(self, messages):
                self.messages = messages
                return {"text": '{"route":"general","answer":"เมืองหลวงของญี่ปุ่นคือโตเกียวครับ"}',
                        "model": "mock-general-model"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            response = self.client.post("/api/chat", json={
                "question": "เมืองหลวงของญี่ปุ่นคืออะไร",
                "history": [{"question": "คุยเรื่องประเทศญี่ปุ่น", "answer": "ได้ครับ"}],
            })
        self.assertEqual(response.status_code, 200, response.text)
        reply = response.json()
        self.assertEqual(reply["answer"], "เมืองหลวงของญี่ปุ่นคือโตเกียวครับ")
        self.assertEqual(reply["model"], "mock-general-model")
        self.assertEqual(reply["citations"], [])
        self.assertEqual(provider.messages[-3]["content"], "คุยเรื่องประเทศญี่ปุ่น")
        self.assertEqual(provider.messages[-2]["content"], "ได้ครับ")

    def test_general_router_can_delegate_recipe_requests_to_rag(self):
        class Provider:
            def generate(self, messages):
                return {"text": '{"route":"recipe"}', "model": "mock-router"}

        self.assertIsNone(api.route_or_answer_general("ขอสูตรไข่เจียว", [], Provider()))

    def test_recommendation_rejects_unverified_substitution(self):
        class Provider:
            def generate(self, messages):
                return {"text": "ใช้ไข่อย่างเดียวพอ ใช้น้ำมันแทนเนยได้ [S1]", "model": "mock-model"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertIsNone(reply["model"])
        self.assertNotIn("แทนเนย", reply["answer"])
        self.assertTrue(reply["citations"])

    def test_recommendation_rejects_unverified_ingredient_sufficiency(self):
        class Provider:
            def generate(self, messages):
                return {"text": "ใช้วัตถุดิบหลักที่มีครบคือไข่และหมูสับ [S1]", "model": "mock-model"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่กับหมูสับ ทำอะไรกินดี")
        self.assertIsNone(reply["model"])
        self.assertNotIn("มีครบ", reply["answer"])
        self.assertTrue(reply["citations"])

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
        for text, ingredient in (("ไม่ใส่ไข่", "ไข่"), ("ไม่กินหมู", "หมู"),
                                 ("งดปลา", "ปลา"), ("กินกุ้งไม่ได้", "กุ้ง")):
            with self.subTest(text=text):
                _, avoid, _, _ = preferences.food_terms(text, preferences.ChatContext())
                self.assertIn(ingredient, avoid)

    def test_egg_form_request_keeps_egg_in_chat(self):
        reply = self.say("อยากได้ไข่ตุ๋นแบบมีผัก ไม่ใช่ไข่ล้วน ๆ")
        self.assertNotIn("ไข่", reply["context"]["avoid"])
        self.assertTrue(reply["citations"])

    def test_one_recommendation_and_grounded_followups(self):
        first, = self.say("มีไข่ ทำอะไรกินดี")["citations"]
        amount = self.say("ใช้ไข่กี่ฟอง")
        self.assertIn("ไข่ 3 ฟอง", amount["answer"])
        self.say("ขอบคุณ")
        method = self.say("แล้วทำยังไง")
        self.assertEqual(method["citations"][0]["id"], first["id"])
        self.assertIn(first["instructions"].splitlines()[-1], method["answer"])
        self.assertIn("ไม่ได้ระบุเวลารวม", self.say("ใช้เวลากี่นาที")["answer"])
        self.assertIn("ไม่ได้ระบุจำนวนเสิร์ฟ", self.say("กินได้กี่คน")["answer"])
        self.assertNotEqual(self.say("มีเมนูอื่นไหม")["citations"][0]["id"], first["id"])

    def test_capabilities_answer_does_not_start_a_random_recipe_or_lose_context(self):
        first, = self.say("มีไข่ ทำอะไรกินดี")["citations"]
        reply = self.say("คุณช่วยอะไรได้บ้าง")
        self.assertEqual(reply["kind"], "answer")
        self.assertFalse(reply["citations"] or reply["choices"])
        self.assertIn("วัตถุดิบ", reply["answer"])
        following = self.say("เมนูนี้ทำอย่างไร")
        self.assertEqual(following["citations"][0]["id"], first["id"])

    def test_missing_ingredients(self):
        self.say("มีไข่ ทำอะไรกินดี")
        answer = self.say("ต้องซื้ออะไรเพิ่ม")["answer"]
        self.assertIn("เนย", answer)
        self.assertNotIn("ไข่ 3 ฟอง", answer)
        self.say("ขอสูตรไข่คน")
        self.assertEqual(self.say("ต้องซื้ออะไรเพิ่ม")["pending"], "pantry")
        self.assertIn("เนย", self.say("ไข่กับนม")["answer"])

    def test_explicit_count_and_clarification_remembers_question(self):
        recipes = self.say("มีไข่ ทำอะไรกินดี ขอ ๒ เมนู")["citations"]
        self.assertEqual(len(recipes), 2)
        self.assertEqual(self.say("ทำยังไง")["pending"], "recipe")
        selected = self.say("สอง")
        self.assertEqual(selected["citations"][0]["id"], recipes[1]["id"])
        self.assertIn(recipes[1]["instructions"].splitlines()[0], selected["answer"])
        self.assertEqual(self.say("สูตรที่ห้า")["kind"], "clarify")

    def test_recipe_name_answers_clarifying_question(self):
        self.assertEqual(self.say("ขอส่วนผสม")["kind"], "clarify")
        reply = self.say("ไข่คน")
        self.assertIn("ไข่ 3 ฟอง", reply["answer"])
        self.assertIn("ไข่คน", reply["answer"])

    def test_more_does_not_drop_constraints_or_repeat(self):
        first = self.say("มีไข่ ทำอะไรกินดี")
        second = self.say("แล้วไม่ทอดได้ไหม")
        self.assertIn("ทอด", second["context"]["avoid"])
        self.assertEqual(second["context"]["topic"], first["context"]["topic"])
        third = self.say("มีเมนูอื่นไหม")
        self.assertIn("ทอด", third["context"]["avoid"])
        self.assertFalse({r["id"] for r in second["citations"]} & {r["id"] for r in third["citations"]})
        for reply in (second, third):
            self.assertEqual(reply["kind"], "answer")
            self.assertFalse(self.engine.evidence_by_key[reply["citations"][0]["recipe_key"]].violations({"ทอด"}))

    def test_not_spicy_is_preserved_without_switching_to_soft_food(self):
        first = self.say("มีไข่ทำอะไรดี")
        refined = self.say("แล้วไม่เผ็ดได้ไหม")
        another = self.say("มีเมนูอื่นไหม")
        self.assertFalse(first["context"]["avoid_spicy"])
        for reply in (refined, another):
            self.assertTrue(reply["context"]["avoid_spicy"])
            self.assertIsNone(reply["context"]["meal"])
            for source in reply["citations"]:
                body = self.docs[source["id"]]["body"]
                self.assertIsNone(conversation.CHILI_SEASONING.search(body))
                self.assertNotIn("เผ็ด", body)

    def test_not_spicy_keeps_the_requested_dish(self):
        reply = self.say("ขอข้าวผัดไข่ไม่เผ็ด")
        self.assertTrue(reply["context"]["avoid_spicy"])
        self.assertIsNone(reply["context"]["meal"])
        self.assertEqual(reply["citations"][0]["recipe_name"], "ข้าวผัดไข่")
        self.state = {}
        reply = self.say("มีไข่ทำอะไรดีไม่กินเผ็ด")
        self.assertTrue(reply["context"]["avoid_spicy"])
        self.assertIsNone(reply["context"]["meal"])
        for source in reply["citations"]:
            self.assertIsNone(conversation.CHILI_SEASONING.search(self.docs[source["id"]]["body"]))

    def test_unknown_and_contradictory_requests(self):
        for text in ("ดาวอังคารห่างจากโลกเท่าไหร่", "มีคริปโตไนต์กับยูนิคอร์น ทำอะไรกินดี",
                     "ขอเมนูผัดที่ใช้ดินสอกับยางลบ", "ทำอะไรกินดี"):
            with self.subTest(text=text):
                reply = self.say(text)
                self.assertEqual(reply["kind"], "clarify")
                self.assertFalse(reply["citations"] or reply["alternatives"])

    def test_unknown_allergy_then_context_isolation(self):
        self.assertEqual(self.say("แพ้อาหาร")["pending"], "meal")
        self.assertEqual(self.say("กุ้ง")["context"]["allergens"], ["กุ้ง"])
        self.assertEqual(self.say("มีไข่ ทำอะไรกินดี")["context"]["allergens"], ["กุ้ง"])
        self.state = {}
        reply = self.say("ทำยังไง")
        self.assertFalse(reply["citations"] or reply["context"]["allergens"])

    def test_time_budget_uses_total_and_requires_consent_to_relax(self):
        limit = conversation.TIME_LIMIT.search("ไม่เกิน 10 นาที")
        self.assertFalse(conversation.fits_time("ต้ม 3 นาที พัก 5 นาที", limit))
        self.assertFalse(conversation.fits_time("เวลารวม 5–15 นาที", limit))
        self.assertTrue(conversation.fits_time("เวลารวม 5–10 นาที", limit))
        reply = self.say("อยากได้เมนูไข่ภายใน 1 นาที")
        self.assertFalse(reply["citations"])
        self.assertEqual(reply["pending"], "relax_time")
        self.assertEqual(self.say("ได้")["kind"], "answer")

    def test_search_count_category_and_source(self):
        results = self.search("มีไข่ ทำอะไรกินดี", top_k=12, category="สูตรอาหารไทย")
        self.assertEqual(len(results), 12)
        self.assertTrue(all(r["category"] == "สูตรอาหารไทย" for r in results))
        for r in results:
            self.assertIn(r["recipe_name"], self.client.get(r["source_url"]).text)
        self.assertEqual(self.client.get("/api/recipes/not-present/source").status_code, 404)

    def test_hybrid_excludes_dense_results_from_another_category(self):
        category = "สูตรอาหารไทย"
        question = "มีไข่ ทำอะไรกินดี"
        lexical = self.engine.retrieve_latest_recipes(question, category=category)
        lexical_keys = {row["recipe_key"] for row in lexical}
        other = next(document for document in self.engine.documents
                     if document["category"] != category and document["recipe_key"] not in lexical_keys)
        dense = [{"recipe_key": other["recipe_key"], "score": 0.99}]
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"):
            with patch.object(self.engine, "search_dense", return_value=dense):
                with patch.object(self.engine, "encode_query", return_value=[0]):
                    api.retrieve_cached.cache_clear()
                    results = self.search(question, top_k=20, category=category)
        self.assertTrue(results)
        self.assertTrue(all(row["category"] == category for row in results))
        self.assertNotIn(other["recipe_key"], [row["recipe_key"] for row in results])

    def test_focused_paraphrases_and_count_consistency(self):
        phrases = ("ขอเมนูผัดที่ใช้กุยช่ายกับถั่วงอก", "มีถั่วงอกกับกุยช่าย เอาไปผัดอะไรได้บ้าง",
                   "ผัดอะไรได้บ้างถ้ามีกุยช่ายกับถั่วงอก")
        def ids(q):
            return [r["id"] for r in self.search(q)]
        expected = ids(phrases[0])
        self.assertGreaterEqual(len(expected), 2)
        for phrase in phrases:
            self.assertEqual(ids(phrase), expected)
        self.assertEqual(ids(phrases[0] + " ขอ ๒ สูตร"), expected[:2])

    def test_pantry_exact_matches_stay_first_and_support_reversed_order(self):
        question = "มีเต้าหู้กับกระเทียม ทำอะไรกินดี"
        result = self.search(question)
        self.assertTrue(result)
        self.assertEqual([r["id"] for r in result], [r["id"] for r in self.search("มีกระเทียมกับเต้าหู้ ทำอะไรกินดี")])
        self.assertTrue(all("เต้าหู้" in r["ingredients"] and "กระเทียม" in r["ingredients"] for r in result))
        self.assertEqual(self.say(question)["citations"][0]["id"], result[0]["id"])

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
        self.assertTrue(any(not matched for matched in exact_matches),
                        "เมื่อสูตรที่ใช้วัตถุดิบครบมีน้อย ควรเก็บสูตรเกี่ยวข้องบางส่วนไว้ในอันดับถัดไป")

    def test_structured_kind_can_retrieve_source_synonyms_without_shared_token(self):
        result = self.search("อยากลองอาหารอินเดียที่ไม่ใช่แกงไก่")
        names = [recipe["recipe_name"] for recipe in result]
        self.assertIn("พาเนียร์บัตเตอร์มาซาลา", names)
        self.assertTrue(all("แกงไก่" not in name for name in names))

    def test_broth_and_cuisine_phrases_use_source_backed_recipe_signals(self):
        korean = self.search("เพื่อนจะมากินข้าว อยากทำของทอดแนวเกาหลี รสหวาน ๆ เผ็ด ๆ")
        self.assertEqual(korean[0]["recipe_name"], "ไก่ทอดซอสเกาหลี")
        brothy = self.search("อยากได้กับข้าวน้ำ ๆ ทำหม้อเดียวไว้แบ่งกันทั้งบ้าน")
        self.assertIn("สุกี้น้ำไก่", [recipe["recipe_name"] for recipe in brothy])
        soft_rice = self.search("ช่วงนี้ไม่อยากเคี้ยวเยอะ อยากได้ข้าวแบบมีน้ำซดด้วย")
        soft_names = [recipe["recipe_name"] for recipe in soft_rice]
        self.assertIn("ข้าวต้มปลา", soft_names[:5])
        self.assertIn("โจ๊กหมู", soft_names[:5])

    def test_rice_texture_request_is_not_parsed_as_a_rice_ban(self):
        question = "อยากกินข้าวเละ ๆ ตอนเช้า ไม่เอาข้าวเป็นเม็ดในน้ำ"
        intent = retrieval_constraints.interpret(question)
        self.assertNotIn("ข้าว", intent.excluded)
        self.assertIn("โจ๊ก", intent.kinds)
        names = [recipe["recipe_name"] for recipe in self.search(question)]
        self.assertEqual(names[0], "โจ๊กหมู")

        pantry_intent = retrieval_constraints.interpret("มีข้าวสวยกับปลา ทำอะไรกินดี")
        self.assertIn("ข้าว", pantry_intent.ingredients)

    def test_experimental_dish_method_does_not_promote_a_fried_garlic_side_step(self):
        with patch.dict(os.environ, RETRIEVAL_EXPERIMENT_BODY_WEIGHT="adaptive",
                        RETRIEVAL_EXPERIMENT_COVERAGE="1", RETRIEVAL_EXPERIMENT_DISH_METHOD="1"):
            api.retrieve_cached.cache_clear()
            try:
                names = [recipe["recipe_name"] for recipe in self.search(
                    "จะทำของทอดแบ่งเพื่อน อยากให้มีผักในชิ้นนั้นด้วย ไม่เอากุ้งกับปลาหมึก แล้วก็ไม่มีเตาอบ")]
            finally:
                api.retrieve_cached.cache_clear()
        self.assertIn("ปอเปี๊ยะทอด", names[:5])
        self.assertNotIn("แกงผักไสซายีสไตล์สินธี", names[:3])

    def test_tom_yum_flavor_does_not_force_soup_ranking(self):
        snack_query = "อยากทำกุ้งให้หยิบกินเล่น ได้กลิ่นต้มยำด้วย แต่ไม่เอาแบบน้ำซุป อยากมีผักอยู่ในชิ้นเดียวกัน"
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
        self.assertEqual(names[0], "ออส่วน (แบบนิ่ม)")
        self.assertNotIn("ปูนิ่มผัดผงกะหรี่", names[:5])

    def test_comparison_when_provider_is_unavailable(self):
        reply = self.say("เปรียบเทียบไข่ต้มกับไข่ดาว")
        self.assertEqual([r["recipe_name"] for r in reply["citations"]], ["ไข่ต้ม", "ไข่ดาว"])
        self.assertIn("[S1]", reply["answer"])
        self.assertIn("[S2]", reply["answer"])

    def test_why_and_comparison_use_the_previous_sources(self):
        self.say("มีไข่ ทำอะไรกินดี")
        self.assertIn("ใช้ไข่ที่คุณบอกว่ามี", self.say("ทำไมถึงแนะนำ")["answer"])
        pair = self.say("มีไข่ ทำอะไรกินดี 2 เมนู")["citations"]
        compared = self.say("สองสูตรนี้ต่างกันยังไง")
        self.assertEqual([r["id"] for r in compared["citations"]], [r["id"] for r in pair])

    def test_bad_citation_and_uncertain_answer(self):
        class BadProvider:
            def generate(self, messages):
                return {"text": "คำตอบ [S9]"}
        document = next(iter(self.docs.values()))
        with self.assertRaises(MissingRecipeCitation):
            answer_from_recipes("เทียบสูตร", [document], BadProvider())
        with patch.object(api.TyphoonChat, "from_env", return_value=BadProvider()):
            reply = self.say("เปรียบเทียบไข่ต้มกับไข่ดาว")
            self.assertIsNone(reply["model"])
            self.assertNotIn("[S9]", reply["answer"])
            self.assertEqual(len(reply["citations"]), 2)

    def test_comparison_only_renders_selected_source_lines(self):
        class Selector:
            def generate(self, messages):
                return {"text": '{"S1":[2],"S2":[3]}', "model": "test-selector"}
        with patch.object(api.TyphoonChat, "from_env", return_value=Selector()):
            reply = self.say("เปรียบเทียบไข่ต้มกับไข่ดาว")
        self.assertEqual(reply["model"], "test-selector")
        for card, pick in zip(reply["citations"], (2, 3), strict=True):
            lines = [line for line in card["instructions"].splitlines() if line.strip()]
            self.assertIn(lines[pick - 1], reply["answer"])

    def test_generated_measurements_must_exist_in_the_source(self):
        class InventedTime:
            def generate(self, messages):
                return {"text": "ทอดในน้ำมัน 160–180°C นาน 3–5 นาที [S1]", "model": "test"}
        document = next(doc for doc in self.docs.values() if doc["title"] == "ไข่ดาว")
        with self.assertRaises(MissingRecipeCitation):
            answer_from_recipes("ทอดอย่างไร", [document], InventedTime())

    def test_spoken_connectors_and_named_ingredient_question(self):
        reply = self.say("มีเต้าหู้กับกระเทียมอยู่ เอามาทำอะไรดี")
        self.assertEqual(len(reply["citations"]), 1)
        self.assertIn("เต้าหู้", reply["citations"][0]["ingredients"])
        reply = self.say("ไข่คนต้องเตรียมอะไรบ้าง")
        self.assertIn("ไข่ 3 ฟอง", reply["answer"])

    def test_validation_and_health(self):
        self.assertEqual(self.client.get("/api/health").json()["retrieval_mode"], "lexical")
        self.assertEqual(self.client.post("/api/chat", json={"question": "   "}).status_code, 422)
        self.assertEqual(self.client.get("/api/search", params={"q": "ไข่", "top_k": 21}).status_code, 422)
