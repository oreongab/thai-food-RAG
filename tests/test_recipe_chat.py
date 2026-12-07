"""Offline API regression scenarios using the actual recipe index."""

import os
import json
import re
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from food_rag.chat import conversation, preferences
from food_rag.search import constraints as retrieval_constraints
from food_rag.api import app as api
from food_rag.llm import prompts
from food_rag.llm.grounded_chat import MissingRecipeCitation, answer_from_recipes, conversational_recipe_answer


def model_answer(messages, answer="ลองสูตรนี้ครับ", labels=("S1",), model="mock"):
    prompt = messages[-1]["content"]
    evidence = []
    for label in labels:
        match = re.search(r"\[" + re.escape(label) + r"\] ([^\n]+)\n(.*?)(?=\n\n\[S\d+\]|$)", prompt, re.S)
        if match:
            numbered = re.search(r"^([0-9]+):\s*\S", match.group(2), re.M)
            if numbered:
                evidence.append({"source": label, "line": int(numbered.group(1))})
    return {"text": json.dumps({"answer": answer, "sources": list(labels), "evidence": evidence},
                               ensure_ascii=False), "model": model}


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

    def test_named_recipe_and_variant_rank_as_distinct_titles(self):
        for question, expected in (
            ("ขอวิธีทำกะเพราหมูสับ", "ผัดกะเพราหมูสับ"),
            ("ขอวิธีทำผัดกะเพราหมูสับ", "ผัดกะเพราหมูสับ"),
            ("ขอวิธีทำกะเพราหมูสับไข่เค็ม", "กะเพราหมูสับไข่เค็ม"),
        ):
            with self.subTest(question=question):
                self.assertEqual(self.search(question)[0]["recipe_name"], expected)

    def test_named_recipe_method_uses_matching_source_without_model_calls(self):
        with patch.object(api.TyphoonChat, "from_env", side_effect=AssertionError("unexpected LLM call")):
            reply = self.say("ขอวิธีทำผัดกะเพราหมูสับ")
        self.assertEqual(reply["citations"][0]["recipe_name"], "ผัดกะเพราหมูสับ")
        self.assertNotIn("ไข่เค็ม", reply["answer"])
        self.assertIn("หมูสับ", reply["answer"])

    def test_allergy_answer_removes_unverified_absence_claim(self):
        class Provider:
            def generate(self, messages):
                return model_answer(messages, "เมนูนี้ไม่มีส่วนประกอบจากกุ้ง")

        documents = [{"title": "เมนูตัวอย่าง", "body": "ส่วนผสม\n- ไข่\nวิธีทำ\nต้มไข่"}]
        answer = conversational_recipe_answer(
            "แพ้กุ้ง", [], documents, Provider(), require_evidence=True,
            allergy_sensitive=True, allergen_patterns=["กุ้ง"],
        )
        self.assertNotIn("ไม่มีส่วนประกอบจากกุ้ง", answer["text"])

    def test_health_answer_removes_unverified_patient_suitability_claims(self):
        class Provider:
            def generate(self, messages):
                return model_answer(
                    messages,
                    "ไข่ต้มเหมาะกับคนป่วยเพราะโปรตีนสูงและย่อยง่าย\n"
                    "ต้มไข่ 9-10 นาทีแล้วแช่น้ำเย็นทันที",
                )

        doc = {"title": "ไข่ต้ม", "body": "วิธีทำ\nต้มไข่ 9-10 นาทีแล้วแช่น้ำเย็นทันที"}
        result = conversational_recipe_answer(
            "มีเมนูแนะนำสำหรับคนป่วยไหม", [], [doc], Provider(),
            require_evidence=True, health_sensitive=True,
        )
        self.assertNotRegex(result["text"], r"เหมาะกับคนป่วย|โปรตีนสูง|ย่อยง่าย")
        self.assertIn("9-10 นาที", result["text"])

    def test_response_source_limit_tracks_requested_recipe_count(self):
        self.assertEqual(api.response_source_limit("มีไข่ทำอะไรได้บ้าง"), 3)
        self.assertEqual(api.response_source_limit("ขอ 5 เมนูไข่"), 5)

    def test_clear_pantry_request_skips_router_but_still_uses_grounded_model(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                self.assert_is_not_router(messages)
                return model_answer(messages, "ลองสูตรนี้ครับ")

            def assert_is_not_router(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    raise AssertionError("unexpected router call")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            result = self.say("มีไข่ทำอะไรกินดี")
        self.assertTrue(result["citations"])
        self.assertTrue(provider.calls)
        self.assertIn("สูตรอ้างอิงที่ค้นพบ", provider.calls[0][-1]["content"])
        self.assertEqual(len(provider.calls), 1)

    def test_pantry_recommendation_does_not_show_model_invented_steps(self):
        recipe = next(doc for doc in self.engine.documents if doc["title"] == "ไข่คน")

        class Provider:
            def generate(self, messages):
                return model_answer(messages, "ตีพริกไทยรวมกับไข่ก่อนปรุง")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", return_value=[(recipe["recipe_key"], "mock")]):
            result = self.say("มีไข่ทำอะไรกินดี")
        self.assertEqual(result["citations"][0]["recipe_name"], "ไข่คน")
        self.assertNotIn("ตีพริกไทย", result["answer"])
        self.assertIn(result["answer"], recipe["body"])

    def test_simple_recommendation_uses_selected_source_intro(self):
        recipe = next(doc for doc in self.engine.documents if doc["title"] == "ไข่ต้ม")

        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return {"text": '{"route":"search","query":"เมนูง่าย","search_type":"simple"}',
                            "model": "mock"}
                return model_answer(messages, "วิธีทำที่โมเดลแต่งเอง")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), \
             patch.object(api, "find_documents", return_value=[(recipe["recipe_key"], "mock")]):
            result = self.say("อยากได้เมนูทำง่ายๆใช้วัตถุดิบน้อยๆ")
        self.assertEqual(provider.calls, 2)
        self.assertEqual(result["citations"][0]["recipe_name"], "ไข่ต้ม")
        self.assertIn(result["answer"], recipe["body"])
        self.assertNotIn("วิธีทำที่โมเดลแต่งเอง", result["answer"])

    def test_pantry_shortcut_leaves_complex_requests_to_router(self):
        for question in ("มีไข่แต่ชอบเผ็ด ทำอะไรกินดี", "มีไข่ทำเมนูง่ายๆ", "มีไข่ทำอะไรไม่อ้วน"):
            with self.subTest(question=question):
                turn = api.prepare_chat_turn(api.ChatInput(question=question))
                self.assertIsNone(api.first_turn_recipe_search(turn))

    def test_named_recipe_nutrition_falls_back_to_grounded_search_when_router_fails(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if len(self.calls) <= 2:
                    return {"text": "not valid JSON", "model": "mock-model"}
                return model_answer(
                    messages,
                    "ข้อมูลในสูตรยังไม่พอประเมินผลต่อน้ำหนัก เพราะไม่ระบุปริมาณต่อมื้อ",
                    model="mock-model",
                )

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), patch.object(
            api, "find_documents", return_value=()
        ):
            reply = self.say("ไข่ดาวอ้วนไหม")

        self.assertTrue(reply["citations"])
        self.assertIn("ปริมาณ", reply["answer"])
        self.assertEqual(reply["model"], "mock-model")
        self.assertTrue(any("สูตรอ้างอิงที่ค้นพบ" in message[-1]["content"] for message in provider.calls))

    def test_recommendation_uses_grounded_provider_when_configured(self):
        class Provider:
            def generate(self, messages):
                self.messages = messages
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": json.dumps({"route": "search", "query": "เมนูไข่", "needs_nutrition": False}), "model": "mock-model"}
                return model_answer(messages, "ลองทำเมนูจากสูตรที่พบครับ", model="mock-model")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertEqual(reply["model"], "mock-model")
        self.assertTrue(reply["citations"])
        self.assertIn(reply["citations"][0]["recipe_name"], provider.messages[-1]["content"])
        self.assertNotIn("[S1]", reply["answer"])

    def test_invalid_model_output_falls_back_to_retrieved_recipe_titles(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"ไข่"}', "model": "mock"}
                return {"text": "not valid JSON", "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertTrue(reply["citations"])
        self.assertTrue(all(card["recipe_name"] in reply["answer"] for card in reply["citations"]))
        self.assertNotIn("ผู้ช่วยตอบคำถามไม่สำเร็จ", reply["answer"])

    def test_review_retries_when_model_returns_too_many_sources(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                labels = [f"S{i}" for i in range(1, 7)] if len(self.calls) == 1 else ["S1"]
                return {"text": json.dumps({"answer": "ลองสูตรนี้ครับ", "sources": labels}), "model": "mock"}

        provider = Provider()
        documents = [{"title": f"สูตร {i}", "body": "ไข่และน้ำ"} for i in range(6)]
        answer = conversational_recipe_answer("ขอสูตรไข่", [], documents, provider)
        self.assertEqual([label for label, _ in answer["sources"]], ["S1"])
        self.assertEqual(len(provider.calls), 2)
        self.assertIn("ไม่เกิน 5 รหัส", provider.calls[-1][-1]["content"])

    def test_answer_review_repairs_a_non_json_draft_without_an_extra_call(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if len(self.calls) == 1:
                    return {"text": "สูตรนี้ใช้น้ำมัน แต่ไม่ได้ระบุปริมาณ จึงยังสรุปเรื่องน้ำหนักไม่ได้", "model": "mock-draft"}
                if len(self.calls) == 2:
                    return {"text": json.dumps({
                        "answer": "สูตรระบุให้ใช้น้ำมัน แต่ไม่ได้บอกปริมาณหรือขนาดมื้อ จึงยังประเมินสูตรนี้เฉพาะเจาะจงไม่ได้ คุณช่วยบอกปริมาณที่ใช้ได้ไหมครับ",
                        "sources": ["S1"],
                    }, ensure_ascii=False), "model": "mock-review"}
                raise AssertionError("unexpected prompt")

        provider = Provider()
        result = conversational_recipe_answer(
            "ไข่ดาวอ้วนไหม", [], [{"title": "ไข่ดาว", "body": "วัตถุดิบ:\n- ไข่\n- น้ำมันพืช"}], provider,
        )
        self.assertEqual(len(provider.calls), 2)
        self.assertIn("กรุณาส่ง JSON ใหม่", provider.calls[1][-1]["content"])
        self.assertEqual([label for label, _ in result["sources"]], ["S1"])
        self.assertIn("ยังประเมินสูตรนี้เฉพาะเจาะจงไม่ได้", result["text"])

    def test_recommendation_uses_source_ingredients_without_unrequested_steps(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock"}
                return {"text": '{"answer":"วิธีทำ: ใส่เครื่องปรุงที่ไม่มีในสูตร","sources":["S1"]}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ทำอะไรกินดี")
        self.assertNotIn("เครื่องปรุงที่ไม่มีในสูตร", reply["answer"])
        self.assertTrue(reply["citations"])
        self.assertTrue(all(card["recipe_name"] in reply["answer"] for card in reply["citations"]))

    def test_uncited_recommendation_is_not_shown_as_a_recipe(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock"}
                return {"text": '{"answer":"ลองสูตรที่ไม่มีหลักฐานนี้ครับ","sources":[]}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ทำอะไรกินดี")
        self.assertNotIn("สูตรที่ไม่มีหลักฐานนี้", reply["answer"])
        self.assertTrue(reply["citations"])
        self.assertLessEqual(len(reply["citations"]), 3)
        self.assertTrue(all(card["recipe_name"] in reply["answer"] for card in reply["citations"]))

    def test_recommendation_hides_missing_quantity_notes_but_keeps_other_information(self):
        answer = api.display_ingredients("- น้ำ (ไม่ระบุปริมาณ)\n- ผัก (เป็นทางเลือก; ไม่ระบุปริมาณ)")
        self.assertNotIn("ไม่ระบุปริมาณ", answer)
        self.assertIn("ผัก (เป็นทางเลือก)", answer)

    def test_recommendation_keeps_allergy_disclosure(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"เมนูไข่","needs_nutrition":false}', "model": "mock"}
                return model_answer(messages, "สูตรนี้ครับ")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ทำอะไรกินดี", context={"allergens": ["กุ้ง"]})
        self.assertTrue(reply["citations"])
        self.assertIn(preferences.ALLERGY_DISCLOSURE, reply["answer"])

    def test_review_retries_invalid_source_list(self):
        class Provider:
            def __init__(self):
                self.reviews = 0

            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock"}
                if 'คุณตรวจคำตอบ' in messages[0]['content']:
                    self.reviews += 1
                    if self.reviews == 1:
                        return {"text": '{"answer":"สูตรนี้ครับ","sources":["S999"]}', "model": "mock"}
                return model_answer(messages, "สูตรนี้ครับ")

        provider = Provider()
        with patch.object(api, "first_turn_recipe_search", return_value=None), \
             patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("มีไข่ทำอะไรกินดี")
        self.assertEqual(provider.reviews, 3)
        self.assertTrue(reply["citations"])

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

    def test_patient_menu_request_is_retrieved_even_if_router_says_general(self):
        class Provider:
            pass

        def answer(request, context, question, provider, decision):
            self.assertEqual(decision["route"], "search")
            self.assertEqual(decision["query"], "มีเมนูแนะนำสำหรับคนป่วยมั้ย")
            self.assertEqual(context.meal, "mild")
            return api.remembered_reply(context, "คำตอบจากสูตร", kind="answer")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "plan_conversation", return_value={
                 "route": "general", "answer": "คำตอบที่ไม่มีหลักฐาน", "model": "mock",
                 "context_mode": "new",
             }), \
             patch.object(api, "review_general_route", side_effect=AssertionError("ต้องไม่ถามซ้ำ")), \
             patch.object(api, "conversational_reply", side_effect=answer):
            response = self.client.post("/api/chat", json={
                "question": "มีเมนูแนะนำสำหรับคนป่วยมั้ย",
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["answer"], "คำตอบจากสูตร")

    def test_patient_menu_request_clears_unrequested_adaptation_route(self):
        class Provider:
            pass

        def answer(request, context, question, provider, decision):
            self.assertEqual(decision["route"], "search")
            self.assertFalse(decision["needs_adaptation"])
            self.assertFalse(decision["needs_nutrition"])
            self.assertEqual(decision["query"], "มีเมนูแนะนำสำหรับคนป่วยมั้ย")
            return api.remembered_reply(context, "คำตอบจากสูตร", kind="answer")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "plan_conversation", return_value={
                 "route": "search", "query": "อาหารสำหรับผู้ป่วย", "model": "mock",
                 "needs_adaptation": True, "needs_nutrition": True,
                 "context_mode": "new",
             }), \
             patch.object(api, "conversational_reply", side_effect=answer):
            response = self.client.post("/api/chat", json={
                "question": "มีเมนูแนะนำสำหรับคนป่วยมั้ย",
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["answer"], "คำตอบจากสูตร")

    def test_patient_meal_followup_keeps_search_and_health_context(self):
        class Provider:
            pass

        def answer(request, context, question, provider, decision):
            self.assertEqual(decision["route"], "search")
            self.assertTrue(decision["preserve_health_context"])
            self.assertEqual(context.meal, "mild")
            return api.remembered_reply(context, "เมนูจากสูตร", kind="answer")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "plan_conversation", return_value={
                 "route": "general", "answer": "คำตอบทั่วไป", "model": "mock",
                 "context_mode": "continue",
             }), \
             patch.object(api, "review_general_route", side_effect=AssertionError("ต้องค้นต่อ")), \
             patch.object(api, "conversational_reply", side_effect=answer):
            response = self.client.post("/api/chat", json={
                "question": "ขอเป็นมื้ออาหาร",
                "context": {"meal": "mild"},
                "history": [{"question": "มีเมนูแนะนำสำหรับคนป่วยมั้ย", "answer": "ไข่ต้ม"}],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["answer"], "เมนูจากสูตร")

    def test_health_route_does_not_guess_a_disease_specific_diet(self):
        turn = api.prepare_chat_turn(api.ChatInput(question="มีเมนูสำหรับผู้ป่วยโรคไตไหม"))
        self.assertIsNone(api.health_recipe_search(turn))

    def test_conversation_uses_retrieved_titles_after_unsupported_quantity(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock-model"}
                return {"text": '{"answer":"ใช้ไข่ 999 ฟอง","sources":["S1"]}', "model": "mock-model"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertIsNone(reply["model"])
        self.assertTrue(reply["citations"])
        self.assertNotIn("999", reply["answer"])
        self.assertTrue(all(card["recipe_name"] in reply["answer"] for card in reply["citations"]))

    def test_conversation_uses_retrieved_titles_after_unknown_source(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock-model"}
                return {"text": '{"answer":"เมนูนี้เหมาะครับ","sources":["S999"]}', "model": "mock-model"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่กับหมูสับ ทำอะไรกินดี")
        self.assertIsNone(reply["model"])
        self.assertTrue(reply["citations"])
        self.assertTrue(all(card["recipe_name"] in reply["answer"] for card in reply["citations"]))

    def test_conversation_followup_uses_previous_source_and_history(self):
        class Provider:
            def __init__(self):
                self.messages = []

            def generate(self, messages):
                self.messages.append(messages)
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"followup","query":"วัตถุดิบทดแทน","needs_adaptation":true}', "model": "mock"}
                return {"text": '{"answer":"ลองปรับส่วนผสมได้ครับ [S1]","sources":["S1"]}', "model": "mock"}

        first, = self.say("มีไข่ ทำอะไรกินดี")["citations"]
        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("ไม่มีส่วนผสมนั้น ใช้อะไรแทนได้บ้าง", history=[
                {"question": "มีไข่ ทำอะไรกินดี", "answer": first["recipe_name"]}
            ])
        self.assertEqual(reply["citations"][0]["id"], first["id"])
        self.assertNotIn("[S1]", reply["answer"])
        self.assertIn(first["recipe_name"], provider.messages[-1][-1]["content"])
        self.assertTrue(any(m['content'] == first['recipe_name'] for m in provider.messages[-1]))

    def test_method_followup_reads_source_without_generation(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"followup","query":"วิธีทำ","needs_adaptation":false}', "model": "mock"}
                raise AssertionError("explicit source detail should not require another model call")

        first, = self.say("มีไข่ ทำอะไรกินดี")["citations"]
        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("เมนูนี้ทำอย่างไร")
        self.assertEqual(reply["citations"][0]["id"], first["id"])
        self.assertIn(first["instructions"].splitlines()[-1], reply["answer"])

    def test_optional_missing_ingredient_uses_recipe_source_without_llm_answer_calls(self):
        recipe_key = next(key for key, doc in self.engine.documents_by_key.items()
                          if "ไข่คน" in doc["title"] and "ไม่บังคับ" in doc["body"])

        class Provider:
            def __init__(self):
                self.route_calls = 0
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    self.route_calls += 1
                    if self.route_calls == 1:
                        return {"text": '{"route":"search","query":"ไข่คน","needs_nutrition":false}',
                                "model": "mock"}
                    return {"text": '{"route":"followup","query":"ใช้อะไรแทนนม"}', "model": "mock"}
                if "คุณเป็นผู้ช่วยทำอาหาร" in messages[0]["content"]:
                    return model_answer(messages, "ลองเมนูนี้ครับ")
                if "คุณตรวจคำตอบผู้ช่วย" in messages[0]["content"]:
                    return model_answer(messages, "ลองเมนูนี้ครับ")
                raise AssertionError("unexpected prompt")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), \
             patch.object(api, "find_documents", return_value=[(recipe_key, 1.0)]):
            first = self.say("ขอสูตรไข่คน")
            reply = self.say("ไม่มีนม ใช้อะไรแทนได้บ้าง")

        self.assertEqual(first["citations"][0]["recipe_name"], "ไข่คน")
        self.assertIn("สูตร ไข่คน ระบุว่าส่วนนี้ไม่บังคับ", reply["answer"])
        self.assertEqual(reply["citations"][0]["recipe_name"], "ไข่คน")
        self.assertEqual(provider.route_calls, 2)
        self.assertEqual(len(provider.calls), 4)

    def test_abstract_nutrition_question_uses_general_knowledge_without_recipe_search(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    self.router_prompt = messages[0]["content"]
                    return {"text": '{"route":"general"}', "model": "mock-general"}
                if 'ตรวจคำถามล่าสุด' in messages[0]['content']:
                    self.review_prompt = messages[0]["content"]
                    return {"text": json.dumps({
                        "route": "general",
                        "answer": "ปริมาณและวิธีปรุงมีผลต่อพลังงานในมื้ออาหารครับ",
                    }, ensure_ascii=False), "model": "mock-review"}
                raise AssertionError("คำถามทั่วไปไม่ควรเรียกการค้นหรือสร้างคำตอบจากสูตร")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), \
             patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            reply = self.say("อาหารมีผลต่อน้ำหนักอย่างไร")
        retrieve.assert_not_called()
        self.assertFalse(reply["citations"])
        self.assertIn("ปริมาณและวิธีปรุง", reply["answer"])
        self.assertNotIn("คลังสูตร", reply["answer"])
        self.assertNotIn("ธรรมชาติ", reply["answer"])
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[0][-1]["content"], "อาหารมีผลต่อน้ำหนักอย่างไร")
        self.assertEqual(provider.calls[1][-1]["content"], "อาหารมีผลต่อน้ำหนักอย่างไร")
        self.assertIn('"answer"', prompts.CHAT_ROUTE_REVIEW_PROMPT)
        self.assertIn("ความรู้ทั่วไปของ LLM", provider.router_prompt)
        self.assertIn("ไม่อ้างสูตรในคลัง", provider.review_prompt)
        self.assertIn('อย่าจัดอาหารว่า "อ้วน" หรือ "ไม่อ้วน" แบบตายตัว', prompts.CHAT_ROUTER_PROMPT)
        self.assertIn("ปริมาณต่อมื้อ วิธีปรุง", prompts.CHAT_ROUTER_PROMPT)
        self.assertNotIn("ธรรมชาติ", prompts.CHAT_ROUTER_PROMPT)
        self.assertNotIn("ธรรมชาติ", prompts.CHAT_ROUTE_REVIEW_PROMPT)
        self.assertIn("ห้ามแนะนำเมนูหรือสูตรที่ไม่ได้ค้นจากคลัง", prompts.CHAT_ROUTE_REVIEW_PROMPT)
        self.assertIn("ผลขึ้นกับภาพรวมอาหาร ปริมาณ และวิธีปรุง", prompts.CHAT_ROUTER_PROMPT)

    def test_specific_recipe_nutrition_with_missing_amounts_asks_for_details(self):
        recipe_key = next(key for key, doc in self.engine.documents_by_key.items()
                          if "ไข่ดาว" in doc["title"])
        answer = ("ไข่ดาวอาจมีแนวโน้มทำให้อ้วนได้หากบริโภคมากเกินไปหรือปรุงด้วยน้ำมันจำนวนมาก "
                  "แต่ขึ้นอยู่กับปริมาณน้ำมันที่ใช้ในการทอดและขนาดมื้ออาหาร ซึ่งสูตรบางสูตรระบุว่า "
                  "ใช้น้ำมันพืชสำหรับทอด แต่ไม่ได้ระบุปริมาณชัดเจน จึงประเมินไม่ได้ว่าเมนูนี้จะทำให้อ้วนหรือไม่ "
                  "หากต้องการทราบวิธีทำหรือปริมาณน้ำมันที่ใช้ สามารถสอบถามเพิ่มเติมได้เลยครับ")

        class Provider:
            def __init__(self):
                self.prompts = []

            def generate(self, messages):
                system = messages[0]["content"]
                self.prompts.append(system)
                if "แยกคำขอล่าสุด" in system:
                    payload = {"route": "general"}
                elif "คุณเป็นผู้ช่วยทำอาหาร" in system:
                    return model_answer(messages, answer, model="mock-recipe-nutrition")
                elif "คุณตรวจคำตอบผู้ช่วย" in system:
                    return model_answer(messages, answer, model="mock-recipe-nutrition-review")
                else:
                    raise AssertionError("unexpected prompt in recipe-specific nutrition flow")
                return {"text": json.dumps(payload, ensure_ascii=False), "model": "mock-router"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), \
             patch.object(api, "find_documents", return_value=[(recipe_key, 1.0)]) as retrieve:
            reply = self.say("ไข่ดาวอ้วนไหม")

        retrieve.assert_called_once()
        self.assertEqual(retrieve.call_args.args[1], "ไข่ดาวอ้วนไหม")
        self.assertEqual(len(provider.prompts), 3)
        self.assertTrue(reply["citations"])
        self.assertIn("ไม่ได้ระบุปริมาณชัดเจน", reply["answer"])
        self.assertNotRegex(reply["answer"], r"\d+\s*(?:kcal|แคลอรี|กิโลแคลอรี|กรัมโปรตีน|กรัมไขมัน)")
        self.assertNotIn("[S1]", reply["answer"])
        self.assertIn("ถามผู้ใช้ถึงรายละเอียดที่ขาด", prompts.CHAT_ANSWER_PROMPT)
        self.assertIn("ถามรายละเอียดที่ขาด", prompts.CHAT_REVIEW_PROMPT)

    def test_recipe_request_misrouted_as_general_still_searches(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"general","answer":"ลองเมนูที่ไม่มีหลักฐาน"}', "model": "mock"}
                if 'ตรวจคำถามล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"เมนูไข่"}', "model": "mock"}
                return model_answer(messages, "ลองสูตรที่ค้นพบครับ")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            reply = self.say("มีไข่ทำอะไรกินดี")
        retrieve.assert_called_once()
        self.assertTrue(reply["citations"])
        self.assertNotIn("ไม่มีหลักฐาน", reply["answer"])

    def test_route_review_recovers_a_drink_request_without_menu_keyword(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"general","answer":"ลองชงดูก็ได้"}', "model": "mock"}
                if 'ตรวจคำถามล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"เครื่องดื่มน้ำผึ้งมะนาว"}', "model": "mock"}
                return model_answer(messages)

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            reply = self.say("มีน้ำผึ้งกับมะนาว ชงอะไรได้บ้าง")
        self.assertEqual(retrieve.call_args.args[1], "มีน้ำผึ้งกับมะนาว ชงอะไรได้บ้าง")
        self.assertTrue(reply["citations"])

    def test_general_question_can_mention_menu_without_triggering_search(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"general","answer":"เมนูคือรายการอาหารครับ"}', "model": "mock"}
                return {"text": '{"route":"general","answer":"เมนูคือรายการอาหารครับ"}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents") as retrieve:
            reply = self.say("คำว่าเมนูหมายถึงอะไร")
        retrieve.assert_not_called()
        self.assertEqual(reply["answer"], "เมนูคือรายการอาหารครับ")
        self.assertFalse(reply["citations"])

    def test_general_chat_without_provider_does_not_return_random_recipe(self):
        reply = self.say("วันนี้รู้สึกเหงาจัง")
        self.assertFalse(reply["citations"])
        self.assertIn("ยังไม่ได้ตั้งค่า", reply["answer"])

    def test_router_accepts_optional_nutrition_flag(self):
        class Provider:
            def __init__(self):
                self.routes = 0

            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    self.routes += 1
                    if self.routes == 1:
                        return {"text": '{"route":"search","query":"ไข่"}', "model": "mock"}
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock"}
                return model_answer(messages)

        provider = Provider()
        with patch.object(api, "first_turn_recipe_search", return_value=None), \
             patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("มีไข่ทำอะไรกินดี")
        self.assertEqual(provider.routes, 1)
        self.assertTrue(reply["citations"])

    def test_followup_infers_adaptation_when_router_omits_flag(self):
        class Provider:
            def generate(self, messages):
                return {"text": '{"route":"followup","query":"ใช้อะไรแทนนม"}', "model": "mock"}

        decision = api.plan_conversation("แต่ไม่มีนม ใช้อะไรแทนได้บ้าง", [], Provider())
        self.assertEqual(decision["route"], "followup")
        self.assertTrue(decision["needs_adaptation"])

    def test_general_chat_is_not_blocked_by_previous_medical_context(self):
        class Provider:
            def generate(self, messages):
                return {"text": '{"route":"general","answer":"ยินดีครับ"}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("ขอบคุณครับ", context={"meal": "swallowing"})
        self.assertEqual(reply["answer"], "ยินดีครับ")
        self.assertFalse(reply["citations"])

    def test_more_recipes_excludes_previously_shown_before_candidate_limit(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"เมนูไข่","needs_nutrition":false,"exclude_previous":true}',
                            "model": "mock"}
                return model_answer(messages)

        first, = self.say("มีไข่ ทำอะไรกินดี")["citations"]
        first_key = self.docs[first["id"]]["recipe_key"]
        second_key = next(key for key in self.engine.documents_by_key if key != first_key)
        hits = [(first_key, 'test'), (second_key, 'test')]
        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", return_value=hits) as retrieve:
            reply = self.say("ขอเมนูใหม่อีกหน่อย")
        self.assertEqual(retrieve.call_args.args[3], 100)
        self.assertEqual(reply["citations"][0]["recipe_key"], second_key)

    def test_first_turn_misclassified_followup_searches_original_question(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"followup","query":"วิธีทำ","needs_adaptation":false}', "model": "mock"}
                return model_answer(messages, "ดูจากสูตรนี้ครับ")

        with patch.object(api, "matching_recipe_titles", return_value=[]), \
             patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            reply = self.say("ไข่เจียวหมูสับทำยังไง")
        self.assertEqual(retrieve.call_args.args[1], "ไข่เจียวหมูสับทำยังไง")
        self.assertTrue(reply["citations"])

    def test_ambiguous_followup_without_prior_recipe_does_not_search_randomly(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"followup","query":"วิธีทำ","needs_adaptation":false}', "model": "mock"}
                return {"text": '{"answer":"หมายถึงสูตรไหนครับ","sources":[]}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents") as retrieve:
            reply = self.say("เมนูนี้ทำยังไง")
        retrieve.assert_not_called()
        self.assertFalse(reply["citations"])

    def test_adaptation_retries_unsupported_proportions(self):
        class Provider:
            def __init__(self):
                self.reviews = 0

            def generate(self, messages):
                prompt = messages[0]['content']
                if 'คุณตรวจคำตอบ' in prompt:
                    self.reviews += 1
                    if self.reviews == 1:
                        return {"text": '{"answer":"ใช้น้ำในปริมาณเท่ากับสูตร","sources":["S1"]}', "model": "mock"}
                return {"text": '{"answer":"อาจลองใช้น้ำแทนได้ครับ","sources":["S1"]}', "model": "mock"}

        provider = Provider()
        reply = conversational_recipe_answer(
            "ไม่มีนม ใช้อะไรแทนได้บ้าง", [], [{"title": "สูตรไข่", "body": "วัตถุดิบ: ไข่"}],
            provider, adaptation=True,
        )
        self.assertEqual(provider.reviews, 2)
        self.assertNotIn("ปริมาณเท่ากับ", reply["text"])
        self.assertEqual([label for label, _ in reply["sources"]], ["S1"])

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

    def test_multiple_allergens_are_preserved_and_block_detected_ingredients(self):
        _, _, allergens, unknown = preferences.food_terms("แพ้กุ้งและนม อยากได้เมนูไข่", preferences.ChatContext())
        self.assertEqual(set(allergens), {"กุ้ง", "นม"})
        self.assertFalse(unknown)
        context = preferences.ChatContext(allergens=allergens)
        for ingredient in ("กุ้ง", "กะปิ", "นม", "เนย"):
            document = next(doc for doc in self.engine.documents if ingredient in self.engine.recipe_sections(doc)[0])
            self.assertTrue(preferences.conflicts(self.engine, document, context))

    def test_time_budget_uses_total_and_requires_consent_to_relax(self):
        limit = conversation.TIME_LIMIT.search("ไม่เกิน 10 นาที")
        self.assertFalse(conversation.fits_time("ต้ม 3 นาที พัก 5 นาที", limit))
        self.assertFalse(conversation.fits_time("เวลารวม 5–15 นาที", limit))
        self.assertTrue(conversation.fits_time("เวลารวม 5–10 นาที", limit))
        reply = self.say("อยากได้เมนูไข่ภายใน 1 นาที")
        self.assertFalse(reply["citations"])
        self.assertEqual(reply["pending"], "relax_time")
        self.assertEqual(self.say("ได้")["kind"], "answer")

    def test_chat_with_time_limit_requires_recorded_total_time(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                return {"text": json.dumps({"route": "search", "query": "เมนูไข่ภายใน 1 นาที",
                                           "needs_nutrition": False}), "model": "mock"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("อยากได้เมนูไข่ภายใน 1 นาที")
        self.assertEqual(reply["pending"], "relax_time")
        self.assertFalse(reply["citations"])
        self.assertIn("เวลารวม", reply["answer"])
        self.assertEqual(provider.calls, 1)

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
        candidates = api.simple_recipe_candidates(self.engine, None, None)
        complexities = [api.recipe_complexity(self.engine, self.engine.documents_by_key[key])
                        for key, _ in candidates]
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
            "instructions": "ตั้งหม้อใส่น้ำแล้วรอให้น้ำเดือด\nจากนั้นใส่ไข่ลงไปต้มจนสุกเต็มที่\n"
                            "ยกไข่ขึ้นจากหม้อแล้วนำไปแช่ในน้ำเย็น\nปอกเปลือกไข่ออกก่อนจัดเสิร์ฟ",
        }
        more_ingredients = {"ingredients": "- a\n- b\n- c\n- d", "instructions": "ต้มไข่"}
        one_long_paragraph = {
            "ingredients": "- a\n- b\n- c",
            "instructions": "ปอกเปลือกแล้วฝานแช่น้ำปูนใส ลอกออก ฝานรังเมล็ดและยาง ใส่น้ำตาลเคี่ยวจนเหนียว ห้ามคนและเอียงกระทะให้น้ำตาลทั่ว",
        }
        threshold = api.recipe_complexity(engine, baseline)
        self.assertEqual(threshold[0], 3)
        self.assertEqual(threshold[2], len("".join(baseline["instructions"].split())))
        self.assertGreater(threshold[1], 0)
        self.assertTrue(api.is_structurally_simpler(engine, fewer_steps, threshold))
        self.assertFalse(api.is_structurally_simpler(engine, more_steps, threshold))
        self.assertFalse(api.is_structurally_simpler(engine, more_ingredients, threshold))
        self.assertFalse(api.is_structurally_simpler(engine, one_long_paragraph, threshold))

    def test_retrieval_discards_candidates_that_are_not_structurally_simpler(self):
        ranked = sorted(
            (doc for doc in self.engine.documents if api.recipe_complexity(self.engine, doc)),
            key=lambda doc: api.recipe_complexity(self.engine, doc),
        )
        previous = ranked[len(ranked) // 2]
        baseline = api.recipe_complexity(self.engine, previous)
        fewer_steps = next(doc for doc in ranked if api.is_structurally_simpler(self.engine, doc, baseline))
        more_steps = next(doc for doc in ranked if not api.is_structurally_simpler(self.engine, doc, baseline)
                          and doc is not previous)
        with patch.object(api, "retrieve_cached", return_value=(
            (more_steps["recipe_key"], "mock"), (fewer_steps["recipe_key"], "mock"),
        )):
            results = api.find_documents(self.engine, "สูตรง่าย", top_k=10,
                                         simpler_than=api.recipe_complexity(self.engine, previous))
        self.assertEqual([key for key, _ in results], [fewer_steps["recipe_key"]])

    def test_simple_hybrid_retrieves_dense_when_lexical_is_empty(self):
        doc = self.engine.documents[0]
        dense = [{"recipe_key": doc["recipe_key"], "score": 0.9}]
        with patch.object(self.engine, "retrieve_latest_recipes", return_value=[]), \
             patch.object(self.engine, "quick_recipe_lookup", return_value=None), \
             patch.object(self.engine, "encode_query", return_value=[0]), \
             patch.object(self.engine, "search_dense", return_value=dense) as search:
            keys = api.guarded_hybrid(self.engine, "เมนูง่าย", simple=True)
        search.assert_called_once()
        self.assertIn(doc["recipe_key"], keys)

    def test_generated_answer_requires_exact_evidence_from_cited_source(self):
        class Provider:
            def __init__(self, quote):
                self.quote = quote

            def generate(self, messages):
                return {"text": json.dumps({"answer": "ลองสูตรนี้", "sources": ["S1"],
                                           "evidence": [{"source": "S1", "quote": self.quote}]},
                                          ensure_ascii=False), "model": "mock"}

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- ไข่ไก่สองฟอง\nวิธีทำ\nต้มในน้ำเดือด"}]
        answer = conversational_recipe_answer("อยากได้อาหาร", [], docs, Provider("ไข่ไก่สองฟอง"),
                                               require_evidence=True)
        self.assertEqual(answer["text"], "ลองสูตรนี้")
        from food_rag.llm.grounded_chat import ChatError
        with self.assertRaises(ChatError):
            conversational_recipe_answer("อยากได้อาหาร", [], docs, Provider("ส่วนผสมที่ไม่มี"),
                                           require_evidence=True)

    def test_evidence_line_must_exist_in_its_cited_source(self):
        class Provider:
            def __init__(self, line):
                self.line = line

            def generate(self, messages):
                return {"text": json.dumps({"answer": "ลองสูตรนี้", "sources": ["S1"],
                                            "evidence": [{"source": "S1", "line": self.line}]},
                                           ensure_ascii=False), "model": "mock"}

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- ไข่\nวิธีทำ\nต้มในน้ำ"}]
        answer = conversational_recipe_answer("ขอเมนู", [], docs, Provider(2), require_evidence=True)
        self.assertEqual(answer["text"], "ลองสูตรนี้")
        from food_rag.llm.grounded_chat import ChatError
        with self.assertRaises(ChatError):
            conversational_recipe_answer("ขอเมนู", [], docs, Provider(999), require_evidence=True)

    def test_unsupported_short_time_claim_is_removed(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = "เมนูนี้ใช้เวลาไม่นาน" if self.calls == 1 else "สูตรระบุไข่และน้ำ"
                return {"text": json.dumps({"answer": answer, "sources": ["S1"],
                                            "evidence": [{"source": "S1", "quote": "ไข่ไก่สองฟอง"}]},
                                           ensure_ascii=False), "model": "mock"}

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- ไข่ไก่สองฟอง\nวิธีทำ\nต้มในน้ำ"}]
        provider = Provider()
        answer = conversational_recipe_answer("ขอเมนู", [], docs, provider, require_evidence=True)
        self.assertEqual(provider.calls, 2)
        self.assertNotIn("ไม่นาน", answer["text"])

    def test_unsupported_negative_long_time_claim_is_removed(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = "ทำง่ายและไม่ต้องใช้เวลานาน" if self.calls == 1 else "สูตรระบุไข่และน้ำ"
                return {"text": json.dumps({"answer": answer, "sources": ["S1"],
                                            "evidence": [{"source": "S1", "quote": "ไข่ไก่สองฟอง"}]},
                                           ensure_ascii=False), "model": "mock"}

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- ไข่ไก่สองฟอง\nวิธีทำ\nต้มในน้ำ"}]
        provider = Provider()
        answer = conversational_recipe_answer("ขอเมนู", [], docs, provider, require_evidence=True)
        self.assertEqual(provider.calls, 2)
        self.assertNotIn("ใช้เวลานาน", answer["text"])

    def test_allergy_safety_assurance_is_removed_before_returning(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = ("สูตรนี้ปลอดภัยสำหรับผู้แพ้กุ้ง" if self.calls == 1
                          else "สูตรระบุไข่ โปรดตรวจฉลากและการปนเปื้อน")
                return model_answer(messages, answer)

        docs = [{"title": "ตัวอย่าง", "body": "ส่วนผสม\n- ไข่\nวิธีทำ\nต้มในน้ำ"}]
        provider = Provider()
        answer = conversational_recipe_answer("แพ้กุ้ง", [], docs, provider,
                                               require_evidence=True, allergy_sensitive=True)
        self.assertEqual(provider.calls, 2)
        self.assertNotIn("ปลอดภัยสำหรับผู้แพ้", answer["text"])

    def test_allergen_absence_claim_is_removed_instead_of_inferred(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = "สูตรนี้ไม่มีส่วนผสมของนม" if self.calls == 1 else "สูตรมีไก่และผัก"
                return model_answer(messages, answer)

        docs = [{"title": "สูตรตัวอย่าง", "body": "ส่วนผสม\n- ไก่\n- ผัก\nวิธีทำ\nต้มในน้ำ"}]
        provider = Provider()
        result = conversational_recipe_answer("แพ้นม ขอเมนูไก่", [], docs, provider,
                                               require_evidence=True, allergy_sensitive=True,
                                               allergen_patterns=[preferences.ALLERGENS["นม"]])
        self.assertEqual(provider.calls, 2)
        self.assertNotIn("ไม่มีส่วนผสมของนม", result["text"])

    def test_unsupported_no_equipment_claim_is_removed(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = "สูตรนี้ไม่ต้องใช้เตาหรือกระทะ" if self.calls == 1 else "สูตรระบุให้ต้มน้ำ"
                return model_answer(messages, answer)

        docs = [{"title": "ตัวอย่าง", "body": "ส่วนผสม\n- ไข่\nวิธีทำ\nต้มน้ำให้เดือดแล้วปิดไฟ"}]
        provider = Provider()
        result = conversational_recipe_answer("แนะนำเมนู", [], docs, provider, require_evidence=True)
        self.assertEqual(provider.calls, 2)
        self.assertNotIn("ไม่ต้องใช้เตา", result["text"])

    def test_generic_claim_that_no_equipment_is_needed_is_removed(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = ("สูตรนี้ไม่ต้องใช้อุปกรณ์หรือเทคนิคซับซ้อน"
                          if self.calls == 1 else "สูตรระบุให้ต้มน้ำ")
                return model_answer(messages, answer)

        docs = [{"title": "ตัวอย่าง", "body": "ส่วนผสม\n- ไข่\nวิธีทำ\nต้มน้ำให้เดือดแล้วปิดไฟ"}]
        provider = Provider()
        result = conversational_recipe_answer("แนะนำเมนูง่าย", [], docs, provider, require_evidence=True)
        self.assertEqual(provider.calls, 2)
        self.assertNotIn("ไม่ต้องใช้อุปกรณ์", result["text"])

    def test_exact_source_line_skips_second_model_call_but_paraphrase_does_not(self):
        class Provider:
            def __init__(self, answer):
                self.answer = answer
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                return model_answer(messages, self.answer)

        line = "เมนูตัวอย่างมีไข่ไก่และผักเป็นส่วนผสมหลัก"
        docs = [{"title": "สูตรตัวอย่าง", "body": "เกริ่นนำ\n" + line + "\nส่วนผสม\n- ไข่ไก่\n- ผัก"}]
        exact = Provider(line)
        answer = conversational_recipe_answer("ขอเมนู", [], docs, exact, require_evidence=True)
        self.assertEqual(exact.calls, 1)
        self.assertEqual(answer["text"], line)
        changed = Provider("เมนูตัวอย่างมีไข่ไก่ ผัก และข้าวเป็นส่วนผสมหลัก")
        conversational_recipe_answer("ขอเมนู", [], docs, changed, require_evidence=True)
        self.assertEqual(changed.calls, 2)

    def test_exact_source_line_does_not_bypass_allergy_safety_check(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                text = ("สูตรนี้ปลอดภัยสำหรับผู้แพ้กุ้งอย่างแน่นอน" if self.calls == 1
                        else "สูตรตัวอย่างมีไข่ไก่และผักเป็นส่วนผสมหลัก")
                return model_answer(messages, text)

        docs = [{"title": "สูตรตัวอย่าง", "body": "สูตรนี้ปลอดภัยสำหรับผู้แพ้กุ้งอย่างแน่นอน\n"
                 "สูตรตัวอย่างมีไข่ไก่และผักเป็นส่วนผสมหลัก\nส่วนผสม\n- ไข่ไก่\n- ผัก"}]
        provider = Provider()
        result = conversational_recipe_answer("แพ้กุ้ง ขอเมนู", [], docs, provider,
                                               require_evidence=True, allergy_sensitive=True)
        self.assertGreaterEqual(provider.calls, 2)
        self.assertNotIn("ปลอดภัยสำหรับผู้แพ้", result["text"])

    def test_allergy_recommendation_uses_focused_prompt_and_verified_sources(self):
        class Provider:
            def __init__(self):
                self.messages = []

            def generate(self, messages):
                self.messages.append(messages)
                return model_answer(messages, "สูตรนี้มีไข่และผัก")

        docs = [{"title": "สูตรตัวอย่าง", "body": "ส่วนผสม\n- ไข่\n- ผัก\nวิธีทำ\nต้มในน้ำ"}]
        provider = Provider()
        result = conversational_recipe_answer("แพ้กุ้ง แนะนำเมนูไข่", [], docs, provider,
                                               require_evidence=True, allergy_sensitive=True)
        self.assertEqual(len(provider.messages), 2)
        for messages in provider.messages:
            self.assertIn("ข้อความเรื่องภูมิแพ้ใช้คัดสูตรแล้ว", messages[0]["content"])
            self.assertNotIn("คำถามโภชนาการทั่วไป", messages[0]["content"])
        self.assertEqual(result["sources"][0][1]["title"], "สูตรตัวอย่าง")

    def test_review_sees_only_selected_source_before_answer_is_returned(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                answer = "ไข่แดงเยิ้ม" if len(self.calls) == 1 else "สูตรระบุให้ต้มจนสุกเต็มที่"
                return {"text": json.dumps({"answer": answer, "sources": ["S1"],
                                            "evidence": [{"source": "S1", "quote": "ต้มจนสุกเต็มที่"}]},
                                           ensure_ascii=False), "model": "mock"}

        docs = [{"title": "สูตรที่หนึ่ง", "body": "วิธีทำ\nต้มจนสุกเต็มที่"},
                {"title": "สูตรที่สอง", "body": "วิธีทำ\nทอดให้ไข่แดงเยิ้ม"}]
        provider = Provider()
        answer = conversational_recipe_answer("ขอสูตร", [], docs, provider, require_evidence=True)
        self.assertEqual(len(provider.calls), 2)
        review_prompt = provider.calls[1][-1]["content"]
        self.assertIn("สูตรที่หนึ่ง", review_prompt)
        self.assertNotIn("สูตรที่สอง", review_prompt)
        self.assertNotIn("ไข่แดงเยิ้ม", review_prompt)
        self.assertNotIn("ไข่แดงเยิ้ม", answer["text"])

    def test_long_candidates_do_not_hide_the_last_recipe_from_model(self):
        class Provider:
            def generate(self, messages):
                self.prompt = messages[-1]["content"]
                return model_answer(messages, "สูตรที่เลือก", labels=("S20",))

        docs = [{"title": f"ตัวอย่างสูตร {i}", "body": "ส่วนผสมที่มีหลักฐาน " + "x" * 2000}
                for i in range(1, 21)]
        provider = Provider()
        result = conversational_recipe_answer("ขอสูตร", [], docs, provider, require_evidence=True)
        self.assertIn("[S20] ตัวอย่างสูตร 20", provider.prompt)
        self.assertEqual(result["sources"][0][1]["title"], "ตัวอย่างสูตร 20")

    def test_meal_type_filter_combines_with_category_and_isolated_cache(self):
        for meal_type in ("อาหารคาว", "ของหวาน", "เครื่องเคียง", "เครื่องดื่ม", "ของทานเล่น"):
            with self.subTest(meal_type=meal_type):
                results = self.search("ขอเมนูง่ายๆ", top_k=10,
                                      category="สูตรอาหารไทย", meal_type=meal_type, search_type="simple")
                self.assertTrue(results)
                self.assertTrue(all(row["meal_type"] == meal_type and row["category"] == "สูตรอาหารไทย"
                                    for row in results))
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
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"), \
             patch.object(self.engine, "encode_query", return_value=[0]), \
             patch.object(self.engine, "search_dense", return_value=[]):
            api.retrieve_cached.cache_clear()
            results = self.search(question, top_k=3)
        self.assertEqual([row["recipe_key"] for row in results], expected)

    def test_filter_options_report_catalog_coverage_for_category(self):
        response = self.client.get("/api/filters", params={"category": "MenuFusion"})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["total"], 30)
        self.assertEqual(data["meal_type_counts"]["อาหารคาว"], 10)
        self.assertEqual(data["meal_type_counts"]["ของทานเล่น"], 10)
        self.assertEqual(data["meal_type_counts"]["เครื่องดื่ม"], 10)
        self.assertEqual(data["meal_type_counts"]["ของหวาน"], 0)

    def test_find_documents_filters_meal_type_before_applying_top_k(self):
        valid = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "อาหารคาว")
        invalid = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "เครื่องดื่ม")
        hits = ((invalid["recipe_key"], "dense"), (valid["recipe_key"], "lexical"))
        with patch.object(api, "retrieve_cached", return_value=hits), \
             patch.object(api, "matching_recipe_titles", return_value=[]):
            result = api.find_documents(self.engine, "คำถามค้นทั่วไป", top_k=1, meal_type="อาหารคาว")
        self.assertEqual(result, ((valid["recipe_key"], "lexical"),))

    def test_recipe_source_honors_meal_type(self):
        doc = next(doc for doc in self.docs.values() if api.recipe_meal_type(doc) == "ของหวาน")
        request = api.ChatInput(question="วิธีทำ", recipe_id=api.recipe_id(doc), meal_type="เครื่องดื่ม")
        self.assertEqual(api.recipe_sources(request, self.docs, "วิธีทำ"), [])

    def test_cooking_oil_and_oyster_sauce_exclusions_are_distinct(self):
        self.assertIn("น้ำมัน", retrieval_constraints.interpret("ขออาหารไม่ใช้น้ำมัน").excluded)
        self.assertEqual(retrieval_constraints.interpret("ไม่ใส่น้ำมันหอย").excluded, frozenset({"น้ำมันหอย"}))
        oil = retrieval_constraints.recipe_evidence({"title": "ตัวอย่าง", "body": "## ส่วนผสม\n- น้ำมันพืช\n## วิธีทำ\nใส่น้ำมัน"})
        oyster = retrieval_constraints.recipe_evidence({"title": "ตัวอย่าง", "body": "## ส่วนผสม\n- น้ำมันหอย\n## วิธีทำ\nปรุงรส"})
        self.assertTrue(oil.violations(frozenset({"น้ำมัน"})))
        self.assertFalse(oyster.violations(frozenset({"น้ำมัน"})))
        self.assertTrue(oyster.violations(frozenset({"น้ำมันหอย"})))
        results = self.search("อยากทำอาหารโดยไม่ใช้น้ำมัน", top_k=5)
        self.assertTrue(results)
        self.assertTrue(all(not self.engine.evidence_by_key[row["recipe_key"]].violations(frozenset({"น้ำมัน"}))
                            for row in results))

    def test_named_recipe_answer_cannot_claim_recipe_without_citation(self):
        class Provider:
            def generate(self, messages):
                return {"text": '{"answer":"สูตรนี้ไม่ระบุปริมาณน้ำมัน","sources":[]}', "model": "mock"}

        from food_rag.llm.grounded_chat import ChatError
        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- น้ำมัน\nวิธีทำ\nปรุงตามสูตร"}]
        with self.assertRaises(ChatError):
            conversational_recipe_answer("สูตรนี้มีน้ำมันไหม", [], docs, Provider(), require_source=True)

    def test_general_answer_retries_unrequested_foreign_script(self):
        from food_rag.llm.grounded_chat import review_general_route

        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = "พลังงาน储备" if self.calls == 1 else "พลังงานสำรอง"
                return {"text": json.dumps({"route": "general", "answer": answer}, ensure_ascii=False), "model": "mock"}

        provider = Provider()
        result = review_general_route("พลังงานคืออะไร", [], provider)
        self.assertEqual(provider.calls, 2)
        self.assertEqual(result["answer"], "พลังงานสำรอง")

    def test_simple_chat_with_filter_uses_sources_of_selected_type(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"เมนูง่าย","needs_nutrition":false,"search_type":"simple"}', "model": "mock"}
                return model_answer(messages)

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("ขอเมนูง่ายๆ", meal_type="ของหวาน")
        self.assertTrue(reply["citations"])
        self.assertTrue(all(card["meal_type"] == "ของหวาน" for card in reply["citations"]))

    def test_router_retries_invented_time_but_keeps_user_time(self):
        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                query = "อาหารง่ายใน 10 นาที" if self.calls == 1 else "อาหารง่าย"
                return {"text": json.dumps({"route": "search", "query": query, "search_type": "simple",
                                            "context_mode": "continue", "retain_type": True,
                                            "exclude_previous": True}), "model": "mock"}

        from food_rag.llm.grounded_chat import plan_conversation
        provider = Provider()
        decision = plan_conversation("ทำง่ายกว่านี้", [api.ChatTurn(question="ขอเมนูง่าย", answer="ลองสลัด")], provider)
        self.assertEqual(provider.calls, 2)
        self.assertEqual(decision["query"], "อาหารง่าย")
        provider = Provider()
        decision = plan_conversation("ขออาหารใน 10 นาที", [], provider)
        self.assertEqual(provider.calls, 1)
        self.assertIn("10 นาที", decision["query"])

    def test_contextual_search_uses_model_query_after_general_answer(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"เมนูทำง่าย","search_type":"simple","exclude_previous":true}', "model": "mock"}
                return model_answer(messages, "ลองสูตรนี้")

        history = [{"question": "อยากทำอาหาร", "answer": "ลองสลัดหรือข้าวผัด"}]
        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            reply = self.say("ขอแบบทำง่ายกว่านี้", history=history)
        self.assertEqual(retrieve.call_args.args[1], "เมนูทำง่าย")
        self.assertEqual(retrieve.call_args.kwargs["search_type"], "simple")
        self.assertTrue(reply["citations"])

    def test_contextual_followup_without_recipe_uses_rewritten_query(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"followup","query":"เมนูผัก","needs_adaptation":false}', "model": "mock"}
                return model_answer(messages, "ลองสูตรนี้")

        history = [{"question": "มีผักทำอะไรได้", "answer": "ลองผัดผัก"}]
        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            self.say("มีแบบอื่นไหม", history=history)
        self.assertEqual(retrieve.call_args.args[1], "เมนูผัก")

    def test_simple_alternative_receives_previous_recipe_for_comparison(self):
        previous, candidate = self.engine.documents[:2]
        previous_id = api.recipe_id(previous)
        context = preferences.ChatContext(shown=[previous_id], last_recipe_ids=[previous_id])
        request = api.ChatInput(question="มีแบบอื่นไหม", context=context,
                                history=[api.ChatTurn(question="ขอเมนูง่าย", answer=previous["title"])])
        decision = {"route": "search", "query": "เมนูง่าย", "search_type": "simple",
                    "context_mode": "continue", "exclude_previous": True,
                    "needs_nutrition": False, "needs_adaptation": False}
        with patch.object(api, "find_documents", return_value=[(candidate["recipe_key"], "mock")]), \
             patch.object(api, "conversational_recipe_answer", return_value={"text": "ลองสูตรนี้", "model": "mock",
                                                                            "sources": [("S1", candidate)]}) as answer:
            api.conversational_reply(request, context, request.question, object(), decision)
        prompt = answer.call_args.args[0]
        self.assertIn("สูตรที่แนะนำก่อนหน้าเพื่อเปรียบเทียบเท่านั้น", prompt)
        self.assertIn(previous["title"], prompt)
        self.assertNotIn(previous["recipe_key"], [doc["recipe_key"] for doc in answer.call_args.args[2]])

    def test_new_topic_drops_previous_avoid_but_keeps_allergy(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"อาหารปลาไม่ใส่หมู","context_mode":"new"}', "model": "mock"}
                return model_answer(messages, "ลองสูตรนี้")

        doc = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "อาหารคาว"
                   and not preferences.conflicts(self.engine, doc, preferences.ChatContext(allergens=["กุ้ง"])))
        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", return_value=[(doc["recipe_key"], "mock")]) as retrieve:
            reply = self.say("ขอเมนูปลา", history=[{"question": "ขออาหารไม่เผ็ด", "answer": "ลองเมนูนี้"}],
                             context={"avoid_spicy": True, "avoid": ["หมู"], "allergens": ["กุ้ง"]})
        self.assertFalse(reply["context"]["avoid_spicy"])
        self.assertNotIn("หมู", reply["context"]["avoid"])
        self.assertIn("กุ้ง", reply["context"]["allergens"])
        self.assertEqual(retrieve.call_args.args[1], "ขอเมนูปลา")

    def test_relation_classifier_overrides_inconsistent_router(self):
        from food_rag.llm.grounded_chat import plan_conversation

        class Provider:
            def generate(self, messages):
                if "ผู้จัดประเภทบทสนทนา" in messages[0]["content"]:
                    return {"text": '{"relation":"continue"}', "model": "mock"}
                return {"text": '{"route":"search","query":"เมนูง่าย","context_mode":"new","search_type":"simple"}', "model": "mock"}

        history = [api.ChatTurn(question="อยากทำอาหาร", answer="ลองสลัด")]
        decision = plan_conversation("ขอแบบที่ใช้ขั้นตอนน้อยกว่านี้", history, Provider())
        self.assertEqual(decision["context_mode"], "continue")
        self.assertEqual(decision["query"], "เมนูง่าย")

    def test_router_handles_context_in_one_call_and_keeps_new_topics_separate(self):
        from food_rag.llm.grounded_chat import plan_conversation

        class Provider:
            def __init__(self, payload):
                self.payload = payload
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                return {"text": json.dumps(self.payload, ensure_ascii=False), "model": "mock"}

        history = [api.ChatTurn(question="ขออาหารง่าย", answer="ลองสลัด")]
        for payload in (
            {"route": "search", "query": "อาหารง่ายกว่า", "context_mode": "continue",
             "retain_type": True, "exclude_previous": True, "search_type": "simple"},
            {"route": "search", "query": "เครื่องดื่ม", "context_mode": "new",
             "retain_type": False, "exclude_previous": False},
        ):
            with self.subTest(payload=payload):
                provider = Provider(payload)
                decision = plan_conversation("คำถามใหม่", history, provider)
                self.assertEqual(provider.calls, 1)
                self.assertEqual(decision["context_mode"], payload["context_mode"])
                self.assertEqual(decision["retain_type"], payload["retain_type"])
                self.assertEqual(decision["exclude_previous"], payload["exclude_previous"])

    def test_contextual_alternative_can_retain_recipe_type_without_forcing_it(self):
        previous = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "อาหารคาว")
        candidate = next(doc for doc in self.engine.documents if doc is not previous
                         and api.recipe_meal_type(doc) == "อาหารคาว")
        previous_id = api.recipe_id(previous)
        context = preferences.ChatContext(shown=[previous_id], last_recipe_ids=[previous_id])
        request = api.ChatInput(question="มีแบบอื่นไหม", context=context,
                                history=[api.ChatTurn(question="แนะนำอาหาร", answer=previous["title"])])
        decision = {"route": "search", "query": "อาหาร", "search_type": "standard",
                    "context_mode": "continue", "exclude_previous": True,
                    "needs_nutrition": False, "needs_adaptation": False}
        for retain in (True, False):
            with self.subTest(retain=retain), \
                 patch.object(api, "find_documents", return_value=[(candidate["recipe_key"], "mock")]) as retrieve, \
                 patch.object(api, "conversational_recipe_answer", return_value={"text": "ลองสูตรนี้", "model": "mock",
                                                                                "sources": [("S1", candidate)]}):
                api.conversational_reply(request, context, request.question, object(), {**decision, "retain_type": retain})
            self.assertEqual(retrieve.call_args.kwargs.get("meal_type"), "อาหารคาว" if retain else None)

    def test_simple_followup_searches_only_candidates_with_less_source_complexity(self):
        previous = next(doc for doc in self.engine.documents
                        if api.recipe_complexity(self.engine, doc)
                        and api.recipe_meal_type(doc) == "อาหารคาว")
        previous_id = api.recipe_id(previous)
        context = preferences.ChatContext(last_recipe_ids=[previous_id])
        request = api.ChatInput(
            question="ยากไป ขอแบบง่ายกว่านี้", previous_recipe_ids=[previous_id], context=context,
            history=[api.ChatTurn(question="อยากได้เมนูทำง่าย", answer=previous["title"])],
        )
        decision = {"route": "search", "query": "อาหารง่าย", "search_type": "simple",
                    "context_mode": "continue", "exclude_previous": True, "retain_type": True,
                    "needs_nutrition": False, "needs_adaptation": False}
        with patch.object(api, "find_documents", return_value=[]) as retrieve:
            reply = api.conversational_reply(request, context, request.question, object(), decision)
        self.assertEqual(retrieve.call_args.kwargs.get("simpler_than"),
                         api.recipe_complexity(self.engine, previous))
        self.assertFalse(reply["citations"])
        self.assertIn("ยังไม่พบสูตร", reply["answer"])

    def test_context_classifier_preserves_request_for_alternative(self):
        class Provider:
            def generate(self, messages):
                if "ผู้จัดประเภทบทสนทนา" in messages[0]["content"]:
                    return {"text": '{"relation":"continue","alternative":true}', "model": "mock"}
                return {"text": '{"route":"search","query":"เมนูง่าย","exclude_previous":false}', "model": "mock"}

        history = [api.ChatTurn(question="ขอเมนูง่าย", answer="ลองสูตรก่อนหน้า")]
        decision = api.plan_conversation("มีแบบที่ซับซ้อนน้อยกว่านี้ไหม", history, Provider())
        self.assertEqual(decision["context_mode"], "continue")
        self.assertTrue(decision["exclude_previous"])

    def test_followup_keeps_prior_preferences(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"เมนูผัก","context_mode":"continue"}', "model": "mock"}
                return model_answer(messages, "ลองสูตรนี้")

        doc = next(doc for doc in self.engine.documents if not preferences.conflicts(
            self.engine, doc, preferences.ChatContext(avoid=["หมู"])))
        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
             patch.object(api, "find_documents", return_value=[(doc["recipe_key"], "mock")]):
            reply = self.say("มีอย่างอื่นไหม", history=[{"question": "ขอเมนูไม่ใส่หมู", "answer": "ลองเมนูนี้"}],
                             context={"avoid": ["หมู"]})
        self.assertIn("หมู", reply["context"]["avoid"])

    def test_book_categories_map_to_filter_types(self):
        self.assertEqual(api.recipe_meal_type({"source_section": "อาหารว่าง"}), "ของทานเล่น")
        self.assertEqual(api.recipe_meal_type({"source_section": "อาหารจานหลัก"}), "อาหารคาว")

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

    def test_hybrid_excludes_dense_results_from_another_meal_type(self):
        question = "มีไข่ ทำอะไรกินดี"
        other = next(doc for doc in self.engine.documents if api.recipe_meal_type(doc) == "เครื่องดื่ม")
        dense = [{"recipe_key": other["recipe_key"], "score": 0.99}]
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"), \
             patch.object(self.engine, "search_dense", return_value=dense), \
             patch.object(self.engine, "encode_query", return_value=[0]):
            api.retrieve_cached.cache_clear()
            results = self.search(question, top_k=20, meal_type="อาหารคาว")
        self.assertTrue(results)
        self.assertTrue(all(row["meal_type"] == "อาหารคาว" for row in results))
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
        self.assertNotIn("[S1]", reply["answer"])
        self.assertNotIn("[S2]", reply["answer"])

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
            self.assertEqual(len(reply["citations"]), 0)

    def test_comparison_only_renders_selected_source_lines(self):
        class Selector:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่ต้ม ไข่ดาว","needs_nutrition":false}', "model": "test-selector"}
                return model_answer(messages, "ทั้งสองสูตรมีวิธีปรุงต่างกัน", labels=("S1", "S2"), model="test-selector")
        with patch.object(api.TyphoonChat, "from_env", return_value=Selector()):
            reply = self.say("เปรียบเทียบไข่ต้มกับไข่ดาว")
        self.assertEqual(reply["model"], "test-selector")
        self.assertEqual(len(reply["citations"]), 2)
        self.assertIn("วิธีปรุงต่างกัน", reply["answer"])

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

    def test_app_warms_model_index_and_qdrant_before_serving(self):
        engine = Mock()
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"), \
             patch.object(api, "catalog", return_value=(engine, {})):
            with TestClient(api.app):
                engine.load_bm25f_index.assert_called_once_with()
                engine.encode_query.assert_called_once_with("อาหาร")
                engine.get_qdrant.assert_called_once_with()

    def test_lexical_startup_does_not_load_dense_services(self):
        engine = Mock()
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="lexical"), \
             patch.object(api, "catalog", return_value=(engine, {})):
            with TestClient(api.app):
                engine.encode_query.assert_not_called()
                engine.get_qdrant.assert_not_called()

    def test_startup_reports_unavailable_retrieval(self):
        with patch.object(api, "warm_retrieval", side_effect=RuntimeError("unavailable")):
            with self.assertRaisesRegex(RuntimeError, "เตรียมระบบค้นไม่สำเร็จ"):
                with TestClient(api.app):
                    self.fail("startup should not serve requests")
