"""API and end-to-end chat conversation tests (offline and mocked LLM)."""

import json
import os
import re
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from food_rag.api import app as api
from food_rag.chat import conversation, preferences


def model_answer(messages, answer="ลองสูตรนี้ครับ", labels=("S1",), model="mock"):
    prompt = messages[-1]["content"]
    evidence = []
    for label in labels:
        match = re.search(
            r"\[" + re.escape(label) + r"\] ([^\n]+)\n(.*?)(?=\n\n\[S\d+\]|$)", prompt, re.S
        )
        if match:
            numbered = re.search(r"^([0-9]+):\s*\S", match.group(2), re.M)
            if numbered:
                evidence.append({"source": label, "line": int(numbered.group(1))})
    return {
        "text": json.dumps(
            {"answer": answer, "sources": list(labels), "evidence": evidence}, ensure_ascii=False
        ),
        "model": model,
    }


class ChatAPITests(unittest.TestCase):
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

    def test_named_recipe_method_uses_matching_source_without_model_calls(self):
        with patch.object(api.TyphoonChat, "from_env", side_effect=AssertionError("unexpected LLM call")):
            reply = self.say("ขอวิธีทำผัดกะเพราหมูสับ")
        self.assertEqual(reply["citations"][0]["recipe_name"], "ผัดกะเพราหมูสับ")
        self.assertNotIn("ไข่เค็ม", reply["answer"])
        self.assertIn("หมูสับ", reply["answer"])

    def test_clear_pantry_request_skips_router_and_enforces_pantry_ingredients(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    raise AssertionError("pantry shortcut should not call the router")
                return model_answer(messages, "ไข่คน\nวัตถุดิบ\n- ไข่\nวิธีทำ\nตีไข่แล้วผัด")

        provider = Provider()
        recipe = next(doc for doc in self.engine.documents if doc["title"] == "ไข่คน")
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), patch.object(
            api, "find_documents", return_value=[(recipe["recipe_key"], "mock")]
        ):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertTrue(reply["citations"])
        self.assertEqual(len(provider.calls), 2)
        self.assertIn("ไข่", reply["answer"])

    def test_pantry_recommendation_rejects_model_invented_ingredients(self):
        recipe = next(doc for doc in self.engine.documents if doc["title"] == "ไข่คน")

        class BadProvider:
            def generate(self, messages):
                return model_answer(messages, "ตีพริกไทยรวมกับไข่ก่อนปรุง")

        with patch.object(api.TyphoonChat, "from_env", return_value=BadProvider()), patch.object(
            api, "find_documents", return_value=[(recipe["recipe_key"], "mock")]
        ):
            result = self.say("มีไข่ทำอะไรกินดี")
        self.assertNotIn("ตีพริกไทย", result["answer"])
        self.assertFalse(result["citations"])

    def test_simple_recommendation_uses_selected_source_intro(self):
        recipe = next(doc for doc in self.engine.documents if doc["title"] == "ไข่ต้ม")

        class Provider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return {
                        "text": '{"route":"search","query":"เมนูง่าย","search_type":"simple"}',
                        "model": "mock",
                    }
                return model_answer(messages, "วิธีทำที่โมเดลแต่งเอง")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), patch.object(
            api, "find_documents", return_value=[(recipe["recipe_key"], "mock")]
        ):
            result = self.say("อยากได้เมนูทำง่ายๆใช้วัตถุดิบน้อยๆ")
        self.assertEqual(provider.calls, 2)
        self.assertEqual(result["citations"][0]["recipe_name"], "ไข่ต้ม")
        self.assertIn("ไข่ไก่หรือไข่เป็ด", result["answer"])
        self.assertIn("ตั้งน้ำให้เดือด", result["answer"])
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

    def test_recommendation_uses_grounded_provider_when_configured(self):
        class Provider:
            def generate(self, messages):
                self.messages = messages
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {
                        "text": json.dumps({"route": "search", "query": "เมนูไข่", "needs_nutrition": False}),
                        "model": "mock-model",
                    }
                return model_answer(messages, "ลองทำเมนูจากสูตรที่พบครับ", model="mock-model")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("ขอเมนูไข่")
        self.assertEqual(reply["model"], "mock-model")
        self.assertTrue(reply["citations"])
        self.assertIn(reply["citations"][0]["recipe_name"], provider.messages[-1]["content"])
        self.assertNotIn("[S1]", reply["answer"])

    def test_invalid_model_output_falls_back_cleanly(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"ไข่"}', "model": "mock"}
                return {"text": "not valid JSON", "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("ขอเมนูไข่")
        self.assertIsNone(reply["model"])
        self.assertNotIn("ผู้ช่วยตอบคำถามไม่สำเร็จ", reply["answer"])

    def test_recommendation_keeps_allergy_disclosure(self):
        class Provider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {
                        "text": '{"route":"search","query":"เมนูไข่","needs_nutrition":false}',
                        "model": "mock",
                    }
                return model_answer(messages, "สูตรนี้ครับ")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("ขอเมนูไข่", context={"allergens": ["กุ้ง"]})
        self.assertTrue(reply["citations"])
        self.assertIn(preferences.ALLERGY_DISCLOSURE, reply["answer"])

    def test_recommendation_hides_missing_quantity_notes_but_keeps_other_information(self):
        answer = api.display_ingredients("- น้ำ (ไม่ระบุปริมาณ)\n- ผัก (เป็นทางเลือก; ไม่ระบุปริมาณ)")
        self.assertNotIn("ไม่ระบุปริมาณ", answer)
        self.assertIn("ผัก (เป็นทางเลือก)", answer)

    def test_review_retries_invalid_source_list(self):
        class Provider:
            def __init__(self):
                self.reviews = 0

            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock"}
                if "คุณตรวจคำตอบ" in messages[0]["content"]:
                    self.reviews += 1
                    if self.reviews == 1:
                        return {"text": '{"answer":"สูตรนี้ครับ","sources":["S999"]}', "model": "mock"}
                return model_answer(messages, "สูตรนี้ครับ")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("ขอสูตรไข่")
        self.assertEqual(provider.reviews, 2)
        self.assertTrue(reply["citations"])

    def test_general_question_uses_llm_with_recent_history_without_recipe_citations(self):
        class Provider:
            def generate(self, messages):
                self.messages = messages
                return {"text": '{"route":"general","answer":"เมืองหลวงของญี่ปุ่นคือโตเกียวครับ"}', "model": "mock"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            response = self.client.post(
                "/api/chat",
                json={
                    "question": "เมืองหลวงคือที่ไหน",
                    "history": [{"question": "คุยเรื่องประเทศญี่ปุ่น", "answer": "ได้ครับ"}],
                },
            )
        reply = response.json()
        self.assertEqual(reply["answer"], "เมืองหลวงของญี่ปุ่นคือโตเกียวครับ")
        self.assertEqual(reply["citations"], [])
        self.assertEqual(provider.messages[-3]["content"], "คุยเรื่องประเทศญี่ปุ่น")

    def test_patient_menu_and_followup_routes(self):
        class Provider:
            pass

        def answer_new(request, context, question, provider, decision):
            self.assertEqual(decision["route"], "search")
            self.assertFalse(decision["needs_adaptation"])
            self.assertFalse(decision["needs_nutrition"])
            self.assertEqual(context.meal, "mild")
            return api.remembered_reply(context, "คำตอบจากสูตร", kind="answer")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), patch.object(
            api,
            "plan_conversation",
            return_value={
                "route": "general",
                "answer": "คำตอบที่ไม่มีหลักฐาน",
                "model": "mock",
                "context_mode": "new",
            },
        ), patch.object(api, "review_general_route", side_effect=AssertionError("ต้องไม่ถามซ้ำ")), patch.object(
            api, "conversational_reply", side_effect=answer_new
        ):
            r = self.client.post("/api/chat", json={"question": "มีเมนูแนะนำสำหรับคนป่วยมั้ย"})
        self.assertEqual(r.json()["answer"], "คำตอบจากสูตร")

        def answer_followup(request, context, question, provider, decision):
            self.assertEqual(decision["route"], "search")
            self.assertTrue(decision["preserve_health_context"])
            self.assertEqual(context.meal, "mild")
            return api.remembered_reply(context, "เมนูจากสูตร", kind="answer")

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), patch.object(
            api,
            "plan_conversation",
            return_value={"route": "general", "answer": "ทั่วไป", "model": "mock", "context_mode": "continue"},
        ), patch.object(api, "review_general_route", side_effect=AssertionError("ต้องค้นต่อ")), patch.object(
            api, "conversational_reply", side_effect=answer_followup
        ):
            r2 = self.client.post(
                "/api/chat",
                json={
                    "question": "ขอเป็นมื้ออาหาร",
                    "context": {"meal": "mild"},
                    "history": [{"question": "มีเมนูแนะนำสำหรับคนป่วยมั้ย", "answer": "ไข่ต้ม"}],
                },
            )
        self.assertEqual(r2.json()["answer"], "เมนูจากสูตร")

        turn = api.prepare_chat_turn(api.ChatInput(question="มีเมนูสำหรับผู้ป่วยโรคไตไหม"))
        self.assertIsNone(api.health_recipe_search(turn))

    def test_conversation_followup_and_method_lookup(self):
        class FollowupProvider:
            def __init__(self):
                self.messages = []

            def generate(self, messages):
                self.messages.append(messages)
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"followup","query":"วัตถุดิบทดแทน","needs_adaptation":true}', "model": "mock"}
                return {"text": '{"answer":"ลองปรับส่วนผสมได้ครับ [S1]","sources":["S1"]}', "model": "mock"}

        first, = self.say("มีไข่ ทำอะไรกินดี")["citations"]
        fp = FollowupProvider()
        with patch.object(api.TyphoonChat, "from_env", return_value=fp):
            reply = self.say(
                "ไม่มีส่วนผสมนั้น ใช้อะไรแทนได้บ้าง",
                history=[{"question": "มีไข่ ทำอะไรกินดี", "answer": first["recipe_name"]}],
            )
        self.assertEqual(reply["citations"][0]["id"], first["id"])
        self.assertNotIn("[S1]", reply["answer"])

        class MethodProvider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"followup","query":"วิธีทำ","needs_adaptation":false}', "model": "mock"}
                raise AssertionError("explicit source detail should not require another model call")

        with patch.object(api.TyphoonChat, "from_env", return_value=MethodProvider()):
            m_reply = self.say("เมนูนี้ทำอย่างไร")
        self.assertEqual(m_reply["citations"][0]["id"], first["id"])
        self.assertIn(first["instructions"].splitlines()[-1], m_reply["answer"])

    def test_optional_missing_ingredient_uses_recipe_source_without_llm_answer_calls(self):
        recipe_key = next(
            key
            for key, doc in self.engine.documents_by_key.items()
            if "ไข่คน" in doc["title"] and "ไม่บังคับ" in doc["body"]
        )

        class Provider:
            def __init__(self):
                self.route_calls = 0
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    self.route_calls += 1
                    if self.route_calls == 1:
                        return {"text": '{"route":"search","query":"ไข่คน","needs_nutrition":false}', "model": "mock"}
                    return {"text": '{"route":"followup","query":"ใช้อะไรแทนนม"}', "model": "mock"}
                if "คุณเป็นผู้ช่วยทำอาหาร" in messages[0]["content"]:
                    return model_answer(messages, "ลองเมนูนี้ครับ")
                raise AssertionError("unexpected prompt")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), patch.object(
            api, "find_documents", return_value=[(recipe_key, 1.0)]
        ):
            first = self.say("ขอสูตรไข่คน")
            reply = self.say("ไม่มีนม ใช้อะไรแทนได้บ้าง")

        self.assertEqual(first["citations"][0]["recipe_name"], "ไข่คน")
        self.assertIn("สูตร ไข่คน ระบุว่าส่วนนี้ไม่บังคับ", reply["answer"])
        self.assertEqual(reply["citations"][0]["recipe_name"], "ไข่คน")
        self.assertEqual(provider.route_calls, 2)
        self.assertEqual(len(provider.calls), 3)

    def test_abstract_and_specific_recipe_nutrition_flows(self):
        class AbstractProvider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"general"}', "model": "mock-general"}
                if "ตรวจคำถามล่าสุด" in messages[0]["content"]:
                    return {
                        "text": json.dumps(
                            {"route": "general", "answer": "ปริมาณและวิธีปรุงมีผลต่อพลังงานในมื้ออาหารครับ"},
                            ensure_ascii=False,
                        ),
                        "model": "mock-review",
                    }
                raise AssertionError("คำถามทั่วไปไม่ควรเรียกการค้นหรือสร้างคำตอบจากสูตร")

        ap = AbstractProvider()
        with patch.object(api.TyphoonChat, "from_env", return_value=ap), patch.object(
            api, "find_documents", wraps=api.find_documents
        ) as retrieve:
            reply = self.say("อาหารมีผลต่อน้ำหนักอย่างไร")
        retrieve.assert_not_called()
        self.assertFalse(reply["citations"])
        self.assertIn("ปริมาณและวิธีปรุง", reply["answer"])

        recipe_key = next(key for key, doc in self.engine.documents_by_key.items() if "ไข่ดาว" in doc["title"])
        answer = "ไข่ดาวอาจมีแนวโน้มทำให้อ้วนได้หากใช้น้ำมันมาก แต่สูตรไม่ได้ระบุปริมาณชัดเจน"

        class SpecificProvider:
            def __init__(self):
                self.prompts = []

            def generate(self, messages):
                system = messages[0]["content"]
                self.prompts.append(system)
                if "แยกคำขอล่าสุด" in system:
                    return {"text": '{"route":"general"}', "model": "mock-router"}
                if "คุณเป็นผู้ช่วยทำอาหาร" in system:
                    return model_answer(messages, answer, model="mock-recipe-nutrition")
                if "คุณตรวจคำตอบผู้ช่วย" in system:
                    return model_answer(messages, answer, model="mock-recipe-nutrition-review")
                raise AssertionError("unexpected prompt")

        sp = SpecificProvider()
        with patch.object(api.TyphoonChat, "from_env", return_value=sp), patch.object(
            api, "find_documents", return_value=[(recipe_key, 1.0)]
        ) as retrieve:
            s_reply = self.say("ไข่ดาวอ้วนไหม")
        retrieve.assert_called_once()
        self.assertEqual(len(sp.prompts), 3)
        self.assertTrue(s_reply["citations"])
        self.assertIn("ไม่ได้ระบุปริมาณชัดเจน", s_reply["answer"])

    def test_route_review_recovers_misrouted_recipe_and_general_stays_general(self):
        class DrinkProvider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"general","answer":"ลองชงดูก็ได้"}', "model": "mock"}
                if "ตรวจคำถามล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"เครื่องดื่มน้ำผึ้งมะนาว"}', "model": "mock"}
                return model_answer(
                    messages,
                    "น้ำผึ้งมะนาว\nวัตถุดิบ\n- น้ำผึ้ง\n- มะนาว\nวิธีทำ\nผสมน้ำผึ้งกับมะนาว",
                )

        with patch.object(api.TyphoonChat, "from_env", return_value=DrinkProvider()), patch.object(
            api, "find_documents", wraps=api.find_documents
        ) as retrieve:
            reply = self.say("มีน้ำผึ้งกับมะนาว ชงอะไรได้บ้าง")
        self.assertEqual(retrieve.call_args.args[1], "มีน้ำผึ้งกับมะนาว ชงอะไรได้บ้าง")
        self.assertTrue(reply["citations"])

        class GeneralProvider:
            def generate(self, messages):
                return {"text": '{"route":"general","answer":"เมนูคือรายการอาหารครับ"}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=GeneralProvider()), patch.object(
            api, "find_documents"
        ) as retrieve:
            g_reply = self.say("คำว่าเมนูหมายถึงอะไร")
        retrieve.assert_not_called()
        self.assertEqual(g_reply["answer"], "เมนูคือรายการอาหารครับ")

    def test_more_recipes_and_contextual_followups(self):
        class MoreProvider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {
                        "text": '{"route":"search","query":"เมนูไข่","needs_nutrition":false,"exclude_previous":true}',
                        "model": "mock",
                    }
                return model_answer(messages)

        first, = self.say("ขอเมนูไข่")["citations"]
        first_key = self.docs[first["id"]]["recipe_key"]
        second_key = next(key for key in self.engine.documents_by_key if key != first_key)
        with patch.object(api.TyphoonChat, "from_env", return_value=MoreProvider()), patch.object(
            api, "find_documents", return_value=[(first_key, "test"), (second_key, "test")]
        ) as retrieve:
            reply = self.say("ขอเมนูใหม่อีกหน่อย")
        self.assertEqual(retrieve.call_args.args[3], 100)
        self.assertEqual(reply["citations"][0]["recipe_key"], second_key)

    def test_first_turn_misclassified_followup_and_ambiguous_followup(self):
        class FollowProvider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"followup","query":"วิธีทำ","needs_adaptation":false}', "model": "mock"}
                return model_answer(messages, "ดูจากสูตรนี้ครับ")

        with patch.object(api, "matching_recipe_titles", return_value=[]), patch.object(
            api.TyphoonChat, "from_env", return_value=FollowProvider()
        ), patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            reply = self.say("ไข่เจียวหมูสับทำยังไง")
        self.assertEqual(retrieve.call_args.args[1], "ไข่เจียวหมูสับทำยังไง")
        self.assertTrue(reply["citations"])

        class AmbigProvider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"followup","query":"วิธีทำ","needs_adaptation":false}', "model": "mock"}
                return {"text": '{"answer":"หมายถึงสูตรไหนครับ","sources":[]}', "model": "mock"}

        self.state = {}
        with patch.object(api.TyphoonChat, "from_env", return_value=AmbigProvider()), patch.object(
            api, "find_documents"
        ) as retrieve2:
            a_reply = self.say("เมนูนี้ทำยังไง")
        retrieve2.assert_not_called()
        self.assertFalse(a_reply["citations"])

    def test_offline_conversation_followups_constraints_and_guardrails(self):
        # Egg form request keeps egg in chat.
        egg_reply = self.say("อยากได้ไข่ตุ๋นแบบมีผัก ไม่ใช่ไข่ล้วน ๆ")
        self.assertNotIn("ไข่", egg_reply["context"]["avoid"])
        self.assertTrue(egg_reply["citations"])

        # Followups: amount, method, time, servings, another recipe.
        self.state = {}
        first, = self.say("มีไข่ ทำอะไรกินดี")["citations"]
        self.assertIn("ไข่ 3 ฟอง", self.say("ใช้ไข่กี่ฟอง")["answer"])
        self.say("ขอบคุณ")
        method = self.say("แล้วทำยังไง")
        self.assertEqual(method["citations"][0]["id"], first["id"])
        self.assertIn("ไม่ได้ระบุเวลารวม", self.say("ใช้เวลากี่นาที")["answer"])
        self.assertIn("ไม่ได้ระบุจำนวนเสิร์ฟ", self.say("กินได้กี่คน")["answer"])
        self.assertNotEqual(self.say("มีเมนูอื่นไหม")["citations"][0]["id"], first["id"])

        # Missing ingredients & explicit count selection.
        self.state = {}
        self.say("มีไข่ ทำอะไรกินดี")
        self.assertIn("เนย", self.say("ต้องซื้ออะไรเพิ่ม")["answer"])

        self.state = {}
        recipes = self.say("มีไข่ ทำอะไรกินดี ขอ ๒ เมนู")["citations"]
        self.assertEqual(len(recipes), 2)
        self.assertEqual(self.say("ทำยังไง")["pending"], "recipe")
        self.assertEqual(self.say("สอง")["citations"][0]["id"], recipes[1]["id"])

        # Avoid frying and avoid spicy preserved across followups.
        self.state = {}
        self.say("มีไข่ ทำอะไรกินดี")
        second = self.say("แล้วไม่ทอดได้ไหม")
        self.assertIn("ทอด", second["context"]["avoid"])
        third = self.say("มีเมนูอื่นไหม")
        self.assertIn("ทอด", third["context"]["avoid"])
        self.assertFalse({r["id"] for r in second["citations"]} & {r["id"] for r in third["citations"]})

        self.state = {}
        self.say("มีไข่ทำอะไรดี")
        refined = self.say("แล้วไม่เผ็ดได้ไหม")
        self.assertTrue(refined["context"]["avoid_spicy"])
        for src in refined["citations"]:
            self.assertIsNone(conversation.CHILI_SEASONING.search(self.docs[src["id"]]["body"]))

    def test_unknown_contradictory_allergy_and_time_limit_offline(self):
        for text in (
            "ดาวอังคารห่างจากโลกเท่าไหร่",
            "มีคริปโตไนต์กับยูนิคอร์น ทำอะไรกินดี",
            "ขอเมนูผัดที่ใช้ดินสอกับยางลบ",
            "ทำอะไรกินดี",
        ):
            with self.subTest(text=text):
                self.state = {}
                reply = self.say(text)
                self.assertEqual(reply["kind"], "clarify")
                self.assertFalse(reply["citations"] or reply["alternatives"])

        self.state = {}
        self.assertEqual(self.say("แพ้อาหาร")["pending"], "meal")
        self.assertEqual(self.say("กุ้ง")["context"]["allergens"], ["กุ้ง"])
        self.assertEqual(self.say("มีไข่ ทำอะไรกินดี")["context"]["allergens"], ["กุ้ง"])

        self.state = {}
        t_reply = self.say("อยากได้เมนูไข่ภายใน 1 นาที")
        self.assertFalse(t_reply["citations"])
        self.assertEqual(t_reply["pending"], "relax_time")
        self.assertEqual(self.say("ได้")["kind"], "answer")

    def test_filters_recipe_source_and_comparison_endpoints(self):
        response = self.client.get("/api/filters", params={"category": "MenuFusion"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 30)
        self.assertEqual(data["meal_type_counts"]["อาหารคาว"], 10)
        self.assertEqual(data["meal_type_counts"]["ของทานเล่น"], 10)
        self.assertEqual(data["meal_type_counts"]["เครื่องดื่ม"], 10)

        doc = next(doc for doc in self.docs.values() if api.recipe_meal_type(doc) == "ของหวาน")
        request = api.ChatInput(question="วิธีทำ", recipe_id=api.recipe_id(doc), meal_type="เครื่องดื่ม")
        self.assertEqual(api.recipe_sources(request, self.docs, "วิธีทำ"), [])

        comp = self.say("เปรียบเทียบไข่ต้มกับไข่ดาว")
        self.assertEqual([r["recipe_name"] for r in comp["citations"]], ["ไข่ต้ม", "ไข่ดาว"])

        class Selector:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"ไข่ต้ม ไข่ดาว","needs_nutrition":false}', "model": "test-selector"}
                return model_answer(messages, "ทั้งสองสูตรมีวิธีปรุงต่างกัน", labels=("S1", "S2"), model="test-selector")

        self.state = {}
        with patch.object(api.TyphoonChat, "from_env", return_value=Selector()):
            c_reply = self.say("เปรียบเทียบไข่ต้มกับไข่ดาว")
        self.assertEqual(c_reply["model"], "test-selector")
        self.assertEqual(len(c_reply["citations"]), 2)
        self.assertIn("วิธีปรุงต่างกัน", c_reply["answer"])

    def test_new_topic_simple_followup_and_startup_warming(self):
        class NewTopicProvider:
            def generate(self, messages):
                if "แยกคำขอล่าสุด" in messages[0]["content"]:
                    return {"text": '{"route":"search","query":"อาหารปลาไม่ใส่หมู","context_mode":"new"}', "model": "mock"}
                return model_answer(messages, "ลองสูตรนี้")

        doc = next(
            d
            for d in self.engine.documents
            if api.recipe_meal_type(d) == "อาหารคาว"
            and not preferences.conflicts(self.engine, d, preferences.ChatContext(allergens=["กุ้ง"]))
        )
        with patch.object(api.TyphoonChat, "from_env", return_value=NewTopicProvider()), patch.object(
            api, "find_documents", return_value=[(doc["recipe_key"], "mock")]
        ) as retrieve:
            reply = self.say(
                "ขอเมนูปลา",
                history=[{"question": "ขออาหารไม่เผ็ด", "answer": "ลองเมนูนี้"}],
                context={"avoid_spicy": True, "avoid": ["หมู"], "allergens": ["กุ้ง"]},
            )
        self.assertFalse(reply["context"]["avoid_spicy"])
        self.assertNotIn("หมู", reply["context"]["avoid"])
        self.assertIn("กุ้ง", reply["context"]["allergens"])
        self.assertEqual(retrieve.call_args.args[1], "ขอเมนูปลา")

        # Startup warming tests.
        engine = Mock()
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="guarded_hybrid"), patch.object(
            api, "catalog", return_value=(engine, {})
        ):
            with TestClient(api.app):
                pass
        engine.load_bm25f_index.assert_called_once_with()
        engine.encode_query.assert_called_once_with("อาหาร")
        engine.get_qdrant.assert_called_once_with()

        engine2 = Mock()
        with patch.dict(os.environ, RETRIEVAL_WEB_MODE="lexical"), patch.object(
            api, "catalog", return_value=(engine2, {})
        ):
            with TestClient(api.app):
                pass
        engine2.encode_query.assert_not_called()
        engine2.get_qdrant.assert_not_called()

        with patch.object(api, "warm_retrieval", side_effect=RuntimeError("unavailable")):
            with self.assertRaises(RuntimeError):
                with TestClient(api.app):
                    pass

        self.assertEqual(self.client.get("/api/health").status_code, 200)


if __name__ == "__main__":
    unittest.main()
