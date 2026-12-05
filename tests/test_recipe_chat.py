"""Offline API regression scenarios using the actual recipe index."""

import os
import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from food_rag.chat import conversation, preferences
from food_rag.search import constraints as retrieval_constraints
from food_rag.api import app as api
from food_rag.llm import prompts
from food_rag.llm.grounded_chat import MissingRecipeCitation, answer_from_recipes, conversational_recipe_answer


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
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": json.dumps({"route": "search", "query": "เมนูไข่", "needs_nutrition": False}), "model": "mock-model"}
                return {"text": json.dumps({"answer": "ลองทำเมนูจากสูตรที่พบครับ", "sources": ["S1"]}),
                        "model": "mock-model"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertEqual(reply["model"], "mock-model")
        self.assertTrue(reply["citations"])
        self.assertIn(reply["citations"][0]["recipe_name"], provider.messages[-1]["content"])
        self.assertNotIn("[S1]", reply["answer"])

    def test_review_retries_when_model_returns_too_many_sources(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                labels = [f"S{i}" for i in range(1, 7)] if len(self.calls) == 2 else ["S1"]
                return {"text": json.dumps({"answer": "ลองสูตรนี้ครับ", "sources": labels}), "model": "mock"}

        provider = Provider()
        documents = [{"title": f"สูตร {i}", "body": "ไข่และน้ำ"} for i in range(6)]
        answer = conversational_recipe_answer("ขอสูตรไข่", [], documents, provider)
        self.assertEqual([label for label, _ in answer["sources"]], ["S1"])
        self.assertEqual(len(provider.calls), 3)
        self.assertIn("ไม่เกิน 5 รหัส", provider.calls[-1][-1]["content"])

    def test_answer_review_repairs_a_non_json_draft_without_an_extra_call(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                if "คุณเป็นผู้ช่วยทำอาหาร" in messages[0]["content"]:
                    return {"text": "สูตรนี้ใช้น้ำมัน แต่ไม่ได้ระบุปริมาณ จึงยังสรุปเรื่องน้ำหนักไม่ได้", "model": "mock-draft"}
                if "คุณตรวจคำตอบผู้ช่วย" in messages[0]["content"]:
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
        self.assertIn("คำตอบร่างที่ต้องตรวจ", provider.calls[1][-1]["content"])
        self.assertIn("ไม่ได้ระบุปริมาณ", provider.calls[1][-1]["content"])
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
        self.assertIn("วัตถุดิบในสูตร", reply["answer"])
        self.assertNotIn("เครื่องปรุงที่ไม่มีในสูตร", reply["answer"])
        self.assertNotIn("วิธีทำ:", reply["answer"])
        self.assertIn("อยากให้บอกวิธีทำต่อ", reply["answer"])

    def test_uncited_recommendation_is_not_shown_as_a_recipe(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock"}
                return {"text": '{"answer":"ลองสูตรที่ไม่มีหลักฐานนี้ครับ","sources":[]}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ทำอะไรกินดี")
        self.assertNotIn("สูตรที่ไม่มีหลักฐานนี้", reply["answer"])
        self.assertFalse(reply["citations"])
        self.assertIn("หลักฐานเพียงพอ", reply["answer"])

    def test_recommendation_hides_missing_quantity_notes_but_keeps_other_information(self):
        cards = [{"recipe_name": "ตัวอย่าง", "ingredients":
                  "- น้ำ (ไม่ระบุปริมาณ)\n- ผัก (เป็นทางเลือก; ไม่ระบุปริมาณ)"}]
        answer = api.recommendation_summary(cards)
        self.assertNotIn("ไม่ระบุปริมาณ", answer)
        self.assertIn("ผัก (เป็นทางเลือก)", answer)

    def test_recommendation_keeps_allergy_disclosure(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"เมนูไข่","needs_nutrition":false}', "model": "mock"}
                return {"text": '{"answer":"สูตรนี้ครับ","sources":["S1"]}', "model": "mock"}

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
                return {"text": '{"answer":"สูตรนี้ครับ","sources":["S1"]}', "model": "mock"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("มีไข่ทำอะไรกินดี")
        self.assertEqual(provider.reviews, 2)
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

    def test_conversation_rejects_unsupported_quantity(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock-model"}
                return {"text": '{"answer":"ใช้ไข่ 999 ฟอง","sources":["S1"]}', "model": "mock-model"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่ ทำอะไรกินดี")
        self.assertIsNone(reply["model"])
        self.assertNotIn("แทนเนย", reply["answer"])
        self.assertFalse(reply["citations"])

    def test_conversation_rejects_unknown_source(self):
        class Provider:
            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock-model"}
                return {"text": '{"answer":"เมนูนี้เหมาะครับ","sources":["S999"]}', "model": "mock-model"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()):
            reply = self.say("มีไข่กับหมูสับ ทำอะไรกินดี")
        self.assertIsNone(reply["model"])
        self.assertNotIn("มีครบ", reply["answer"])
        self.assertFalse(reply["citations"])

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
                    return {"text": '{"answer":"ลองเมนูนี้ครับ","sources":["S1"]}', "model": "mock"}
                if "คุณตรวจคำตอบผู้ช่วย" in messages[0]["content"]:
                    return {"text": '{"answer":"ลองเมนูนี้ครับ","sources":["S1"]}', "model": "mock"}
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
                        "answer": "ไม่มีเมนูใดรับประกันผลต่อน้ำหนักได้ครับ วัตถุดิบจากธรรมชาติช่วยควบคุมแคลอรีได้ง่ายขึ้น",
                    }, ensure_ascii=False), "model": "mock-review"}
                raise AssertionError("คำถามทั่วไปไม่ควรเรียกการค้นหรือสร้างคำตอบจากสูตร")

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider), \
             patch.object(api, "find_documents", wraps=api.find_documents) as retrieve:
            reply = self.say("มีเมนูไม่อ้วนไหม เพราะอะไร")
        retrieve.assert_not_called()
        self.assertFalse(reply["citations"])
        self.assertIn("ปริมาณที่กิน", reply["answer"])
        self.assertNotIn("คลังสูตร", reply["answer"])
        self.assertNotIn("ธรรมชาติ", reply["answer"])
        self.assertIn("ไม่มีเมนูเดียวรับประกันผลต่อน้ำหนัก", reply["answer"])
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[0][-1]["content"], "มีเมนูไม่อ้วนไหม เพราะอะไร")
        self.assertEqual(provider.calls[1][-1]["content"], "มีเมนูไม่อ้วนไหม เพราะอะไร")
        self.assertIn('"answer"', prompts.CHAT_ROUTE_REVIEW_PROMPT)
        self.assertIn("ความรู้ทั่วไปของ LLM", provider.router_prompt)
        self.assertIn("ไม่อ้างสูตรในคลัง", provider.review_prompt)
        self.assertIn('อย่าจัดอาหารว่า "อ้วน" หรือ "ไม่อ้วน" แบบตายตัว', prompts.CHAT_ROUTER_PROMPT)
        self.assertIn("ปริมาณต่อมื้อ วิธีปรุง", prompts.CHAT_ROUTER_PROMPT)
        self.assertNotIn("ธรรมชาติ", prompts.CHAT_ROUTER_PROMPT)
        self.assertNotIn("ธรรมชาติ", prompts.CHAT_ROUTE_REVIEW_PROMPT)
        self.assertIn("ยกตัวอย่างมื้ออาหารทั่วไป 1–2 อย่าง", prompts.CHAT_ROUTE_REVIEW_PROMPT)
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
                    return {"text": json.dumps({"answer": answer, "sources": ["S1"]}, ensure_ascii=False),
                            "model": "mock-recipe-nutrition"}
                elif "คุณตรวจคำตอบผู้ช่วย" in system:
                    return {"text": json.dumps({"answer": answer, "sources": ["S1"]}, ensure_ascii=False),
                            "model": "mock-recipe-nutrition-review"}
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
        self.assertIn("ไม่ได้ระบุข้อมูลโภชนาการหรือขนาดมื้อ", reply["answer"])
        self.assertIn("ปริมาณที่ใช้", reply["answer"])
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
                return {"text": '{"answer":"ลองสูตรที่ค้นพบครับ","sources":["S1"]}', "model": "mock"}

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
                return {"text": '{"answer":"ลองสูตรนี้ครับ","sources":["S1"]}', "model": "mock"}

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

    def test_router_retries_incomplete_model_output(self):
        class Provider:
            def __init__(self):
                self.routes = 0

            def generate(self, messages):
                if 'แยกคำขอล่าสุด' in messages[0]['content']:
                    self.routes += 1
                    if self.routes == 1:
                        return {"text": '{"route":"search","query":"ไข่"}', "model": "mock"}
                    return {"text": '{"route":"search","query":"ไข่","needs_nutrition":false}', "model": "mock"}
                return {"text": '{"answer":"ลองสูตรนี้ครับ","sources":["S1"]}', "model": "mock"}

        provider = Provider()
        with patch.object(api.TyphoonChat, "from_env", return_value=provider):
            reply = self.say("มีไข่ทำอะไรกินดี")
        self.assertEqual(provider.routes, 2)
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
                return {"text": '{"answer":"ลองสูตรนี้ครับ","sources":["S1"]}', "model": "mock"}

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
                return {"text": '{"answer":"ดูจากสูตรนี้ครับ","sources":["S1"]}', "model": "mock"}

        with patch.object(api.TyphoonChat, "from_env", return_value=Provider()), \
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
                return {"text": '{"answer":"ทั้งสองสูตรมีวิธีปรุงต่างกัน","sources":["S1","S2"]}', "model": "test-selector"}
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
