"""Tests for LLM routing, JSON validation, citation checking, and claim sanitization."""

import json
import re
import unittest

from food_rag.api import app as api
from food_rag.chat import preferences
from food_rag.llm.grounded_chat import (
    ChatError,
    MissingRecipeCitation,
    answer_from_recipes,
    conversational_recipe_answer,
    pantry_answer_is_supported,
    plan_conversation,
    review_general_route,
)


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


class LLMGroundingTests(unittest.TestCase):
    def test_response_source_limit_tracks_requested_recipe_count(self):
        self.assertEqual(api.response_source_limit("มีไข่ทำอะไรได้บ้าง"), 3)
        self.assertEqual(api.response_source_limit("ขอ 5 เมนูไข่"), 5)

    def test_pantry_answer_is_supported_checks_ingredients_and_sections(self):
        valid = "ไข่เจียว\nวัตถุดิบ\n- ไข่\nวิธีทำ\nตีไข่แล้วทอด"
        self.assertTrue(pantry_answer_is_supported(valid, ["ไข่"], require_details=True))
        self.assertFalse(
            pantry_answer_is_supported("ตีพริกไทยรวมกับไข่", ["ไข่"], require_details=True)
        )
        self.assertFalse(
            pantry_answer_is_supported(
                "ไข่เจียว\nวัตถุดิบ\n- ไข่\n- หมูสับ\nวิธีทำ\nทอด", ["ไข่"], require_details=True
            )
        )

    def test_allergy_answer_removes_unverified_absence_claim(self):
        class Provider:
            def generate(self, messages):
                return model_answer(messages, "เมนูนี้ไม่มีส่วนประกอบจากกุ้ง")

        documents = [{"title": "เมนูตัวอย่าง", "body": "ส่วนผสม\n- ไข่\nวิธีทำ\nต้มไข่"}]
        answer = conversational_recipe_answer(
            "แพ้กุ้ง",
            [],
            documents,
            Provider(),
            require_evidence=True,
            allergy_sensitive=True,
            allergen_patterns=["กุ้ง"],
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
            "มีเมนูแนะนำสำหรับคนป่วยไหม",
            [],
            [doc],
            Provider(),
            require_evidence=True,
            health_sensitive=True,
        )
        self.assertNotRegex(result["text"], r"เหมาะกับคนป่วย|โปรตีนสูง|ย่อยง่าย")
        self.assertIn("9-10 นาที", result["text"])

    def test_review_retries_when_model_returns_too_many_sources(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                labels = [f"S{i}" for i in range(1, 7)] if len(self.calls) == 1 else ["S1"]
                return {
                    "text": json.dumps({"answer": "ลองสูตรนี้ครับ", "sources": labels}),
                    "model": "mock",
                }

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
                    return {
                        "text": "สูตรนี้ใช้น้ำมัน แต่ไม่ได้ระบุปริมาณ จึงยังสรุปเรื่องน้ำหนักไม่ได้",
                        "model": "mock-draft",
                    }
                if len(self.calls) == 2:
                    return {
                        "text": json.dumps(
                            {
                                "answer": (
                                    "สูตรระบุให้ใช้น้ำมัน แต่ไม่ได้บอกปริมาณหรือขนาดมื้อ "
                                    "จึงยังประเมินสูตรนี้เฉพาะเจาะจงไม่ได้ คุณช่วยบอกปริมาณที่ใช้ได้ไหมครับ"
                                ),
                                "sources": ["S1"],
                            },
                            ensure_ascii=False,
                        ),
                        "model": "mock-review",
                    }
                raise AssertionError("unexpected prompt")

        provider = Provider()
        result = conversational_recipe_answer(
            "ไข่ดาวอ้วนไหม",
            [],
            [{"title": "ไข่ดาว", "body": "วัตถุดิบ:\n- ไข่\n- น้ำมันพืช"}],
            provider,
        )
        self.assertEqual(len(provider.calls), 2)
        self.assertIn("กรุณาส่ง JSON ใหม่", provider.calls[1][-1]["content"])
        self.assertEqual([label for label, _ in result["sources"]], ["S1"])
        self.assertIn("ยังประเมินสูตรนี้เฉพาะเจาะจงไม่ได้", result["text"])

    def test_followup_infers_adaptation_when_router_omits_flag(self):
        class Provider:
            def generate(self, messages):
                return {"text": '{"route":"followup","query":"ใช้อะไรแทนนม"}', "model": "mock"}

        decision = plan_conversation("แต่ไม่มีนม ใช้อะไรแทนได้บ้าง", [], Provider())
        self.assertEqual(decision["route"], "followup")
        self.assertTrue(decision["needs_adaptation"])

    def test_adaptation_retries_unsupported_proportions(self):
        class Provider:
            def __init__(self):
                self.reviews = 0

            def generate(self, messages):
                if "คุณตรวจคำตอบ" in messages[0]["content"]:
                    self.reviews += 1
                    if self.reviews == 1:
                        return {
                            "text": '{"answer":"ใช้น้ำในปริมาณเท่ากับสูตร","sources":["S1"]}',
                            "model": "mock",
                        }
                return {"text": '{"answer":"อาจลองใช้น้ำแทนได้ครับ","sources":["S1"]}', "model": "mock"}

        provider = Provider()
        reply = conversational_recipe_answer(
            "ไม่มีนม ใช้อะไรแทนได้บ้าง",
            [],
            [{"title": "สูตรไข่", "body": "วัตถุดิบ: ไข่"}],
            provider,
            adaptation=True,
        )
        self.assertEqual(provider.reviews, 2)
        self.assertNotIn("ปริมาณเท่ากับ", reply["text"])
        self.assertEqual([label for label, _ in reply["sources"]], ["S1"])

    def test_generated_answer_requires_exact_evidence_from_cited_source(self):
        class Provider:
            def __init__(self, quote):
                self.quote = quote

            def generate(self, messages):
                return {
                    "text": json.dumps(
                        {
                            "answer": "ลองสูตรนี้",
                            "sources": ["S1"],
                            "evidence": [{"source": "S1", "quote": self.quote}],
                        },
                        ensure_ascii=False,
                    ),
                    "model": "mock",
                }

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- ไข่ไก่สองฟอง\nวิธีทำ\nต้มในน้ำเดือด"}]
        answer = conversational_recipe_answer(
            "อยากได้อาหาร", [], docs, Provider("ไข่ไก่สองฟอง"), require_evidence=True
        )
        self.assertEqual(answer["text"], "ลองสูตรนี้")
        with self.assertRaises(ChatError):
            conversational_recipe_answer(
                "อยากได้อาหาร", [], docs, Provider("ส่วนผสมที่ไม่มี"), require_evidence=True
            )

    def test_evidence_line_must_exist_in_its_cited_source(self):
        class Provider:
            def __init__(self, line):
                self.line = line

            def generate(self, messages):
                return {
                    "text": json.dumps(
                        {
                            "answer": "ลองสูตรนี้",
                            "sources": ["S1"],
                            "evidence": [{"source": "S1", "line": self.line}],
                        },
                        ensure_ascii=False,
                    ),
                    "model": "mock",
                }

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- ไข่\nวิธีทำ\nต้มในน้ำ"}]
        answer = conversational_recipe_answer("ขอเมนู", [], docs, Provider(2), require_evidence=True)
        self.assertEqual(answer["text"], "ลองสูตรนี้")
        with self.assertRaises(ChatError):
            conversational_recipe_answer("ขอเมนู", [], docs, Provider(999), require_evidence=True)

    def test_unsupported_claims_are_removed_or_retried(self):
        class TimeProvider:
            def __init__(self, first_answer):
                self.calls = 0
                self.first_answer = first_answer

            def generate(self, messages):
                self.calls += 1
                ans = self.first_answer if self.calls == 1 else "สูตรระบุไข่และน้ำ"
                return {
                    "text": json.dumps(
                        {
                            "answer": ans,
                            "sources": ["S1"],
                            "evidence": [{"source": "S1", "quote": "ไข่ไก่สองฟอง"}],
                        },
                        ensure_ascii=False,
                    ),
                    "model": "mock",
                }

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- ไข่ไก่สองฟอง\nวิธีทำ\nต้มในน้ำ"}]
        for bad, fragment in (
            ("เมนูนี้ใช้เวลาไม่นาน", "ไม่นาน"),
            ("ทำง่ายและไม่ต้องใช้เวลานาน", "ใช้เวลานาน"),
            ("สูตรนี้ไม่ต้องใช้เตาหรือกระทะ", "ไม่ต้องใช้เตา"),
            ("สูตรนี้ไม่ต้องใช้อุปกรณ์หรือเทคนิคซับซ้อน", "ไม่ต้องใช้อุปกรณ์"),
        ):
            with self.subTest(bad=bad):
                p = TimeProvider(bad)
                ans = conversational_recipe_answer("ขอเมนู", [], docs, p, require_evidence=True)
                self.assertEqual(p.calls, 2)
                self.assertNotIn(fragment, ans["text"])

    def test_allergy_safety_and_absence_claims_are_removed(self):
        class Provider:
            def __init__(self, bad_answer):
                self.calls = 0
                self.bad_answer = bad_answer

            def generate(self, messages):
                self.calls += 1
                ans = self.bad_answer if self.calls == 1 else "สูตรมีไก่และผัก"
                return model_answer(messages, ans)

        docs = [{"title": "สูตรตัวอย่าง", "body": "ส่วนผสม\n- ไก่\n- ผัก\nวิธีทำ\nต้มในน้ำ"}]
        p1 = Provider("สูตรนี้ปลอดภัยสำหรับผู้แพ้กุ้ง")
        a1 = conversational_recipe_answer(
            "แพ้กุ้ง", [], docs, p1, require_evidence=True, allergy_sensitive=True
        )
        self.assertEqual(p1.calls, 2)
        self.assertNotIn("ปลอดภัยสำหรับผู้แพ้", a1["text"])

        p2 = Provider("สูตรนี้ไม่มีส่วนผสมของนม")
        a2 = conversational_recipe_answer(
            "แพ้นม ขอเมนูไก่",
            [],
            docs,
            p2,
            require_evidence=True,
            allergy_sensitive=True,
            allergen_patterns=[preferences.ALLERGENS["นม"]],
        )
        self.assertEqual(p2.calls, 2)
        self.assertNotIn("ไม่มีส่วนผสมของนม", a2["text"])

    def test_exact_source_line_skips_second_model_call_and_enforces_allergy_check(self):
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

        class AllergyProvider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                text = (
                    "สูตรนี้ปลอดภัยสำหรับผู้แพ้กุ้งอย่างแน่นอน"
                    if self.calls == 1
                    else "สูตรตัวอย่างมีไข่ไก่และผักเป็นส่วนผสมหลัก"
                )
                return model_answer(messages, text)

        bad_docs = [
            {
                "title": "สูตรตัวอย่าง",
                "body": "สูตรนี้ปลอดภัยสำหรับผู้แพ้กุ้งอย่างแน่นอน\n" + line + "\nส่วนผสม\n- ไข่ไก่\n- ผัก",
            }
        ]
        ap = AllergyProvider()
        res = conversational_recipe_answer(
            "แพ้กุ้ง ขอเมนู", [], bad_docs, ap, require_evidence=True, allergy_sensitive=True
        )
        self.assertGreaterEqual(ap.calls, 2)
        self.assertNotIn("ปลอดภัยสำหรับผู้แพ้", res["text"])

    def test_allergy_recommendation_uses_focused_prompt_and_verified_sources(self):
        class Provider:
            def __init__(self):
                self.messages = []

            def generate(self, messages):
                self.messages.append(messages)
                return model_answer(messages, "สูตรนี้มีไข่และผัก")

        docs = [{"title": "สูตรตัวอย่าง", "body": "ส่วนผสม\n- ไข่\n- ผัก\nวิธีทำ\nต้มในน้ำ"}]
        provider = Provider()
        result = conversational_recipe_answer(
            "แพ้กุ้ง แนะนำเมนูไข่", [], docs, provider, require_evidence=True, allergy_sensitive=True
        )
        self.assertEqual(len(provider.messages), 2)
        for messages in provider.messages:
            self.assertIn("ข้อความเรื่องภูมิแพ้ใช้คัดสูตรแล้ว", messages[0]["content"])
            self.assertNotIn("คำถามโภชนาการทั่วไป", messages[0]["content"])
        self.assertEqual(result["sources"][0][1]["title"], "สูตรตัวอย่าง")

    def test_review_sees_only_selected_source_and_does_not_hide_last_candidate(self):
        class ReviewProvider:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(messages)
                ans = "ไข่แดงเยิ้ม" if len(self.calls) == 1 else "สูตรระบุให้ต้มจนสุกเต็มที่"
                return {
                    "text": json.dumps(
                        {
                            "answer": ans,
                            "sources": ["S1"],
                            "evidence": [{"source": "S1", "quote": "ต้มจนสุกเต็มที่"}],
                        },
                        ensure_ascii=False,
                    ),
                    "model": "mock",
                }

        docs = [
            {"title": "สูตรที่หนึ่ง", "body": "วิธีทำ\nต้มจนสุกเต็มที่"},
            {"title": "สูตรที่สอง", "body": "วิธีทำ\nทอดให้ไข่แดงเยิ้ม"},
        ]
        rp = ReviewProvider()
        answer = conversational_recipe_answer("ขอสูตร", [], docs, rp, require_evidence=True)
        self.assertEqual(len(rp.calls), 2)
        review_prompt = rp.calls[1][-1]["content"]
        self.assertIn("สูตรที่หนึ่ง", review_prompt)
        self.assertNotIn("สูตรที่สอง", review_prompt)
        self.assertNotIn("ไข่แดงเยิ้ม", answer["text"])

        class TailProvider:
            def generate(self, messages):
                self.prompt = messages[-1]["content"]
                return model_answer(messages, "สูตรที่เลือก", labels=("S20",))

        long_docs = [
            {"title": f"ตัวอย่างสูตร {i}", "body": "ส่วนผสมที่มีหลักฐาน " + "x" * 2000}
            for i in range(1, 21)
        ]
        tp = TailProvider()
        tail_res = conversational_recipe_answer("ขอสูตร", [], long_docs, tp, require_evidence=True)
        self.assertIn("[S20] ตัวอย่างสูตร 20", tp.prompt)
        self.assertEqual(tail_res["sources"][0][1]["title"], "ตัวอย่างสูตร 20")

    def test_named_recipe_answer_requires_citation_and_general_rejects_foreign_script(self):
        class UncitedProvider:
            def generate(self, messages):
                return {"text": '{"answer":"สูตรนี้ไม่ระบุปริมาณน้ำมัน","sources":[]}', "model": "mock"}

        docs = [{"title": "ตัวอย่างสูตร", "body": "ส่วนผสม\n- น้ำมัน\nวิธีทำ\nปรุงตามสูตร"}]
        with self.assertRaises(ChatError):
            conversational_recipe_answer("สูตรนี้มีน้ำมันไหม", [], docs, UncitedProvider(), require_source=True)

        class ForeignScriptProvider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                answer = "พลังงาน储备" if self.calls == 1 else "พลังงานสำรอง"
                return {
                    "text": json.dumps({"route": "general", "answer": answer}, ensure_ascii=False),
                    "model": "mock",
                }

        fp = ForeignScriptProvider()
        res = review_general_route("พลังงานคืออะไร", [], fp)
        self.assertEqual(fp.calls, 2)
        self.assertEqual(res["answer"], "พลังงานสำรอง")

    def test_router_time_guard_and_context_classification(self):
        class TimeProvider:
            def __init__(self):
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                query = "อาหารง่ายใน 10 นาที" if self.calls == 1 else "อาหารง่าย"
                return {
                    "text": json.dumps(
                        {
                            "route": "search",
                            "query": query,
                            "search_type": "simple",
                            "context_mode": "continue",
                            "retain_type": True,
                            "exclude_previous": True,
                        }
                    ),
                    "model": "mock",
                }

        tp = TimeProvider()
        decision = plan_conversation(
            "ทำง่ายกว่านี้", [api.ChatTurn(question="ขอเมนูง่าย", answer="ลองสลัด")], tp
        )
        self.assertEqual(tp.calls, 2)
        self.assertEqual(decision["query"], "อาหารง่าย")
        tp2 = TimeProvider()
        decision2 = plan_conversation("ขออาหารใน 10 นาที", [], tp2)
        self.assertEqual(tp2.calls, 1)
        self.assertIn("10 นาที", decision2["query"])

        class ClassifierProvider:
            def generate(self, messages):
                if "ผู้จัดประเภทบทสนทนา" in messages[0]["content"]:
                    return {"text": '{"relation":"continue","alternative":true}', "model": "mock"}
                return {
                    "text": '{"route":"search","query":"เมนูง่าย","context_mode":"new","exclude_previous":false}',
                    "model": "mock",
                }

        history = [api.ChatTurn(question="ขอเมนูง่าย", answer="ลองสูตรก่อนหน้า")]
        c_decision = plan_conversation("มีแบบที่ซับซ้อนน้อยกว่านี้ไหม", history, ClassifierProvider())
        self.assertEqual(c_decision["context_mode"], "continue")
        self.assertTrue(c_decision["exclude_previous"])

    def test_router_handles_context_in_one_call(self):
        class SingleCallProvider:
            def __init__(self, payload):
                self.payload = payload
                self.calls = 0

            def generate(self, messages):
                self.calls += 1
                return {"text": json.dumps(self.payload, ensure_ascii=False), "model": "mock"}

        history = [api.ChatTurn(question="ขออาหารง่าย", answer="ลองสลัด")]
        for payload in (
            {
                "route": "search",
                "query": "อาหารง่ายกว่า",
                "context_mode": "continue",
                "retain_type": True,
                "exclude_previous": True,
                "search_type": "simple",
            },
            {
                "route": "search",
                "query": "เครื่องดื่ม",
                "context_mode": "new",
                "retain_type": False,
                "exclude_previous": False,
            },
        ):
            with self.subTest(payload=payload):
                p = SingleCallProvider(payload)
                d = plan_conversation("คำถามใหม่", history, p)
                self.assertEqual(p.calls, 1)
                self.assertEqual(d["context_mode"], payload["context_mode"])
                self.assertEqual(d["retain_type"], payload["retain_type"])
                self.assertEqual(d["exclude_previous"], payload["exclude_previous"])

    def test_answer_from_recipes_validates_citations_and_measurements(self):
        class BadProvider:
            def generate(self, messages):
                return {"text": "คำตอบ [S9]"}

        with self.assertRaises(MissingRecipeCitation):
            answer_from_recipes("เทียบสูตร", [{"title": "ไข่ต้ม", "body": "ต้มไข่"}], BadProvider())

        class InventedTime:
            def generate(self, messages):
                return {"text": "ทอดในน้ำมัน 160–180°C นาน 3–5 นาที [S1]", "model": "test"}

        with self.assertRaises(MissingRecipeCitation):
            answer_from_recipes(
                "ทอดอย่างไร", [{"title": "ไข่ดาว", "body": "ตอกไข่ลงกระทะ"}], InventedTime()
            )


if __name__ == "__main__":
    unittest.main()
