"""Check that prompt formatting stays stable after organizing prompt text."""

import unittest

from food_rag.llm import prompts
from food_rag.search.engine import qwen_prompt


class PromptTextTests(unittest.TestCase):
    def test_chat_router_keeps_its_expected_json_contract(self):
        self.assertIn(
            '{"route":"search","query":"คำค้นสั้น ๆ ที่รวมความต้องการและข้อจำกัดที่ยังเกี่ยวข้อง",'
            '"needs_nutrition":false,"exclude_previous":false,"search_type":"standard",'
            '"context_mode":"new","retain_type":false}',
            prompts.CHAT_ROUTER_PROMPT,
        )

    def test_recipe_context_keeps_question_and_sources_in_order(self):
        self.assertEqual(
            prompts.build_recipe_context("อยากได้เมนู", ["[S1] ข้าวต้ม"]),
            "อยากได้เมนู\n\nสูตรอ้างอิงที่ค้นพบ:\n[S1] ข้าวต้ม",
        )
        self.assertEqual(
            prompts.build_recipe_context("อยากได้เมนู", []),
            "อยากได้เมนู\n\nสูตรอ้างอิงที่ค้นพบ:\nไม่มีสูตรที่ตรง",
        )

    def test_answer_prompt_options_keep_their_existing_sections(self):
        plain, no_evidence = prompts.build_answer_system_prompt(
            allergy_sensitive=False, require_evidence=False, require_source=False
        )
        self.assertTrue(plain.startswith(prompts.CHAT_ANSWER_PROMPT))
        self.assertIn("ก่อนตอบ ตรวจคำตอบกับหลักฐาน", plain)
        self.assertEqual(no_evidence, "")

        allergy, evidence = prompts.build_answer_system_prompt(
            allergy_sensitive=True, require_evidence=True, require_source=True
        )
        self.assertTrue(allergy.startswith(prompts.CHAT_ALLERGY_RECIPE_PROMPT))
        self.assertIn("เพิ่ม evidence เป็น JSON array", allergy)
        self.assertIn("ระบบจะแสดงข้อควรระวังแยกต่างหาก", allergy)
        self.assertIn("ใส่รหัสแหล่ง", allergy)
        self.assertEqual(evidence, prompts.build_answer_system_prompt(
            allergy_sensitive=False, require_evidence=True, require_source=False
        )[1])

    def test_review_and_retry_prompts_use_the_requested_evidence_mode(self):
        _, evidence = prompts.build_answer_system_prompt(
            allergy_sensitive=False, require_evidence=True, require_source=False
        )
        review = prompts.build_review_system_prompt(evidence, allergy_sensitive=False)
        self.assertTrue(review.startswith(prompts.CHAT_REVIEW_PROMPT))
        self.assertIn("ตรวจแต่ละข้ออ้างแยกตามสูตรที่ระบุ", review)
        self.assertIn(evidence, review)
        allergy_review = prompts.build_review_system_prompt(evidence, allergy_sensitive=True)
        self.assertEqual(allergy_review, prompts.CHAT_ALLERGY_RECIPE_PROMPT + evidence)
        self.assertNotIn("evidence", prompts.build_json_repair_request(require_evidence=False))
        self.assertIn("evidence", prompts.build_json_repair_request(require_evidence=True))

    def test_patient_recipe_answers_require_direct_health_evidence(self):
        self.assertIn("สูตรอาหารไม่ใช่หลักฐานทางการแพทย์", prompts.CHAT_ANSWER_PROMPT)
        self.assertIn("ข้ออ้างเรื่องความเหมาะสม", prompts.CHAT_REVIEW_PROMPT)

    def test_recipe_specific_prompt_context_has_named_builders(self):
        self.assertEqual(
            prompts.build_adaptation_question("นม", "น้ำ", "ใช้อะไรแทนได้"),
            "วัตถุดิบเดิมในสูตร: นม\nวัตถุดิบทดแทน: น้ำ\nคำถาม: ใช้อะไรแทนได้",
        )
        self.assertEqual(
            prompts.build_recommendation_question("แนะนำเมนู"),
            "แนะนำเมนู\nสำหรับคำแนะนำนี้ ตอบสั้น ๆ หนึ่งบรรทัดต่อสูตร โดยระบุชื่อสูตรและเหตุผลจากสูตร"
            " ห้ามบอกว่าวัตถุดิบที่ผู้ใช้มีเพียงพอ ห้ามเสนอการทดแทนหรือเมนูอื่น"
            " และห้ามบอกขั้นตอนหรือปริมาณจนกว่าผู้ใช้จะถาม",
        )

    def test_context_builders_do_not_add_unrequested_constraints(self):
        self.assertEqual(prompts.recipe_question_with_constraints("ขอเมนู", []), "ขอเมนู")
        self.assertEqual(
            prompts.recipe_question_with_constraints("ขอเมนู", ["เลี่ยงนม", "เลี่ยงรสเผ็ด"]),
            "ขอเมนู\nบริบทข้อจำกัดที่ยังใช้: เลี่ยงนม; เลี่ยงรสเผ็ด",
        )
        self.assertEqual(prompts.recipe_followup_question("ไข่ตุ๋น", "ขอวิธีทำ"),
                         "คำขอก่อนหน้า: ไข่ตุ๋น\nคำถามต่อ: ขอวิธีทำ")
        self.assertEqual(prompts.recipe_followup_question("", "ขอวิธีทำ"), "ขอวิธีทำ")

    def test_qwen_reranker_prompt_keeps_its_expected_format(self):
        self.assertEqual(
            qwen_prompt("ขอเมนูไข่", "[S1] ไข่เจียว"),
            "<Instruct>: Find Thai recipe documents that satisfy the user's requested dish, "
            "main ingredients, cooking method and explicit constraints.\n"
            "<Query>: ขอเมนูไข่\n<Document>: [S1] ไข่เจียว",
        )


if __name__ == "__main__":
    unittest.main()
