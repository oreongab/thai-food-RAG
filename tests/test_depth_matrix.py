import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.experiments.depth_matrix import _score_method, _score_query


class DepthMatrixMetricTests(unittest.TestCase):
    def test_exact_precision_recall_ndcg_and_mrr(self):
        score = _score_query(["relevant", "irrelevant"], {"relevant": 3, "irrelevant": 0}, 5)
        self.assertEqual(score["precision_lower"], 0.2)
        self.assertEqual(score["precision_upper"], 0.2)
        self.assertEqual(score["precision_exact"], 0.2)
        self.assertEqual(score["known_positive_recall"], 1.0)
        self.assertEqual(score["ndcg_qrels_unknown_as_zero"], 1.0)
        self.assertEqual(score["ndcg_complete"], 1.0)
        self.assertEqual(score["mrr_lower"], 1.0)
        self.assertEqual(score["mrr_upper"], 1.0)
        self.assertTrue(score["mrr_exact"])

    def test_unjudged_result_produces_precision_and_mrr_bounds(self):
        score = _score_query(["unjudged", "relevant"], {"relevant": 2}, 5)
        self.assertEqual(score["precision_lower"], 0.2)
        self.assertEqual(score["precision_upper"], 0.4)
        self.assertIsNone(score["precision_exact"])
        self.assertEqual(score["known_positive_recall"], 1.0)
        self.assertIsNotNone(score["ndcg_qrels_unknown_as_zero"])
        self.assertIsNone(score["ndcg_complete"])
        self.assertEqual(score["mrr_lower"], 0.0)
        self.assertEqual(score["mrr_upper"], 1.0)
        self.assertFalse(score["mrr_exact"])

    def test_empty_positive_pool_has_no_recall_or_ndcg(self):
        score = _score_query(["known_irrelevant"], {"known_irrelevant": 0}, 100)
        self.assertEqual(score["precision_lower"], 0.0)
        self.assertEqual(score["precision_upper"], 0.0)
        self.assertIsNone(score["known_positive_recall"])
        self.assertIsNone(score["ndcg_qrels_unknown_as_zero"])
        self.assertEqual(score["mrr_lower"], 0.0)
        self.assertEqual(score["mrr_upper"], 0.0)

    def test_score_method_emits_each_requested_cutoff(self):
        cases = [
            {"query_id": "q1", "task_type": "recommendation"},
            {"query_id": "q2", "task_type": "named_recipe"},
        ]
        judgments = [{"query_id": "q1", "recipe_key": "r1", "review_status": "approved",
                      "relevance_final": "3"}]
        rankings = [{"query_id": "q1", "rank": 1, "recipe_key": "r1"}]
        with TemporaryDirectory() as tmp:
            scores = _score_method("dev", cases, judgments, rankings, "sample", Path(tmp),
                                   cutoffs=(5, 20, 100))
        self.assertEqual(set(scores["recommendation"]), {"5", "20", "100"})
        self.assertEqual(scores["recommendation"]["5"]["precision_lower"]["mean"], 0.2)
        self.assertEqual(scores["recommendation"]["100"]["query_count"], 1)
        self.assertEqual(scores["named_recipe"]["20"]["query_count"], 1)


if __name__ == "__main__":
    unittest.main()
