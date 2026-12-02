import unittest
from types import SimpleNamespace
from evaluation.experiments.depth_diagnostics import augmented_retrieve
from evaluation.legacy_metrics import precision_recall_at_k


class DepthMetricTest(unittest.TestCase):
    def test_unknown_short_and_duplicate_results(self):
        result = precision_recall_at_k(['a', 'a', 'b', 'unknown'], {'a': 3, 'b': 0, 'c': 2}, 10)
        self.assertEqual(result['precision_lower'], .1)
        self.assertEqual(result['precision_upper'], .2)
        self.assertIsNone(result['precision_if_judged'])
        self.assertEqual(result['known_positive_recall'], .5)
        self.assertEqual(result['returned'], 3)
        self.assertEqual(result['unjudged'], 1)

    def test_fully_judged_short_list_and_empty_positives(self):
        result = precision_recall_at_k(['a'], {'a': 0}, 100)
        self.assertEqual(result['precision_if_judged'], 0)
        self.assertIsNone(result['known_positive_recall'])
        self.assertEqual(result['returned'], 1)

    def test_nonpositive_cutoff_rejected(self):
        with self.assertRaises(ValueError):
            precision_recall_at_k([], {}, 0)

    def test_shortcut_augmentation_preserves_head_and_deduplicates(self):
        engine = SimpleNamespace(RERANK_K=3, focused=SimpleNamespace())
        engine.quick_recipe_lookup = lambda *args: ['a']
        engine.focused.find_focused_recipe_matches = lambda *args: None
        engine.search_local_evidence = lambda q: [{'recipe_key': 'a'}, {'recipe_key': 'b'}]

        def retrieve(question):
            if engine.quick_recipe_lookup(question):
                return [{'recipe_key': 'a'}]
            return engine.search_local_evidence(question)
        engine.retrieve_recipes = retrieve
        self.assertEqual([r['recipe_key'] for r in augmented_retrieve(engine, 'q')], ['a', 'b'])
