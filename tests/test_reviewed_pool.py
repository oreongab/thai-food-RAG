import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.review.reviewed_pool_comparison import apply_strict_audit


class ReviewSnapshotTests(unittest.TestCase):
    def test_proposed_changes_are_separate_and_check_old_grade(self):
        original = [{'query_id': '1', 'recipe_key': 'recipe', 'relevance_final': '2',
                     'review_status': 'approved'}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'audit.csv'
            fields = ['split', 'query_id', 'recipe_key', 'original_grade', 'proposed_grade', 'evidence', 'status']
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({'split':'dev', 'query_id':'1', 'recipe_key':'recipe', 'original_grade':'2',
                                 'proposed_grade':'1', 'evidence':'no requested ingredient',
                                 'status':'proposed_not_human_reviewed'})
            with patch('evaluation.review.reviewed_pool_comparison.AUDIT', path):
                result = apply_strict_audit('dev', original)
                self.assertEqual(result[0]['relevance_final'], '1')
                self.assertEqual(original[0]['relevance_final'], '2')
                with self.assertRaises(ValueError):
                    apply_strict_audit('dev', result)


if __name__ == '__main__':
    unittest.main()
