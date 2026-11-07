import csv
import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / 'backend/data/prepare_recipes.ipynb'


def load_pipeline_notebook():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    namespace = {'__name__': 'pipeline_notebook_tests'}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code' or 'not-for-tests' in cell.get('metadata', {}).get('tags', []):
            continue
        exec(''.join(cell['source']), namespace)
    return SimpleNamespace(**namespace)


p = load_pipeline_notebook()


class PipelineTests(unittest.TestCase):
    def test_parse_preserves_original_without_inventing_amounts(self):
        text = '# ไข่\n## เครื่องปรุง\n- ไข่ 2 ฟอง\n- เกลือ\n## วิธีทำ\nตอกไข่แล้วทอด'
        row = p.parse_pythai({'name': ' ไข่ ', 'text': text}, 0)
        self.assertEqual(row['source_text'], text)
        self.assertEqual(row['ingredients'], [{'original': 'ไข่ 2 ฟอง', 'group': 'เครื่องปรุง'}, {'original': 'เกลือ', 'group': 'เครื่องปรุง'}])
        self.assertEqual(row['instructions'][0]['original'], 'ตอกไข่แล้วทอด')
        self.assertEqual(row, p.parse_pythai({'name': ' ไข่ ', 'text': text}, 0))
        self.assertNotEqual(row['recipe_id'], p.parse_pythai({'name': ' ไข่ ', 'text': text}, 1)['recipe_id'])

    def test_chokf_fields_stay_separate(self):
        row = p.parse_chok({'ชื่อเมนู': 'ก', 'วัตถุดิบ (Ingredients)': 'ไข่, ข้าว', 'เครื่องปรุง (Seasonings)': 'เกลือ', 'วิธีทำ (Instructions)': 'ทอด'}, 0)
        self.assertEqual([i['group'] for i in row['ingredients']], ['วัตถุดิบ', 'วัตถุดิบ', 'เครื่องปรุง'])
        self.assertEqual(row['instructions'][0]['original'], 'ทอด')

    @unittest.skipUnless(p.RAW.exists(), 'requires pinned local source')
    def test_pipeline_is_repeatable_and_csv_valid(self):
        p.run()
        paths = [p.OUTPUT, p.REPORT / 'data_quality_report.md', p.REPORT / 'duplicate_candidates.csv', p.REPORT / 'excluded.csv']
        before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        p.run()
        self.assertEqual(before, [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])
        with p.OUTPUT.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len({r['recipe_id'] for r in rows}))
        self.assertEqual(len(rows), len({p.clean(r['name_th']).casefold() for r in rows}))
        for row in rows:
            self.assertTrue(json.loads(row['source_refs']))
            self.assertTrue(json.loads(row['instructions']))
            self.assertTrue(row['source_text'])
            json.loads(row['ingredients'])
            json.loads(row['quality_flags'])


if __name__ == '__main__':
    unittest.main()
