import csv
import hashlib
import json
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / 'backend/data/prepare_recipes.ipynb'


def load_pipeline_notebook():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    module = types.ModuleType('recipe_pipeline')
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code' and 'not-for-tests' not in cell.get('metadata', {}).get('tags', []):
            exec(''.join(cell['source']), module.__dict__)
    return module


p = load_pipeline_notebook()


class PipelineTests(unittest.TestCase):
    def test_pythai_parser_preserves_source_ingredients_and_steps(self):
        text = '# ไข่\n## เครื่องปรุง\n- ไข่ 2 ฟอง\n- เกลือ\n## วิธีทำ\nตอกไข่แล้วทอด'
        row = p.parse_pythai({'name': ' ไข่ ', 'text': text}, 0)
        self.assertEqual(row['name_th'], 'ไข่')
        self.assertEqual(row['ingredients'], 'ไข่ 2 ฟอง | เกลือ')
        self.assertIn('ตอกไข่แล้วทอด', row['instructions'])
        self.assertEqual(row['source_rows'], '0')

    def test_chokf_combines_columns_without_splitting_parentheses(self):
        source = {'ชื่อเมนู': 'ไข่', 'วัตถุดิบ (Ingredients)': 'ไข่, ข้าว (ขาว, แดง)',
                  'เครื่องปรุง (Seasonings)': 'เกลือ, ไข่', 'วิธีทำ (Instructions)': 'ทอด'}
        row = p.parse_chok(source, 4)
        self.assertEqual(row['ingredients'], 'ไข่ | ข้าว (ขาว, แดง) | เกลือ')
        self.assertEqual(row['instructions'], 'ทอด')
        self.assertEqual(row['source_rows'], '4')

    @unittest.skipUnless(p.RAW.exists() and p.CHOK.exists(), 'requires pinned local sources')
    def test_rebuild_matches_published_csv_and_preserves_invariants(self):
        original_output, original_report = p.OUTPUT, p.REPORT
        try:
            with tempfile.TemporaryDirectory(prefix='thai-food-test-') as directory:
                p.OUTPUT = Path(directory) / 'recipes.csv'
                p.REPORT = Path(directory) / 'reports'
                first_rows = p.run()
                files = [p.OUTPUT, p.REPORT / 'data_quality_report.md', p.REPORT / 'duplicate_candidates.csv',
                         p.REPORT / 'excluded.csv', p.REPORT / 'near_duplicate_candidates.csv']
                first = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]
                p.run()
                self.assertEqual(first, [hashlib.sha256(path.read_bytes()).hexdigest() for path in files])
                self.assertEqual(p.OUTPUT.read_bytes(), original_output.read_bytes())
                with p.OUTPUT.open(encoding='utf-8', newline='') as f:
                    reader = csv.DictReader(f)
                    self.assertEqual(reader.fieldnames, ['รหัสสูตร', 'ชื่อเมนู', 'วัตถุดิบ', 'วิธีทำ', 'แหล่งที่มา', 'ลำดับแถวต้นทาง'])
                    first_csv_row = next(reader)
                    self.assertEqual([first_csv_row[k] for k in reader.fieldnames], [first_rows[0][key] for key in p.FIELDS])
                self.assertEqual(len(first_rows), 1137)
                self.assertEqual(len(first_rows), len({r['recipe_id'] for r in first_rows}))
                self.assertEqual(len(first_rows), len({p.name_key(r['name_th']) for r in first_rows}))
                groups = {p.name_key(p.GROUP_EQUIVALENT_NAMES.get(r['name_th'], r['name_th'])) for r in first_rows}
                self.assertEqual(len(first_rows), len(groups))
                self.assertEqual({r['recipe_id'].split('-')[0] for r in first_rows}, {'pythainlp', 'chokf'})
                self.assertTrue(all(all(r[f] for f in p.FIELDS) for r in first_rows))
                wonton = next(r for r in first_rows if r['recipe_id'] == 'pythainlp-0034')
                self.assertIn(p.WONTON_URL, wonton['source_url'])
                self.assertIn('ขั้นตอนเพิ่มเติมจากสูตรอ้างอิงภายนอก', wonton['instructions'])
                sausage = next(r for r in first_rows if r['recipe_id'] == 'pythainlp-0062')
                self.assertEqual(sausage['source_rows'], '62|13')
                with (p.REPORT / 'near_duplicate_candidates.csv').open(encoding='utf-8', newline='') as f:
                    self.assertTrue(all(r['decision'] != 'needs_review' for r in csv.DictReader(f)))
        finally:
            p.OUTPUT, p.REPORT = original_output, original_report


if __name__ == '__main__':
    unittest.main()
