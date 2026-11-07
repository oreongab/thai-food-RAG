"""Deterministic Phase 1 recipe preparation. Restricted data stays local."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / 'data/raw/pythainlp/train.parquet'
CHOK = ROOT / 'data/quarantine/chokf/source.csv'
OUTPUT = ROOT / 'data/processed/recipes_master.csv'
REPORT = ROOT / 'reports/data_quality'
PY_SHA = 'a626afdc1742070ea63c767cec50a8941c165d0fc99c1fcae4be310a92656836'
CHOK_SHA = 'cdc296ed9107f6ad795a2150434e50d44a9b5c773bdd15571100cec90dabd3e6'
REV = '1787e78555f8faf2980b1db237450ceda37a8356'
SRC = f'https://huggingface.co/datasets/pythainlp/thai_food_v1.0/tree/{REV}'
FIELDS = ['recipe_id', 'name_th', 'name_original', 'ingredients', 'instructions', 'source_refs', 'source_text', 'quality_flags']


def clean(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', s or '')).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_pythai(row, index):
    name = clean(row.get('name'))
    raw = row.get('text') or ''
    rid = 'pyt-' + hashlib.sha256((str(index) + '\0' + name + '\0' + raw).encode()).hexdigest()[:16]
    sections = re.split(r'(?m)^##\s*(.*?)\s*$', raw)
    ingredients, instructions, unknown = [], [], []
    for heading, body in zip(sections[1::2], sections[2::2]):
        heading = clean(heading)
        body = body.strip()
        if not body:
            continue
        if heading.startswith('วิธ') or heading in ('การปรุง', 'ทำไส้', 'การจัดลงลังถึงนึ่ง'):
            instructions.append({'heading': heading, 'original': body})
        elif heading.startswith('เครื่อง') or heading in ('น้ำพริกเครื่องปรุง', 'น้ำจิ้ม', 'เนื้อแกง'):
            lines = [clean(x) for x in re.findall(r'(?m)^\s*-\s*(.+)$', body)]
            ingredients.extend({'original': x, 'group': heading} for x in lines if x)
            if not lines:
                unknown.append('ingredient_section_unstructured')
        else:
            unknown.append('unclassified_section')
    # These three source rows contain preparation text without a 'วิธีทำ' heading.
    # The overrides are tied to the checksum-verified source revision.
    if not instructions and index in (45, 104, 123):
        if index == 104:
            body = sections[-1].strip()  # instructions follow the ingredient list
        else:
            body = raw.partition('\n')[2].strip()
        if body:
            instructions.append({'heading': 'ข้อความวิธีทำในต้นฉบับ (ไม่แยกส่วน)', 'original': body})
            unknown.append('manual_structure_review')
    flags = list(dict.fromkeys(unknown))
    if not ingredients:
        flags.append('ingredients_unparsed')
    if len(instructions) == 1:
        flags.append('instructions_unsplit')
    if re.search(r'เหมือน.*(สูตร|ทุกอย่าง|วิธีอื่น|หมู)|ดูวิธี', raw):
        flags.append('possible_cross_recipe_reference')
    flags.append('source_text_needs_review')
    return {'recipe_id': rid, 'name_th': name, 'name_original': row.get('name') or '',
            'ingredients': ingredients, 'instructions': instructions,
            'source_refs': [{'dataset': 'pythainlp/thai_food_v1.0', 'revision': REV, 'row_index': index, 'url': SRC}],
            'source_text': raw, 'quality_flags': flags}


def parse_chok(row, index):
    """Parse for local quarantine inspection only; no automatic license approval."""
    name = clean(row.get('ชื่อเมนู'))
    ingredients = []
    for column, group in [('วัตถุดิบ (Ingredients)', 'วัตถุดิบ'), ('เครื่องปรุง (Seasonings)', 'เครื่องปรุง')]:
        ingredients += [{'original': clean(x), 'group': group} for x in (row.get(column) or '').split(',') if clean(x)]
    instructions = clean(row.get('วิธีทำ (Instructions)'))
    return {'name_th': name, 'ingredients': ingredients, 'instructions': [{'heading': 'วิธีทำ', 'original': instructions}] if instructions else [], 'row_index': index}


def jsonstr(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def run():
    import pyarrow.parquet as pq
    if not RAW.is_file() or digest(RAW) != PY_SHA:
        raise SystemExit('Missing or checksum-mismatched PyThaiNLP source; see README.')
    rows = pq.read_table(RAW).to_pylist()
    parsed = [parse_pythai(row, i) for i, row in enumerate(rows)]
    valid, excluded = [], []
    for r in parsed:
        if not r['name_th'] or not r['instructions']:
            excluded.append((r['recipe_id'], 'missing_name' if not r['name_th'] else 'missing_instructions'))
        else:
            valid.append(r)
    # Same normalized name: choose most complete ingredient list, then longest instruction, then stable id.
    groups = {}
    for r in valid:
        groups.setdefault(clean(r['name_th']).casefold(), []).append(r)
    kept, decisions, exact = [], [], 0
    for group in groups.values():
        group.sort(key=lambda r: (-len(r['ingredients']), -sum(len(s['original']) for s in r['instructions']), r['recipe_id']))
        winner = group[0]
        kept.append(winner)
        for other in group[1:]:
            same = clean(winner['source_text']) == clean(other['source_text'])
            if same:
                winner['source_refs'].extend(other['source_refs'])
                exact += 1
            decisions.append((winner['recipe_id'], other['recipe_id'], 'same_name_exact' if same else 'same_name_different_text', 'merge_exact' if same else 'exclude_same_name', '1.000'))
    kept.sort(key=lambda r: r['recipe_id'])
    for i, a in enumerate(kept):
        for b in kept[i+1:]:
            score = SequenceMatcher(None, clean(a['name_th']), clean(b['name_th'])).ratio()
            if score >= 0.8:
                decisions.append((a['recipe_id'], b['recipe_id'], 'similar_name', 'needs_review', f'{score:.3f}'))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n'); w.writeheader()
        for r in kept:
            w.writerow({k: jsonstr(r[k]) if isinstance(r[k], (list, dict)) else r[k] for k in FIELDS})
    with (REPORT / 'duplicate_candidates.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['recipe_id_a', 'recipe_id_b', 'reason', 'decision', 'name_similarity']); w.writerows(decisions)
    with (REPORT / 'excluded.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['recipe_id', 'reason']); w.writerows(excluded)
    chok_count = 'ไม่ได้อ่าน (ไม่มีไฟล์ local)'
    if CHOK.exists():
        if digest(CHOK) != CHOK_SHA:
            raise SystemExit('Checksum-mismatched ChokF source')
        with CHOK.open(encoding='utf-8-sig', newline='') as f:
            chok_count = str(sum(1 for _ in csv.DictReader(f)))
    flags = Counter(flag for r in kept for flag in r['quality_flags'])
    near = sum(d[3] == 'needs_review' for d in decisions)
    excluded_names = sum(d[3] == 'exclude_same_name' for d in decisions)
    lines = ['# รายงานคุณภาพข้อมูล', '', 'สร้างจาก pipeline ที่ตรึง revision และ checksum; จำนวนเป็นผลจริง', '',
             f'- PyThaiNLP raw rows: {len(rows)}', f'- parse ทั้งหมด: {len(parsed)}', f'- parser ไม่พบชื่อหรือหัวข้อวิธีทำ (exclude): {len(excluded)}',
             f'- exact duplicates ที่ merge: {exact}', f'- ชื่อซ้ำแต่ข้อความต่างที่ตัดออก: {excluded_names}',
             f'- คู่ชื่อใกล้เคียงรอตรวจ: {near}', f'- สูตรที่เหลือใน CSV: {len(kept)}',
             f'- ChokF rows ใน quarantine: {chok_count}; นำเข้า master: 0', '', '## Quality flags', '']
    lines += [f'- `{k}`: {v}' for k, v in sorted(flags.items())]
    lines += ['', 'ชื่อเดียวกันเลือกจำนวนรายการวัตถุดิบมากที่สุด ตามด้วยความยาววิธีทำ แล้ว recipe_id; สูตรที่ต่างกันถูกตัดออกตามคำขอและไม่อ้างว่าเป็นสำเนาเดียวกัน',
              'คู่ชื่อใกล้เคียงเป็นเพียง candidate ไม่ใช่การยืนยันว่าซ้ำ; ไม่มีการตรวจคนโดยอัตโนมัติ',
              'แหล่ง PyThaiNLP ระบุ CC0 ระดับชุดข้อมูล แต่ยังไม่ยืนยันสิทธิ์ต้นทางรายสูตร: เก็บไฟล์สูตรและผลลัพธ์ไว้ local และไม่เผยแพร่จนตรวจเพิ่ม',
              'ChokF ระบุ CC BY 4.0 แต่ไม่มี provenance ต้นทางเพียงพอ จึงกักกันทั้งหมด; รายงานไม่มีข้อความสูตร', '']
    (REPORT / 'data_quality_report.md').write_text('\n'.join(lines), encoding='utf-8')
    assert len({r['recipe_id'] for r in kept}) == len(kept)
    assert len({clean(r['name_th']).casefold() for r in kept}) == len(kept)
    assert all(r['source_refs'] and r['instructions'] for r in kept)
    print(f'raw={len(rows)} excluded={len(excluded)} same_name_excluded={excluded_names} exact_merged={exact} candidates={near} master={len(kept)}')


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == '__main__':
    main()
