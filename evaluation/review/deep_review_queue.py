"""Pool unjudged candidates with method and rank hidden for reproducible review."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import random
from pathlib import Path

from evaluation.judgments import read_csv, read_questions
from evaluation.review.reviewed_pool_comparison import load_review, REVIEW, digest
from evaluation.run_local import write_rows
from food_rag.api import app as api

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'reports/evaluation/runs/local'


def run(split, cutoff, inputs, seed=42):
    engine, _ = api.catalog()
    _, judgments = load_review(engine, split)
    known = {(r['query_id'], r['recipe_key']) for r in judgments if r['review_status'] == 'approved'}
    questions = {r['ข้อ']:r['คำถาม'] for r in read_questions(split)}
    pairs = set()
    for path in inputs:
        scores = json.loads((path.parent.parent / 'scores.json').read_text(encoding='utf-8'))
        if scores.get('build') != engine.manifest['build_id']:
            raise ValueError(f'corpus build mismatch: {path}')
        question_path = ROOT / 'evaluation/questions' / f'{split}.csv'
        if scores['suites'][split].get('question_sha256') != digest(question_path):
            raise ValueError(f'question snapshot mismatch: {path}')
        for row in read_csv(path):
            rank = int(row['rank'])
            pair = (row['query_id'], row['recipe_key'])
            if 0 < rank <= cutoff and pair not in known:
                if pair[0] not in questions or pair[1] not in engine.documents_by_key:
                    raise ValueError(f'unknown candidate {pair}')
                pairs.add(pair)
    shuffled = sorted(pairs)
    random.Random(seed).shuffle(shuffled)
    out = RUNS / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_deep_queue')
    out.mkdir(parents=True)
    queue = []
    for i, (qid, key) in enumerate(shuffled, 1):
        doc = engine.documents_by_key[key]
        queue.append({'review_id': f'{split}-{i:05}', 'query_id': qid, 'question': questions[qid],
                      'recipe_key': key, 'recipe_body_sha256': hashlib.sha256(doc['body'].encode()).hexdigest(),
                      'grade': '', 'evidence': '', 'reviewer': ''})
    fields = ('review_id','query_id','question','recipe_key','recipe_body_sha256','grade','evidence','reviewer')
    write_rows(out / 'queue.csv', fields, queue)
    manifest = {'split': split, 'cutoff': cutoff, 'seed': seed, 'pairs': len(queue),
                'build':engine.manifest['build_id'], 'inputs': {str(p):digest(p) for p in inputs},
                'known_review_sha256':digest(REVIEW), 'queue_sha256':digest(out / 'queue.csv'),
                'note':'rank and method hidden in queue; reviewer may know them from other sources'}
    (out / 'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2));print('output:',out)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=('dev','test'), required=True)
    p.add_argument('--cutoff', type=int, choices=(10,100),required=True)
    p.add_argument('rankings', nargs='+', type=Path)
    args=p.parse_args()
    run(args.split,args.cutoff,args.rankings)
