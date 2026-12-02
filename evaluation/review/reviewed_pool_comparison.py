"""Re-score two frozen rankings against one explicitly AI-reviewed label snapshot."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean

from evaluation.experiments.compare_local_runs import compare
from evaluation.judgments import read_csv, read_eval_annotations, read_questions
from evaluation.legacy_metrics import evaluate_retrieval, precision_recall_at_k
from evaluation.run_local import compare_groups, reviewed_supplement, write_rows
from food_rag.api import app as api

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'reports/evaluation/runs/local'
REVIEW = ROOT / 'evaluation/annotations/pooled_top5_20261128_ai.csv'
AUDIT = ROOT / 'evaluation/annotations/strict_evidence_audit_20261128.csv'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_review(engine, split):
    manifest = json.loads(REVIEW.with_suffix('.json').read_text(encoding='utf-8'))
    if engine.manifest['build_id'] != manifest['build']:
        raise ValueError('corpus build mismatch')
    for name, expected in manifest['sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'review snapshot mismatch: {name}')
    rows = [row for row in read_csv(REVIEW) if row['split'] == split]
    if len(rows) != manifest['counts'][split]:
        raise ValueError('review count mismatch')
    cases, judgments = read_eval_annotations(split)
    judgments += reviewed_supplement(split, engine)
    questions = {row['ข้อ']: row['คำถาม'] for row in read_questions(split)}
    seen = {(r['query_id'], r['recipe_key']) for r in judgments if r['review_status'] == 'approved'}
    for row in rows:
        pair = (row['query_id'], row['recipe_key'])
        if (pair in seen or row['review_status'] != 'ai_single_review' or not row['source_evidence']
                or row['question'] != questions.get(row['query_id'])):
            raise ValueError(f'invalid review {pair}')
        if digest_body(engine.documents_by_key[row['recipe_key']]['body']) != row['recipe_body_sha256']:
            raise ValueError(f'source body mismatch: {pair}')
        if int(row['relevance']) not in range(4):
            raise ValueError(f'invalid grade: {pair}')
        seen.add(pair)
        # Convert only in memory for the evaluator; the file retains AI review status.
        judgments.append({'query_id': row['query_id'], 'recipe_key': row['recipe_key'],
                          'relevance_final': row['relevance'], 'review_status': 'approved'})
    return cases, judgments


def digest_body(body):
    return hashlib.sha256(body.encode('utf-8')).hexdigest()


def apply_strict_audit(split, judgments):
    """Apply a proposed sensitivity analysis without mutating frozen qrels."""
    output = [dict(row) for row in judgments]
    lookup = {(row['query_id'], row['recipe_key']): row for row in output
              if row['review_status'] == 'approved'}
    for row in read_csv(AUDIT):
        if row['split'] != split:
            continue
        key = (row['query_id'], row['recipe_key'])
        target = lookup[key]
        if (target['relevance_final'] != row['original_grade'] or not row['evidence']
                or row['status'] != 'proposed_not_human_reviewed'):
            raise ValueError(f'audit snapshot mismatch: {key}')
        target['relevance_final'] = row['proposed_grade']
    return output


def run(split, baseline, candidate, strict_audit=False):
    compare(baseline, candidate, split)  # refuse incompatible historic snapshots
    engine, _ = api.catalog()
    for run_id in (baseline, candidate):
        metadata = json.loads((RUNS / run_id / 'scores.json').read_text(encoding='utf-8'))
        if metadata['build'] != engine.manifest['build_id']:
            raise ValueError(f'corpus build mismatch: {run_id}')
        if metadata['suites'][split]['question_sha256'] != digest(ROOT / 'evaluation/questions' / f'{split}.csv'):
            raise ValueError(f'question mismatch: {run_id}')
        for name in ('qrels.csv', 'cases.csv', 'pooled_top5_20261127.csv', 'pooled_top5_20261127.json'):
            if metadata['hashes'][name] != digest(ROOT / 'evaluation/annotations' / name):
                raise ValueError(f'historic judgment mismatch: {run_id}, {name}')
    cases, judgments = load_review(engine, split)
    if strict_audit:
        judgments = apply_strict_audit(split, judgments)
    ranks = []
    for run_id in (baseline, candidate):
        rows = [r for r in read_csv(RUNS / run_id / split / 'api.csv') if int(r['rank']) > 0]
        ranks.append(rows)
    _, prior_judgments = read_eval_annotations(split)
    prior_judgments += reviewed_supplement(split, engine)
    prior = {(row['query_id'], row['recipe_key']) for row in prior_judgments
             if row['review_status'] == 'approved'}
    expected = {(row['query_id'], row['recipe_key']) for row in read_csv(REVIEW) if row['split'] == split}
    actual = {(row['query_id'], row['recipe_key']) for ranking in ranks for row in ranking
              if int(row['rank']) <= 5 and (row['query_id'], row['recipe_key']) not in prior}
    if actual != expected:
        raise ValueError('reviewed Top 5 pool differs from supplied rankings')
    grades = defaultdict(dict)
    for row in judgments:
        if row['review_status'] == 'approved':
            grades[row['query_id']][row['recipe_key']] = int(row['relevance_final'])
    results = []
    for ranking in ranks:
        summary, details = evaluate_retrieval(cases, judgments, ranking, split=split)
        ordered = defaultdict(list)
        for row in sorted(ranking, key=lambda r: (r['query_id'], int(r['rank']))):
            ordered[row['query_id']].append(row['recipe_key'])
        for row in details:
            if row['task_type'] == 'recommendation':
                for k in (5, 10, 20):
                    row.update({f'{name}_{k}': value for name, value in precision_recall_at_k(
                        ordered[row['query_id']], grades[row['query_id']], k).items()})
        results.append((summary, {d['query_id']: d for d in details if d['task_type'] == 'recommendation'}))
    groups = {r['ข้อ']: r['กลุ่ม'] for r in read_csv(ROOT / 'evaluation/annotations/cases.csv') if r['ชุด'] == split}
    metrics = {}
    for metric in ('precision_at_5', 'recall_at_5', 'ndcg_at_5', 'known_positive_recall_at_5'):
        paired = {q: (a[metric], results[1][1][q][metric]) for q, a in results[0][1].items()
                  if a[metric] is not None and results[1][1][q][metric] is not None}
        delta = {q: b-a for q,(a,b) in paired.items()}
        metrics[metric] = {'n': len(delta), 'baseline': mean(a for a,b in paired.values()),
                           'candidate': mean(b for a,b in paired.values()),
                           'wins': sum(x > 1e-12 for x in delta.values()),
                           'ties': sum(abs(x) <= 1e-12 for x in delta.values()),
                           'losses': sum(x < -1e-12 for x in delta.values()),
                           'bootstrap': compare_groups(groups, delta)}
    for k in (5, 10, 20):
        metrics[f'at_{k}'] = [{name: mean(row[f'{name}_{k}'] for row in result[1].values())
                              for name in ('precision_lower', 'precision_upper', 'known_positive_recall', 'unjudged')}
                             for result in results]
    out = RUNS / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_review')
    out.mkdir(parents=True)
    for name, (_, rows) in zip(('baseline','candidate'), results):
        write_rows(out / f'{name}_per_query.csv', list(next(iter(rows.values())).keys()), rows.values())
    report = {'split': split, 'baseline': baseline, 'candidate': candidate,
              'judgments': 'snapshot 20261128: AI single-review, not independent human review',
              'review_csv_sha256': digest(REVIEW), 'strict_audit': strict_audit,
              'audit_csv_sha256': digest(AUDIT) if strict_audit else None, 'metrics': metrics}
    (out / 'scores.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2)); print('output:',out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev','test'), required=True)
    parser.add_argument('--baseline', default='20261127T163132925460Z')
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--strict-evidence-audit', action='store_true')
    args = parser.parse_args()
    run(args.split, args.baseline, args.candidate, strict_audit=args.strict_evidence_audit)
