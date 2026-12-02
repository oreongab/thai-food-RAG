"""Evaluate serving-depth and extended-depth local recipe retrieval honestly.

Run each configuration in its own process: the engine reads depth at import.
The extended run is an experiment, not the <=20-result serving API.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from evaluation.judgments import read_eval_annotations, read_questions
from evaluation.legacy_metrics import precision_recall_at_k
from evaluation.run_local import reviewed_supplement, write_rows
from food_rag.api import app as api


def augmented_retrieve(engine, question):
    """Keep shortcut ordering; append general-search candidates experimentally."""
    with patch.object(engine, 'search_local_evidence', wraps=engine.search_local_evidence) as search:
        initial = engine.retrieve_recipes(question)
    if search.call_count or len(initial) >= engine.RERANK_K:
        return initial
    # Use the same entry point so constraints and time context are still applied.
    with patch.object(engine, 'quick_recipe_lookup', return_value=None), \
         patch.object(engine.focused, 'find_focused_recipe_matches', return_value=None):
        supplemental = engine.retrieve_recipes(question)
    seen = {row['recipe_key'] for row in initial}
    return (initial + [row for row in supplemental if row['recipe_key'] not in seen])[:engine.RERANK_K]


def run(suites, augment_shortcuts=False, reviewed_pool=False, strict_audit=False):
    engine, _ = api.catalog()
    out = engine.ROOT / 'reports/evaluation/runs/local' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_depth')
    out.mkdir(parents=True)
    report = {'fetch_k': engine.FETCH_K, 'rerank_k': engine.RERANK_K,
              'mode': engine.search_mode(), 'build': engine.manifest['build_id'],
              'augment_shortcuts': augment_shortcuts, 'reviewed_pool_20261128': reviewed_pool,
              'strict_audit': strict_audit, 'suites': {}}
    for suite in suites:
        if reviewed_pool:
            from evaluation.review.reviewed_pool_comparison import load_review, apply_strict_audit
            cases, judgments = load_review(engine, suite)
            if strict_audit:
                judgments = apply_strict_audit(suite, judgments)
        else:
            if strict_audit:
                raise ValueError('strict audit requires reviewed pool')
            cases, judgments = read_eval_annotations(suite)
            judgments += reviewed_supplement(suite, engine)
        grades = {}
        for row in judgments:
            if row['review_status'] == 'approved':
                key = (row['query_id'], row['recipe_key'])
                if key in grades:
                    raise ValueError(f'duplicate judgment {key}')
                grades[key] = int(row['relevance_final'])
        recommendation = {row['query_id'] for row in cases if row['task_type'] == 'recommendation'}
        records, ranks = [], []
        for row in read_questions(suite):
            qid, question = row['ข้อ'], row['คำถาม']
            start = perf_counter()
            hits = augmented_retrieve(engine, question) if augment_shortcuts else engine.retrieve_recipes(question)
            elapsed_ms = (perf_counter() - start) * 1000
            keys = [hit['recipe_key'] for hit in hits]
            if len(set(keys)) != len(keys):
                raise ValueError(f'duplicate result {qid}')
            ranks.extend({'query_id': qid, 'rank': i, 'recipe_key': key} for i, key in enumerate(keys, 1))
            if qid not in recommendation:
                continue
            known = {key: value for (query, key), value in grades.items() if query == qid}
            detail = {'query_id': qid, 'returned': len(keys), 'elapsed_ms': round(elapsed_ms, 3)}
            for k in (5, 10, 20, 100):
                detail.update({f'{field}_{k}': value for field, value in precision_recall_at_k(keys, known, k).items()})
            records.append(detail)
        directory = out / suite
        directory.mkdir()
        write_rows(directory / 'rankings.csv', ('query_id', 'rank', 'recipe_key'), ranks)
        write_rows(directory / 'per_query.csv', list(records[0]), records)
        summary = {'queries': len(records), 'returned_distribution': dict(sorted(Counter(row['returned'] for row in records).items()))}
        question_path = Path(__file__).resolve().parent / 'questions' / f'{suite}.csv'
        summary['question_sha256'] = hashlib.sha256(question_path.read_bytes()).hexdigest()
        for k in (5, 10, 20, 100):
            def avg(field):
                vals = [row[f'{field}_{k}'] for row in records if row[f'{field}_{k}'] is not None]
                return {'mean': mean(vals) if vals else None, 'n': len(vals)}
            summary[str(k)] = {field: avg(field) for field in ('precision_lower', 'precision_upper', 'precision_if_judged', 'known_positive_recall', 'returned', 'unjudged')}
            summary[str(k)]['queries_with_k_results'] = sum(row['returned'] >= k for row in records)
        report['suites'][suite] = summary
    (out / 'scores.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('output:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', action='append', choices=('dev', 'test'))
    parser.add_argument('--augment-shortcuts', action='store_true')
    parser.add_argument('--reviewed-pool-20261128', action='store_true')
    parser.add_argument('--strict-evidence-audit', action='store_true')
    args = parser.parse_args()
    run(args.suite or ['dev', 'test'], augment_shortcuts=args.augment_shortcuts,
        reviewed_pool=args.reviewed_pool_20261128, strict_audit=args.strict_evidence_audit)
