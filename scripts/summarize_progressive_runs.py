"""Summarize progressive-tree runs and keep forecast hits apart from variant checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


_LEAF_DECISIONS = (
    'leaf_accepted',
    'm1_leaf_accepted',
    'm1_direct_leaf_accepted',
    'route_repaired_leaf_accepted',
    'pending_promoted',
    'stress_test_leaf_accepted',
    'open_leaf_accepted',
    'trace2skill_m0_leaf_accepted',
    'fallback_pass_leaf_accepted',
    'success_leaf_accepted',
)
_NOT_REJECTED = set(_LEAF_DECISIONS) | {
    'no_failure_evidence', 'origin_pass_leaf_merged', 'success_leaf_merged',
}
_PREDICTION_COUNTS = ('sealed_count', 'abstain_count', 'hit_count', 'expired_count')
_VARIANT_COUNTS = (
    'stress_test_count',
    'stress_boundary_verified_count',
    'stress_leaf_accepted_count',
    'stress_unverified_count',
)


def _read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def _zero_predictions():
    return {
        'sealed_count': 0, 'abstain_count': 0, 'abstain_rate': None,
        'hit_count': 0, 'expired_count': 0, 'hit_rate': None,
    }


def _zero_variants():
    return {key: 0 for key in _VARIANT_COUNTS}


def _task_dirs(run_dir: Path, summary):
    names = []
    if isinstance(summary, list):
        for report in summary:
            task_id = report.get('task_id') if isinstance(report, dict) else None
            if isinstance(task_id, str) and task_id and task_id not in names:
                names.append(task_id)
    if names:
        return [run_dir / name for name in names]
    return [path for path in sorted(run_dir.iterdir())
            if path.is_dir() and (path / 'update.json').is_file()]


def summarize_run(run_dir: Path) -> dict:
    """Read one run. A directory without trees/ still returns a complete record."""
    run_dir = Path(run_dir).resolve()
    config = _read_json(run_dir / 'config.json') or {}
    summary = _read_json(run_dir / 'summary.json')
    checkpoint = _read_json(run_dir / 'checkpoint.json') or {}
    block = config.get('progressive_tree') if isinstance(config.get('progressive_tree'), dict) else {}
    enabled = block.get('enabled') is True
    prediction = block.get('prediction') if isinstance(block.get('prediction'), dict) else {}
    reports = summary if isinstance(summary, list) else []
    completed = checkpoint.get('completed')
    completed_tasks = len(completed) if isinstance(completed, list) else len(reports)
    tokens = sum(int(report.get('tokens') or 0) for report in reports if isinstance(report, dict))
    elapsed = sum(float(report.get('seconds') or 0) for report in reports if isinstance(report, dict))

    decisions = {name: 0 for name in _LEAF_DECISIONS}
    rejected = 0
    for folder in _task_dirs(run_dir, summary):
        update = _read_json(folder / 'update.json') or {}
        decision = update.get('tree_decision')
        if decision in decisions:
            decisions[decision] += 1
        elif isinstance(decision, str) and decision not in _NOT_REJECTED:
            rejected += 1
        success_leaf = update.get('success_tree_leaf')
        if (decision != 'success_leaf_accepted' and isinstance(success_leaf, dict)
                and success_leaf.get('written') is True and success_leaf.get('revised') is not True):
            decisions['success_leaf_accepted'] += 1

    pending = _read_json(run_dir / 'trees' / 'pending.json') or {}
    entries = pending.get('entries') if isinstance(pending, dict) else None
    unresolved = 0
    if isinstance(entries, list):
        unresolved = sum(isinstance(item, dict) and item.get('status') != 'promoted' for item in entries)

    diversities = []
    for folder in _task_dirs(run_dir, summary):
        audit = _read_json(folder / 'exploration-diversity.json')
        if isinstance(audit, dict):
            diversities.append(audit)
    if diversities:
        mean_first = sum(int(item.get('distinct_first_checks') or 0) for item in diversities) / len(diversities)
    else:
        mean_first = None
    diversity = {
        'mean_distinct_first_checks': mean_first,
        'pattern_broken_tasks': sum(bool(item.get('pattern_broken')) for item in diversities),
        'pseudo_diverse_tasks': sum(bool(item.get('pseudo_diverse_pairs')) for item in diversities),
        'open_edge_tasks': sum(bool(item.get('open_edge_rollouts')) for item in diversities),
    }

    metrics = _read_json(run_dir / 'trees' / 'prediction-metrics.json')
    if isinstance(metrics, dict):
        predictions = metrics.get('predictions') if isinstance(metrics.get('predictions'), dict) else _zero_predictions()
        variants = (metrics.get('variant_verifications')
                    if isinstance(metrics.get('variant_verifications'), dict) else _zero_variants())
    else:
        predictions = _zero_predictions()
        variants = _zero_variants()
    predictions = {key: predictions.get(key) for key in (*_PREDICTION_COUNTS, 'abstain_rate', 'hit_rate')}
    variants = {key: int(variants.get(key) or 0) for key in _VARIANT_COUNTS}

    return {
        'run_dir': str(run_dir),
        'name': run_dir.name,
        'run': {
            'progressive_enabled': enabled,
            'allocation': block.get('allocation') if enabled else None,
            'prediction_enabled': enabled and prediction.get('enabled') is True,
            'completed_tasks': completed_tasks,
            'initial_tree_version': checkpoint.get('initial_tree_version'),
            'final_tree_version': checkpoint.get('current_tree_version'),
            'total_tokens': tokens,
            'elapsed_seconds': elapsed,
        },
        'leaf_funnel': {
            **decisions,
            'pending_unresolved': unresolved,
            'rejected': rejected,
        },
        'diversity': diversity,
        'predictions': predictions,
        'variant_verifications': variants,
    }


def _cell(value):
    if value is None:
        return 'null'
    if isinstance(value, float):
        return f'{value:.3f}'.rstrip('0').rstrip('.')
    return str(value)


def format_markdown(summaries: list[dict]) -> str:
    lines = ['# Progressive run comparison', '']
    header = ['Run', 'Tree', 'Allocation', 'Prediction', 'Tasks', 'Tokens', 'Seconds',
              'Leaf', 'M1', 'M1 direct', 'Route repair', 'Promoted', 'Stress leaf', 'Open leaf',
              'T2S M0', 'Fallback pass', 'Success leaf', 'Pending', 'Rejected',
              'Mean first checks', 'Pattern broken', 'Pseudo diverse', 'Open edge',
              'Sealed', 'Abstain', 'Abstain rate', 'Hit', 'Expired', 'Hit rate',
              'Stress tests', 'Boundary verified', 'Stress leaf ledger', 'Unverified']
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '|'.join('---' for _ in header) + '|')
    for item in summaries:
        run = item['run']
        funnel = item['leaf_funnel']
        diversity = item['diversity']
        forecasts = item['predictions']
        checks = item['variant_verifications']
        cells = [
            f"`{item['name']}`",
            _cell(run['progressive_enabled']),
            _cell(run['allocation']),
            _cell(run['prediction_enabled']),
            _cell(run['completed_tasks']),
            _cell(run['total_tokens']),
            _cell(run['elapsed_seconds']),
            _cell(funnel['leaf_accepted']),
            _cell(funnel['m1_leaf_accepted']),
            _cell(funnel['m1_direct_leaf_accepted']),
            _cell(funnel['route_repaired_leaf_accepted']),
            _cell(funnel['pending_promoted']),
            _cell(funnel['stress_test_leaf_accepted']),
            _cell(funnel['open_leaf_accepted']),
            _cell(funnel['trace2skill_m0_leaf_accepted']),
            _cell(funnel['fallback_pass_leaf_accepted']),
            _cell(funnel['success_leaf_accepted']),
            _cell(funnel['pending_unresolved']),
            _cell(funnel['rejected']),
            _cell(diversity['mean_distinct_first_checks']),
            _cell(diversity['pattern_broken_tasks']),
            _cell(diversity['pseudo_diverse_tasks']),
            _cell(diversity['open_edge_tasks']),
            _cell(forecasts['sealed_count']),
            _cell(forecasts['abstain_count']),
            _cell(forecasts['abstain_rate']),
            _cell(forecasts['hit_count']),
            _cell(forecasts['expired_count']),
            _cell(forecasts['hit_rate']),
            _cell(checks['stress_test_count']),
            _cell(checks['stress_boundary_verified_count']),
            _cell(checks['stress_leaf_accepted_count']),
            _cell(checks['stress_unverified_count']),
        ]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append('Forecast hit rate counts later real tasks only. Variant stress receipts stay in the last four columns.')
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description='Summarize one or more progressive-tree runs.')
    parser.add_argument('run_dirs', nargs='+', help='Run directories to compare')
    parser.add_argument('--json', dest='json_path', help='Optional path for the JSON summary')
    parser.add_argument('--markdown', dest='markdown_path', help='Optional path for the comparison table')
    args = parser.parse_args()
    summaries = [summarize_run(Path(path)) for path in args.run_dirs]
    payload = json.dumps(summaries, ensure_ascii=False, indent=2)
    print(payload)
    if args.json_path:
        destination = Path(args.json_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(payload + '\n', encoding='utf-8')
    if args.markdown_path:
        destination = Path(args.markdown_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(format_markdown(summaries), encoding='utf-8')


if __name__ == '__main__':
    main()
