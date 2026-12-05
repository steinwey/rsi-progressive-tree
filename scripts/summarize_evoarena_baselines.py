"""Summarize and compare EvoArena baseline runs (Base vs +EvoMem vs other runs).

Reports EvoArena Table 3 & Table 6 metrics from local run directories:
- Step Accuracy (resolved / evaluated steps)
- Chain Accuracy (full chain solved) and longest resolved prefix per chain
- PASS_TO_PASS regression rate (tasks with P2P failures and failed P2P test ratio)
- Total tokens (solver + EvoMem summarizer) and wall time
- EvoMem retrieval/injection and patch-store statistics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def _task_p2p_stats(task_dir: Path, task_id: str, selected_rollout: int | None) -> dict[str, Any]:
    """Read PASS_TO_PASS test counts from a task's SWE-bench report if available."""
    score_candidates = []
    if selected_rollout is not None:
        score_candidates.append(task_dir / f'rollout-{selected_rollout}' / 'score.json')
    score_candidates.extend([task_dir / 'score.json', task_dir / 'rollout-0' / 'score.json'])
    score = None
    for path in score_candidates:
        data = _read_json(path)
        if isinstance(data, dict):
            score = data
            break
    if not isinstance(score, dict):
        return {'available': False, 'p2p_passed': 0, 'p2p_failed': 0, 'has_regression': False}
    report_path = score.get('report')
    if not isinstance(report_path, str) or not Path(report_path).is_file():
        return {'available': False, 'p2p_passed': 0, 'p2p_failed': 0, 'has_regression': False}
    raw = _read_json(Path(report_path))
    if not isinstance(raw, dict):
        return {'available': False, 'p2p_passed': 0, 'p2p_failed': 0, 'has_regression': False}
    entry = raw.get(task_id) or (next(iter(raw.values())) if len(raw) == 1 else None)
    if not isinstance(entry, dict):
        return {'available': False, 'p2p_passed': 0, 'p2p_failed': 0, 'has_regression': False}
    p2p = (entry.get('tests_status') or {}).get('PASS_TO_PASS') or {}
    passed = len(p2p.get('success') or [])
    failed = len(p2p.get('failure') or [])
    return {
        'available': True,
        'p2p_passed': passed,
        'p2p_failed': failed,
        'has_regression': failed > 0,
    }


def summarize_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    config = _read_json(run_dir / 'config.json') or {}
    info = _read_json(run_dir / 'run-info.json') or {}
    summary = _read_json(run_dir / 'summary.json')
    reports = summary if isinstance(summary, list) else []

    evaluated = [r for r in reports if isinstance(r, dict) and r.get('success') is not None]
    resolved = sum(bool(r.get('success')) for r in evaluated)
    step_accuracy = (resolved / len(evaluated)) if evaluated else None

    by_chain: dict[str, list[dict[str, Any]]] = {}
    for rep in evaluated:
        chain = rep.get('chain')
        if isinstance(chain, dict) and chain.get('id'):
            by_chain.setdefault(str(chain['id']), []).append(rep)

    chains: dict[str, dict[str, Any]] = {}
    chains_solved = 0
    for cid, items in sorted(by_chain.items()):
        ordered = sorted(items, key=lambda r: int((r.get('chain') or {}).get('index', 0)))
        expected = int((ordered[0].get('chain') or {}).get('length') or len(ordered))
        solved_steps = sum(bool(r.get('success')) for r in ordered)
        prefix = 0
        for item in ordered:
            if item.get('success'):
                prefix += 1
            else:
                break
        chain_ok = len(ordered) == expected and solved_steps == expected
        if chain_ok:
            chains_solved += 1
        chains[cid] = {
            'steps_evaluated': len(ordered),
            'expected_length': expected,
            'steps_resolved': solved_steps,
            'step_accuracy': solved_steps / len(ordered),
            'longest_resolved_prefix': prefix,
            'chain_solved': chain_ok,
        }
    chain_accuracy = (chains_solved / len(chains)) if chains else None

    p2p_tasks_checked = 0
    p2p_tasks_regressed = 0
    p2p_total_passed = 0
    p2p_total_failed = 0

    injected_tasks = 0
    injected_chars_total = 0
    patches_added = 0
    evomem_tokens = 0

    for rep in reports:
        if not isinstance(rep, dict):
            continue
        task_id = str(rep.get('task_id') or '')
        task_dir = run_dir / task_id
        p2p = _task_p2p_stats(task_dir, task_id, rep.get('selected'))
        if p2p['available']:
            p2p_tasks_checked += 1
            if p2p['has_regression']:
                p2p_tasks_regressed += 1
            p2p_total_passed += p2p['p2p_passed']
            p2p_total_failed += p2p['p2p_failed']

        retrieval = _read_json(task_dir / 'evomem' / 'retrieval.json')
        if isinstance(retrieval, dict) and retrieval.get('injected'):
            injected_tasks += 1
            injected_chars_total += int(retrieval.get('rendered_chars') or 0)
        update = _read_json(task_dir / 'update.json')
        if isinstance(update, dict):
            patches_added += int(update.get('evomem_added') or 0)
            usage = update.get('evomem_usage')
            if isinstance(usage, dict):
                evomem_tokens += int(usage.get('input_tokens') or 0) + int(usage.get('output_tokens') or 0)

    total_tokens = sum(int(r.get('tokens') or 0) for r in reports if isinstance(r, dict))
    total_seconds = sum(float(r.get('seconds') or 0.0) for r in reports if isinstance(r, dict))
    p2p_task_rate = (p2p_tasks_regressed / p2p_tasks_checked) if p2p_tasks_checked else None
    p2p_test_total = p2p_total_passed + p2p_total_failed
    p2p_test_rate = (p2p_total_failed / p2p_test_total) if p2p_test_total else None

    return {
        'run_dir': str(run_dir),
        'label': info.get('label') or run_dir.name,
        'status': info.get('status') or 'unknown',
        'framework': config.get('skill_update_method') if config.get('evolve') else 'fixed_base',
        'model': (config.get('model') or {}).get('name'),
        'rollouts': config.get('rollouts'),
        'tasks_completed': len(reports),
        'tasks_evaluated': len(evaluated),
        'resolved': resolved,
        'step_accuracy': step_accuracy,
        'chain_accuracy': chain_accuracy,
        'chains': chains,
        'p2p_tasks_checked': p2p_tasks_checked,
        'p2p_tasks_regressed': p2p_tasks_regressed,
        'p2p_task_regression_rate': p2p_task_rate,
        'p2p_test_failure_rate': p2p_test_rate,
        'tokens': total_tokens,
        'evomem_tokens': evomem_tokens,
        'seconds': round(total_seconds, 2),
        'evomem_injected_tasks': injected_tasks,
        'evomem_avg_injected_chars': (injected_chars_total / injected_tasks) if injected_tasks else 0.0,
        'evomem_patches_stored': patches_added,
    }


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    def pct(val: float | None) -> str:
        return '-' if val is None else f'{val * 100:.1f}%'

    lines = [
        '| Run | Method | Model | Tasks | Step Acc | Chain Acc | P2P Regr (Tasks) | Injected | Patches | Tokens | Time (s) |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        tasks_str = f"{row['resolved']}/{row['tasks_evaluated']}" if row['tasks_evaluated'] else f"0/{row['tasks_completed']}"
        lines.append(
            f"| {row['label']} | {row['framework']} | {row['model'] or '-'} | {tasks_str} "
            f"| {pct(row['step_accuracy'])} | {pct(row['chain_accuracy'])} "
            f"| {pct(row['p2p_task_regression_rate'])} | {row['evomem_injected_tasks']} "
            f"| {row['evomem_patches_stored']} | {row['tokens']:,} | {row['seconds']:.1f} |"
        )
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path, help='One or more run directories to summarize')
    parser.add_argument('--json', action='store_true', help='Output JSON instead of Markdown table')
    args = parser.parse_args()
    rows = [summarize_run(path) for path in args.runs]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        print(format_markdown_table(rows))


if __name__ == '__main__':
    main()
