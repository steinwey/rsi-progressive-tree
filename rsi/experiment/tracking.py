"""Local experiment totals, including Trace2Skill usage."""


def task_complete(report):
    if report.get('phase') == 'train':
        return (report.get('success') is None and report.get('selected') is None
                and report.get('supervision_complete') is True
                and sorted(report.get('graded_rollouts', [])) in ([0], list(range(5))))
    if report.get('phase') == 'online_eval':
        selected = report.get('selected')
        graded = sorted(report.get('graded_rollouts', []))
        rollouts = int(report.get('rollouts') or 1)
        return (type(report.get('success')) is bool and type(selected) is int
                and selected in graded and graded in ([selected], list(range(rollouts))))
    return report.get('phase') == 'test' and type(report.get('success')) is bool


def _chain_metrics(evaluated):
    by_chain = {}
    for report in evaluated:
        chain = report.get('chain')
        if not isinstance(chain, dict) or not chain.get('id'):
            continue
        by_chain.setdefault(str(chain['id']), []).append(report)
    if not by_chain:
        return None
    chains = {}
    solved_chains = 0
    for chain_id, items in sorted(by_chain.items()):
        ordered = sorted(items, key=lambda r: int((r.get('chain') or {}).get('index', 0)))
        expected = int((ordered[0].get('chain') or {}).get('length') or len(ordered))
        resolved_steps = sum(bool(r.get('success')) for r in ordered)
        prefix = 0
        for r in ordered:
            if r.get('success'):
                prefix += 1
            else:
                break
        complete_and_solved = len(ordered) == expected and resolved_steps == expected
        if complete_and_solved:
            solved_chains += 1
        chains[chain_id] = {
            'steps_evaluated': len(ordered),
            'expected_length': expected,
            'steps_resolved': resolved_steps,
            'step_accuracy': resolved_steps / len(ordered),
            'longest_resolved_prefix': prefix,
            'chain_solved': complete_and_solved,
        }
    return {
        'chain_count': len(chains),
        'chains_solved': solved_chains,
        'chain_accuracy': solved_chains / len(chains),
        'chains': chains,
    }


def summary_metrics(reports):
    scored = [r for r in reports if r.get('success') is not None]
    resolved = sum(bool(r['success']) for r in scored)
    totals = {key: sum(r.get(key, 0) for r in reports)
              for key in ('input_tokens', 'output_tokens', 'seconds', 'group_seconds',
                          'skill_update_seconds')}
    totals.update(tasks=len(reports), scored=len(scored))
    evaluated = [r for r in reports if r.get('phase') != 'train']
    if evaluated:
        totals.update(resolved=resolved, accuracy=resolved / len(evaluated),
                      scoring_coverage=len(scored) / len(evaluated))
        pass_k = [r for r in evaluated if type(r.get('pass_at_k')) is bool]
        if pass_k:
            totals['pass_at_k_resolved'] = sum(bool(r['pass_at_k']) for r in pass_k)
            totals['pass_at_k_accuracy'] = totals['pass_at_k_resolved'] / len(pass_k)
        route_rates = [r['route_pass_rate'] for r in evaluated if isinstance(r.get('route_pass_rate'), (int, float))]
        if route_rates:
            totals['avg_route_accuracy'] = sum(route_rates) / len(route_rates)
        chain_stats = _chain_metrics(evaluated)
        if chain_stats is not None:
            totals.update(chain_stats)
    totals['training_tasks'] = sum(r.get('phase') == 'train' for r in reports)
    totals['supervised_routes'] = sum(len(r.get('graded_rollouts', [])) for r in reports if r.get('phase') == 'train')
    totals['tokens'] = totals['input_tokens'] + totals['output_tokens']
    return totals
