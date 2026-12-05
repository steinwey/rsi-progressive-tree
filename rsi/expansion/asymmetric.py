"""Asymmetric skill evolution: success analysis and failure expansion share one pre-task snapshot."""
from __future__ import annotations

import json
from pathlib import Path

from rsi.core.common import write_json
from rsi.expansion.config import expansion_settings
from rsi.expansion.mechanism import check_block_accepted, find_block_unit_id, parse_json_reply, stage_temp_pool
from rsi.expansion.pipeline import run_task_expansion
from rsi.skills.directory import editable, read_skill_directory
from rsi.skills.markdown_units import parse_experience_units
from rsi.skills.protected_blocks import insert_block
from rsi.skills.store import SkillProposalRejected

MERGE_SYSTEM_PROMPT = """You compare Skill experience blocks. You do not write SKILL.md.
BLOCK_EQUIVALENCE: decide whether one newly added success-branch block and one failure-branch block that already passed checks express the same applicability condition and the same action.
The same topic is not equivalence. A different command, check, or test step is independent and must be kept.
Return ONLY JSON:
{"pairs":[{"success_id":"...","failure_id":"...","decision":"keep_both|dedupe|keep_independent_steps","independent_steps":["exact substrings of the success block"]}]}
- keep_both: not the same rule. The program keeps both texts verbatim.
- dedupe: the same rule. The program drops that success block and keeps the failure block verbatim.
- keep_independent_steps: the same rule, and the success block also contains operations or tests absent from the failure block. independent_steps must be copied exactly from the success block.
Omit unrelated pairs. Do not rewrite either block and do not return a SKILL.md document.
"""


def _canon(text: str | None) -> str:
    return (text or '').replace('\r\n', '\n').replace('\r', '\n').rstrip() + '\n'


def added_experience_units(before: str, after: str):
    """Experience items present in `after` but not in `before`. Marked mechanism items are excluded."""
    old = {unit.fingerprint for unit in parse_experience_units(before or '')}
    found = []
    for unit in parse_experience_units(after or ''):
        if unit.fingerprint in old or 'rsi-protected-mark:' in unit.text or not unit.text.strip():
            continue
        found.append(unit)
    return found


def _retain_steps(unit_text: str, steps) -> str | None:
    kept = []
    for step in steps or []:
        if not isinstance(step, str) or not step.strip():
            continue
        if step.strip() not in unit_text:
            return None
        kept.append(step.strip())
    if not kept:
        return None
    lines = []
    for step in kept:
        lines.append(step if step.startswith(('-', '*')) else f'- {step}')
    return '\n'.join(lines) + '\n'


def _choose_pair(pairs: list[dict], unit_text: str, failure_ids: set[str]):
    """Prefer keeping an independent step over dropping the whole success block."""
    ranked = []
    for pair in pairs:
        if pair.get('failure_id') not in failure_ids:
            continue
        decision = pair.get('decision')
        if decision == 'keep_independent_steps':
            retained = _retain_steps(unit_text, pair.get('independent_steps'))
            if retained is None:
                continue
            ranked.append((0, 'keep_independent_steps', retained))
        elif decision == 'dedupe':
            ranked.append((1, 'dedupe', ''))
        elif decision == 'keep_both':
            ranked.append((2, 'keep_both', None))
    if not ranked:
        return 'keep_both', None
    ranked.sort(key=lambda item: item[0])
    return ranked[0][1], ranked[0][2]


def merge_branch_blocks(base_md: str, success_md: str, failure_blocks: list[dict], model_call) -> tuple[str, dict]:
    """Apply one bounded equivalence decision. Python writes the file; the model only classifies pairs.

    Failure block text is inserted verbatim. A success block is removed or trimmed only when the
    decision says it is the same rule. An unparsable reply keeps every block.
    """
    units = added_experience_units(base_md, success_md)
    blocks = [block for block in failure_blocks if (block.get('text') or '').strip()]
    meta = {'called': False, 'decisions': []}
    text = success_md or ''
    if units and blocks and model_call is not None:
        payload = {
            'success_blocks': [{'id': unit.id, 'text': unit.text.strip()} for unit in units],
            'failure_blocks': [{'id': block.get('id'), 'text': block['text'].strip()} for block in blocks],
        }
        meta['called'] = True
        try:
            raw = model_call(MERGE_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False))
            parsed = parse_json_reply(raw)
            pairs = parsed.get('pairs') if isinstance(parsed.get('pairs'), list) else []
        except Exception as exc:  # noqa: BLE001
            pairs = []
            meta['error'] = str(exc)
        failure_ids = {block.get('id') for block in blocks}
        edits = []
        for unit in units:
            matched = [pair for pair in pairs if isinstance(pair, dict) and pair.get('success_id') == unit.id]
            decision, replacement = _choose_pair(matched, unit.text, failure_ids)
            meta['decisions'].append({'success_id': unit.id, 'decision': decision})
            if decision == 'dedupe':
                edits.append((unit.start, unit.end, ''))
            elif decision == 'keep_independent_steps' and replacement:
                edits.append((unit.start, unit.end, replacement))
        for start, end, replacement in sorted(edits, key=lambda item: item[0], reverse=True):
            text = text[:start] + replacement + text[end:]
    for block in blocks:
        if block['text'].strip() not in text:
            text = insert_block(text, block['text'])
    return text, meta


def _empty_proposal(reason: str, completion: str = 'no_changes') -> dict:
    return {'changes': {}, 'reason': reason, 'completion': completion, 'evidence_rollouts': [],
            'changelog': [], 'model_changelog': []}


def _public(exp: dict) -> dict:
    return {key: value for key, value in exp.items() if not str(key).startswith('_') and key != 'changes'}


def _model_call(config, model_factory, hooks):
    supplied = (hooks or {}).get('model_call')
    if supplied is not None:
        return supplied
    from rsi.expansion.pipeline import _make_model_caller
    call, _usage = _make_model_caller(config, model_factory=model_factory)
    return call


def _recheck_selected(route_fn, recheck_task, repo, pool, seed_files, changes, bullet, config, folder,
                      model_factory, counter_factory) -> bool:
    temp_pool, candidate = stage_temp_pool(
        pool.root, repo, seed_files, changes, Path(folder) / 'route-recheck-pool',
        maintenance=getattr(pool, 'maintenance', None), training_run_id=f"{recheck_task.get('id', 'task')}-recheck",
    )
    unit_id = find_block_unit_id(temp_pool, repo, bullet)
    routed, _runtime, receipt = route_fn(
        recheck_task, temp_pool, seed_files, candidate, config, Path(folder) / 'route-recheck',
        model_factory=model_factory, counter_factory=counter_factory,
    )
    context = getattr(getattr(routed, 'context', None), 'text', '') or ''
    return check_block_accepted(bullet, context, receipt, unit_id)['injected']


def _as_ok(value) -> bool:
    if isinstance(value, dict):
        return bool(value.get('ok', value.get('injected')))
    return bool(value)


def run_asymmetric_evolution(task, repo, pool, seed_files, skill, results, scores, supervision, folder, config, *,
                             model_factory, counter_factory, prepared_evidence, evolve, route_fn, hooks=None) -> tuple[dict, dict]:
    """Run the success branch and the failure branch from the same snapshot and return one proposal."""
    arm = expansion_settings(config)['asymmetric']
    folder = Path(folder)
    hooks = dict(hooks or {})
    base_files = read_skill_directory(skill, directory_schema=1)
    base_md = base_files.get('SKILL.md', '')
    success_ids = [rid for rid, score in sorted(scores.items())
                   if score.get('graded', True) is not False and score.get('success') is True]
    failure_ids = [rid for rid, score in sorted(scores.items())
                   if score.get('graded', True) is not False and score.get('success') is False]

    success_proposal = _empty_proposal('No successful rollouts')
    if success_ids:
        try:
            success_proposal = evolve(
                task, results, skill, config, model_factory, folder=folder, supervision=supervision,
                prepared_evidence=prepared_evidence, analyze_rollouts=success_ids,
            )
        except SkillProposalRejected as exc:
            success_proposal = _empty_proposal(str(exc), 'rejected')
    success_changes = dict(success_proposal.get('changes') or {})
    success_md = success_changes['SKILL.md'] if isinstance(success_changes.get('SKILL.md'), str) else base_md

    exp = {'mode': f'asymmetric-{arm}', 'asymmetric': arm, 'accepted': False, 'decision': 'no_failure_evidence',
           'fallback': 'none', 'injection_outcome': 'not_applicable', 'changes': {}}
    merged_md = None
    failure_written = False
    extra_refs: dict[str, str] = {}
    if failure_ids:
        try:
            exp = run_task_expansion(
                task, repo, pool, seed_files, skill, success_changes, results, scores, supervision, folder, config,
                model_factory=model_factory, counter_factory=counter_factory,
                diverge_fn=hooks.get('diverge_fn'), solve_variant_fn=hooks.get('solve_variant_fn'),
                evolve_practice_fn=hooks.get('evolve_practice_fn'), model_call=hooks.get('model_call'),
                verification_only=True, strict_block=True, protect_blocks=True,
            )
        except Exception as exc:  # noqa: BLE001
            exp = {'accepted': False, 'changes': {}, 'decision': 'runtime_error', 'diverge_class': 'runtime_error',
                   'fallback_eligible': False, 'fallback': 'none', 'injection_outcome': 'not_applicable',
                   'error': f'{type(exc).__name__}: {exc}'}
        exp['asymmetric'] = arm
        exp['mode'] = f'asymmetric-{arm}'
        exp['fallback'] = exp.get('fallback') or 'none'
        if exp.get('accepted') and exp.get('protected_block'):
            merged_md, merge_meta = merge_branch_blocks(
                base_md, success_md,
                [{'id': exp.get('mechanism_id') or 'failure', 'text': exp['protected_block']}],
                _model_call(config, model_factory, hooks),
            )
            exp['merge'] = merge_meta
            validated = exp.get('_validated_skill_md')
            if validated is not None and _canon(merged_md) == _canon(validated):
                exp['route_recheck'] = 'reused'
            else:
                bullet = exp.get('bullet') or ''
                hook = hooks.get('route_recheck_fn')
                if hook is not None:
                    ok = _as_ok(hook(exp.get('recheck_task') or task, merged_md, bullet))
                else:
                    changes = dict(success_changes)
                    changes['SKILL.md'] = merged_md
                    ok = _recheck_selected(
                        route_fn, exp.get('recheck_task') or task, repo, pool, seed_files, changes, bullet,
                        config, folder, model_factory, counter_factory,
                    )
                if ok:
                    exp['route_recheck'] = 'confirmed'
                else:
                    exp['route_recheck'] = 'lost_selection'
                    exp['accepted'] = False
                    exp['decision'] = 'recheck_rejected'
                    merged_md = None
            if merged_md is not None:
                failure_written = True
        elif (arm == 'B' and not exp.get('accepted') and exp.get('fallback_eligible')
              and exp.get('diverge_class') == 'path_or_coverage'
              and exp.get('injection_outcome') == 'not_applicable'):
            try:
                fail_proposal = evolve(
                    task, results, skill, config, model_factory, folder=folder / 'traditional-failure',
                    supervision=supervision, prepared_evidence=prepared_evidence, analyze_rollouts=failure_ids,
                )
            except SkillProposalRejected as exc:
                fail_proposal = _empty_proposal(str(exc), 'rejected')
            except Exception as exc:  # noqa: BLE001
                fail_proposal = _empty_proposal(f'{type(exc).__name__}: {exc}', 'rejected')
                exp['traditional_error'] = f'{type(exc).__name__}: {exc}'
            exp['fallback'] = 'traditional_failure_analysis'
            fail_changes = dict(fail_proposal.get('changes') or {})
            fail_md = fail_changes['SKILL.md'] if isinstance(fail_changes.get('SKILL.md'), str) else base_md
            blocks = [{'id': unit.id, 'text': unit.text if unit.text.endswith('\n') else unit.text + '\n'}
                      for unit in added_experience_units(base_md, fail_md)]
            if blocks:
                merged_md, merge_meta = merge_branch_blocks(
                    base_md, success_md, blocks, _model_call(config, model_factory, hooks))
                exp['merge'] = merge_meta
            extra_refs = {key: value for key, value in fail_changes.items()
                          if isinstance(key, str) and key.startswith('references/') and isinstance(value, str)
                          and key not in success_changes}
            if blocks or extra_refs:
                failure_written = True
            exp['traditional_evidence_rollouts'] = list(fail_proposal.get('evidence_rollouts') or failure_ids)

    final = {key: value for key, value in base_files.items() if editable(key)}
    for key, value in success_changes.items():
        if not editable(key):
            continue
        if value is None:
            final.pop(key, None)
        else:
            final[key] = value
    if merged_md is not None:
        final['SKILL.md'] = merged_md
    for key, value in extra_refs.items():
        final[key] = value
    changes = {}
    for key in set(base_files) | set(final):
        if not editable(key):
            continue
        if base_files.get(key) != final.get(key):
            changes[key] = final.get(key)
    evidence = list(success_proposal.get('evidence_rollouts') or [])
    if failure_written:
        if exp.get('fallback') == 'traditional_failure_analysis':
            evidence.extend(exp.get('traditional_evidence_rollouts') or [])
        else:
            evidence.extend(failure_ids)
    if not changes:
        completion = success_proposal.get('completion') or 'no_changes'
    elif success_proposal.get('completion') == 'partial':
        completion = 'partial'
    else:
        completion = 'complete'
    reason_parts = [success_proposal.get('reason') or '']
    if failure_ids:
        reason_parts.append(str(exp.get('decision') or ''))
    proposal = {
        'changes': changes,
        'reason': '; '.join(part for part in reason_parts if part),
        'completion': completion,
        'evidence_rollouts': list(dict.fromkeys(evidence)),
        'changelog': list(success_proposal.get('changelog') or []),
        'model_changelog': list(success_proposal.get('model_changelog') or []),
    }
    summary = _public(exp)
    summary['failure_written'] = failure_written
    exp_dir = folder / 'expansion'
    exp_dir.mkdir(parents=True, exist_ok=True)
    write_json(exp_dir / 'expansion.json', summary)
    return proposal, summary
