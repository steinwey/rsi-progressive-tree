"""Falsifiable condition forecasts sealed from the current task only.

The seal function does not accept later tasks, their prompts, or their grades.
Forecasts stay out of the solver prompt and out of the official tree. A later
real task can hit or expire them. An all-pass stress test writes its own
verification receipt and never marks a forecast as hit.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from rsi.core.common import write_json
from rsi.expansion.mechanism import induce_mechanism, parse_json_reply
from rsi.skills.progressive_tree import (
    adopt_verified_leaf, commit_tree, content_version, evidence_for_disclosures,
    grounded_mount, verification_from_navigation,
)

PREDICTION_REQUEST = """PROGRESSIVE_PREDICTION_REQUEST
Seal at most the requested number of falsifiable condition changes from the current task only.
You cannot see later tasks. Return ONLY JSON.
A prediction must name a new condition change or boundary risk that a later milestone may show.
Do not restate the repair steps of the current task.
observable_signals must be concrete, discriminative features of that future change.
Do not use a repository-wide import or a generic entry point, such as `from pkg.core import ...` or `import pkg`.
Use {"abstain": true, "reason": "...", "predictions": []} when the current evidence is not enough.
Otherwise return {"abstain": false, "predictions": [{"contract_id": "...", "target_leaf_id": null, "condition_change": "...", "rationale": "...", "observable_signals": ["..."]}]}.
contract_id must be a current level-0 contract. target_leaf_id, when set, must be a current level-2 leaf.
observable_signals are phrases a later real task would show. Do not invent a task id or a grade.
"""

_GENERIC_IMPORT = re.compile(
    r'^\s*(?:from\s+[\w.]+\s+import\s+[\w*,\s]+|import\s+[\w.,\s]+)\s*$'
)

_PREDICTION_KEYS = {
    'prediction_id', 'sealed_at_task_index', 'sealed_at_task_id', 'repo', 'contract_id',
    'target_leaf_id', 'condition_change', 'rationale', 'observable_signals', 'horizon', 'status',
}
_HIT_KEYS = {'hit_task_id', 'hit_task_index', 'matched_signals'}
_VERIFICATION_KEYS = {
    'task_id', 'task_index', 'repo', 'prediction_id', 'tree_version', 'condition_change',
    'stress_outcome', 'reason', 'leaf_id', 'leaf_version', 'grade',
}
_OUTCOMES = {'stress_test_leaf_accepted', 'boundary_verified_on_version', 'bypassed_or_unverified'}


def empty_prediction_ledger():
    return {
        'schema': 1, 'abstain_count': 0, 'abstentions': [],
        'predictions': [], 'variant_verifications': [],
    }


def task_repo(task):
    if isinstance(task, dict):
        if isinstance(task.get('repo'), str) and task['repo'].strip():
            return task['repo'].strip()
        instance = task.get('instance') or {}
        if isinstance(instance, dict) and isinstance(instance.get('repo'), str):
            return instance['repo'].strip()
    return ''


def prediction_fingerprint(repo, contract_id, condition_change):
    raw = '\n'.join((repo, contract_id, condition_change))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def public_task(task):
    """The only task fields a forecast is allowed to read."""
    task = task or {}
    return {'id': task.get('id'), 'repo': task_repo(task), 'prompt': task.get('prompt') or ''}


def _text(value):
    return value.strip() if isinstance(value, str) else ''


def _raw_signals(value):
    if not isinstance(value, list) or not value or len(value) > 8:
        return None
    found = []
    for item in value:
        text = _text(item)
        if not text or text in found:
            return None
        found.append(text)
    return found


def _signals(value):
    raw = _raw_signals(value)
    if raw is None:
        return None
    kept = [text for text in raw if len(text) >= 4 and _GENERIC_IMPORT.fullmatch(text) is None]
    return kept or None


def validate_prediction_ledger(ledger):
    if not isinstance(ledger, dict) or set(ledger) != {
            'schema', 'abstain_count', 'abstentions', 'predictions', 'variant_verifications'}:
        raise ValueError('Checkpoint prediction ledger is invalid')
    if ledger.get('schema') != 1:
        raise ValueError('Checkpoint prediction ledger is invalid')
    abstentions = ledger.get('abstentions')
    predictions = ledger.get('predictions')
    verifications = ledger.get('variant_verifications')
    if (type(ledger.get('abstain_count')) is not int or ledger['abstain_count'] < 0
            or not isinstance(abstentions, list) or not isinstance(predictions, list)
            or not isinstance(verifications, list) or ledger['abstain_count'] != len(abstentions)):
        raise ValueError('Checkpoint prediction ledger is invalid')
    for item in abstentions:
        if (not isinstance(item, dict) or set(item) != {'task_id', 'task_index', 'reason'}
                or not isinstance(item.get('task_id'), str) or type(item.get('task_index')) is not int
                or item['task_index'] < 0 or not isinstance(item.get('reason'), str)):
            raise ValueError('Checkpoint prediction ledger is invalid')
    seen = set()
    for item in predictions:
        if not isinstance(item, dict):
            raise ValueError('Checkpoint prediction ledger is invalid')
        allowed = set(_PREDICTION_KEYS)
        if item.get('status') == 'hit':
            allowed |= _HIT_KEYS
        if set(item) != allowed or item.get('prediction_id') in seen:
            raise ValueError('Checkpoint prediction ledger is invalid')
        seen.add(item.get('prediction_id'))
        signals = _signals(item.get('observable_signals'))
        if (not isinstance(item.get('prediction_id'), str) or not item['prediction_id']
                or type(item.get('sealed_at_task_index')) is not int or item['sealed_at_task_index'] < 0
                or not isinstance(item.get('sealed_at_task_id'), str)
                or not isinstance(item.get('repo'), str) or not isinstance(item.get('contract_id'), str)
                or not item['contract_id'] or item.get('target_leaf_id') is not None
                and not isinstance(item.get('target_leaf_id'), str)
                or not _text(item.get('condition_change')) or not _text(item.get('rationale'))
                or signals is None or signals != item.get('observable_signals')
                or type(item.get('horizon')) is not int or item['horizon'] < 1
                or item.get('status') not in ('sealed', 'hit', 'expired')):
            raise ValueError('Checkpoint prediction ledger is invalid')
        if item['prediction_id'] != prediction_fingerprint(
                item['repo'], item['contract_id'], item['condition_change']):
            raise ValueError('Checkpoint prediction ledger is invalid')
        if item['status'] == 'hit':
            matched = item.get('matched_signals')
            if (not isinstance(item.get('hit_task_id'), str) or type(item.get('hit_task_index')) is not int
                    or not isinstance(matched, list) or not matched
                    or any(signal not in item['observable_signals'] for signal in matched)):
                raise ValueError('Checkpoint prediction ledger is invalid')
    for item in verifications:
        if (not isinstance(item, dict) or set(item) != _VERIFICATION_KEYS
                or not isinstance(item.get('task_id'), str) or type(item.get('task_index')) is not int
                or not isinstance(item.get('repo'), str) or not isinstance(item.get('prediction_id'), str)
                or not isinstance(item.get('tree_version'), str)
                or not isinstance(item.get('condition_change'), str)
                or item.get('stress_outcome') not in _OUTCOMES
                or not isinstance(item.get('grade'), dict)):
            raise ValueError('Checkpoint prediction ledger is invalid')
    return ledger


def assert_prediction_successor(previous, current, *, task_index, task_id):
    """A commit may append forecasts and resolve older ones. It may not rewrite them."""
    previous = validate_prediction_ledger(previous)
    current = validate_prediction_ledger(current)
    if current['abstentions'][:len(previous['abstentions'])] != previous['abstentions']:
        raise ValueError('Checkpoint prediction ledger rewrites an abstention')
    if len(current['abstentions']) - len(previous['abstentions']) > 1:
        raise ValueError('Checkpoint prediction ledger repeats an abstention')
    for item in current['abstentions'][len(previous['abstentions']):]:
        if item['task_index'] != task_index or item['task_id'] != task_id:
            raise ValueError('Checkpoint prediction ledger seals the wrong task')
    old = previous['predictions']
    new = current['predictions']
    if [item['prediction_id'] for item in new[:len(old)]] != [item['prediction_id'] for item in old]:
        raise ValueError('Checkpoint prediction ledger rewrites a forecast')
    for before, after in zip(old, new):
        _same_forecast(before, after, task_index=task_index, task_id=task_id)
    for item in new[len(old):]:
        if item['status'] != 'sealed' or item['sealed_at_task_index'] != task_index or item['sealed_at_task_id'] != task_id:
            raise ValueError('Checkpoint prediction ledger seals the wrong task')
    if current['variant_verifications'][:len(previous['variant_verifications'])] != previous['variant_verifications']:
        raise ValueError('Checkpoint prediction ledger rewrites a variant verification')
    for item in current['variant_verifications'][len(previous['variant_verifications']):]:
        if item['task_index'] != task_index or item['task_id'] != task_id:
            raise ValueError('Checkpoint prediction ledger verifies the wrong task')
    return current


def _same_forecast(before, after, *, task_index, task_id):
    for key in _PREDICTION_KEYS - {'status'}:
        if before.get(key) != after.get(key):
            raise ValueError('Checkpoint prediction ledger rewrites a forecast')
    if before['status'] == after['status']:
        if before != after:
            raise ValueError('Checkpoint prediction ledger rewrites a forecast')
        return
    if before['status'] != 'sealed':
        raise ValueError('Checkpoint prediction ledger rewrites a forecast')
    delta = task_index - before['sealed_at_task_index']
    if after['status'] == 'hit':
        if delta > before['horizon'] or after.get('hit_task_index') != task_index or after.get('hit_task_id') != task_id:
            raise ValueError('Checkpoint prediction ledger records a hit outside its window')
        return
    if after['status'] == 'expired' and delta > before['horizon']:
        return
    raise ValueError('Checkpoint prediction ledger rewrites a forecast')


def prediction_metrics(ledger):
    ledger = validate_prediction_ledger(ledger)
    predictions = ledger['predictions']
    hit = sum(item['status'] == 'hit' for item in predictions)
    expired = sum(item['status'] == 'expired' for item in predictions)
    opened = sum(item['status'] == 'sealed' for item in predictions)
    abstain = ledger['abstain_count']
    attempts = abstain + len({item['sealed_at_task_id'] for item in predictions})
    verifications = ledger['variant_verifications']
    return {
        'schema': 1,
        'predictions': {
            'sealed_count': len(predictions),
            'abstain_count': abstain,
            'abstain_rate': None if attempts == 0 else abstain / attempts,
            'hit_count': hit,
            'expired_count': expired,
            'open_count': opened,
            'hit_rate': None if hit + expired == 0 else hit / (hit + expired),
        },
        'variant_verifications': {
            'stress_test_count': len(verifications),
            'stress_boundary_verified_count': sum(
                item['stress_outcome'] == 'boundary_verified_on_version' for item in verifications),
            'stress_leaf_accepted_count': sum(
                item['stress_outcome'] == 'stress_test_leaf_accepted' for item in verifications),
            'stress_unverified_count': sum(
                item['stress_outcome'] == 'bypassed_or_unverified' for item in verifications),
        },
    }


def publish_prediction_files(output, ledger):
    ledger = validate_prediction_ledger(ledger)
    root = Path(output) / 'trees'
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'predictions.json', {
        'schema': 1, 'abstain_count': ledger['abstain_count'],
        'abstentions': ledger['abstentions'], 'predictions': ledger['predictions'],
    })
    write_json(root / 'variant-verifications.json', {
        'schema': 1, 'entries': ledger['variant_verifications'],
    })
    write_json(root / 'prediction-metrics.json', prediction_metrics(ledger))


def _tree_brief(tree):
    nodes = []
    for node in tree.nodes.values():
        item = {'id': node.id, 'level': node.level, 'kind': node.kind,
                'title': node.title, 'summary': node.summary}
        if node.children:
            item['children'] = list(node.children)
        nodes.append(item)
    return {'id': tree.id, 'root': tree.root, 'nodes': nodes}


def _route_summary(results, scores):
    found = []
    for result in sorted(results or [], key=lambda item: item.get('rollout') if item.get('rollout') is not None else -1):
        rollout = result.get('rollout')
        commands = []
        for event in result.get('tree_navigation') or []:
            if event.get('kind') == 'environment' and isinstance(event.get('command'), str):
                commands.append(event['command'])
                if len(commands) == 8:
                    break
        grade = scores.get(rollout) or {}
        found.append({
            'rollout': rollout,
            'success': grade.get('success'),
            'role': (result.get('progressive_tree') or {}).get('role'),
            'commands': commands,
        })
    return found


def _level_ids(tree, level, kind):
    return {node.id for node in tree.nodes.values() if node.level == level and node.kind == kind}


def seal_predictions(task, task_index, tree, results, scores, diversity, ledger, options, model_call):
    """Seal forecasts from this task. Later tasks are not an argument and are not read."""
    ledger = copy.deepcopy(ledger or empty_prediction_ledger())
    current = public_task(task)
    known = {item['prediction_id'] for item in ledger['predictions']}
    payload = {
        'task': current,
        'task_index': task_index,
        'max_predictions': options['max_per_task'],
        'horizon': options['horizon'],
        'tree': _tree_brief(tree),
        'scores': _route_summary(results, scores or {}),
        'diversity': diversity or {},
        'prior_prediction_ids': sorted(known),
    }
    try:
        parsed = parse_json_reply(model_call(PREDICTION_REQUEST, json.dumps(payload, ensure_ascii=False)))
    except Exception as exc:  # noqa: BLE001
        parsed = {'abstain': True, 'reason': f'unreadable_prediction: {exc}', 'predictions': []}
    if not isinstance(parsed, dict):
        parsed = {'abstain': True, 'reason': 'unreadable_prediction', 'predictions': []}
    if parsed.get('abstain') is True:
        reason = _text(parsed.get('reason')) or 'abstain'
        ledger['abstentions'] = [*ledger['abstentions'], {
            'task_id': str(current['id'] or ''), 'task_index': task_index, 'reason': reason,
        }]
        ledger['abstain_count'] = len(ledger['abstentions'])
        return validate_prediction_ledger(ledger)
    contracts = _level_ids(tree, 0, 'contract')
    leaves = _level_ids(tree, 2, 'skill')
    added = []
    considered = 0
    noise_dropped = 0
    for item in parsed.get('predictions') or []:
        if not isinstance(item, dict):
            continue
        if len(added) >= options['max_per_task']:
            continue
        considered += 1
        contract_id = item.get('contract_id')
        condition = _text(item.get('condition_change'))
        rationale = _text(item.get('rationale'))
        raw_signals = _raw_signals(item.get('observable_signals'))
        signals = _signals(item.get('observable_signals'))
        target = item.get('target_leaf_id')
        if target == '':
            target = None
        if raw_signals is not None and signals is None:
            noise_dropped += 1
            continue
        if (contract_id not in contracts or not condition or not rationale or signals is None
                or (target is not None and target not in leaves)):
            continue
        identifier = prediction_fingerprint(current['repo'], contract_id, condition)
        if identifier in known:
            continue
        known.add(identifier)
        added.append({
            'prediction_id': identifier,
            'sealed_at_task_index': task_index,
            'sealed_at_task_id': str(current['id'] or ''),
            'repo': current['repo'],
            'contract_id': contract_id,
            'target_leaf_id': target,
            'condition_change': condition,
            'rationale': rationale,
            'observable_signals': signals,
            'horizon': options['horizon'],
            'status': 'sealed',
        })
    if not added and considered and noise_dropped == considered:
        ledger['abstentions'] = [*ledger['abstentions'], {
            'task_id': str(current['id'] or ''), 'task_index': task_index,
            'reason': 'signals_not_discriminative',
        }]
        ledger['abstain_count'] = len(ledger['abstentions'])
        return validate_prediction_ledger(ledger)
    ledger['predictions'] = [*ledger['predictions'], *added]
    return validate_prediction_ledger(ledger)


def _corpus(task, results):
    parts = [public_task(task)['prompt']]
    changed = task.get('changed_files') if isinstance(task, dict) else None
    if changed is None and isinstance(task, dict):
        changed = (task.get('instance') or {}).get('changed_files')
    if isinstance(changed, list):
        parts.extend(str(item) for item in changed)
    for result in results or []:
        artifact = result.get('artifact')
        if isinstance(artifact, str):
            parts.append(artifact)
        for event in result.get('tree_navigation') or []:
            if event.get('kind') != 'environment':
                continue
            if isinstance(event.get('command'), str):
                parts.append(event['command'])
            if isinstance(event.get('output'), str):
                parts.append(event['output'])
    return '\n'.join(parts)


def judge_predictions(task, task_index, results, ledger):
    """Resolve older forecasts with this real task. A forecast sealed here stays sealed."""
    ledger = copy.deepcopy(ledger or empty_prediction_ledger())
    repo = task_repo(task)
    corpus = _corpus(task, results)
    resolved = []
    for record in ledger['predictions']:
        current = dict(record)
        if (current['status'] == 'sealed' and current['repo'] == repo
                and current['sealed_at_task_index'] < task_index):
            delta = task_index - current['sealed_at_task_index']
            matched = [signal for signal in current['observable_signals'] if signal in corpus]
            if matched and delta <= current['horizon']:
                current['status'] = 'hit'
                current['hit_task_id'] = str(task.get('id') or '')
                current['hit_task_index'] = task_index
                current['matched_signals'] = matched
            elif delta > current['horizon']:
                current['status'] = 'expired'
        resolved.append(current)
    ledger['predictions'] = resolved
    return validate_prediction_ledger(ledger)


def sealed_context(ledger, repo):
    """Condition and rationale only. Signals and future grades stay out of variant generation."""
    found = []
    for item in (ledger or {}).get('predictions') or []:
        if item.get('status') == 'sealed' and item.get('repo') == repo:
            found.append({'condition_change': item['condition_change'], 'rationale': item['rationale']})
    return found


def _disclosure_secret(leaf):
    """A line of the leaf body that render_node shows only after the leaf is opened."""
    lines = [line.strip() for line in (leaf.operation or '').splitlines() if line.strip()]
    if lines:
        return max(lines, key=len)
    return (leaf.premise or leaf.verification or '').strip()


def _old_leaf_confirmed(tree, check_id, events, artifact, grade, leaf, leaf_version):
    """The old leaf passed only when the grade, the check, and the adopted action all hold."""
    if grade.get('success') is not True or grade.get('checked_behavior') is not True:
        return False, 'behavior_not_checked'
    secret = _disclosure_secret(leaf)
    if not secret:
        return False, 'old_leaf_not_opened_naturally'
    record = verification_from_navigation(
        events, tree, target_leaf_id=leaf.id, target_version=leaf_version,
        check_id=check_id, secret_text=secret,
    )
    if record.get('opened_naturally') is not True:
        return False, 'old_leaf_not_opened_naturally'
    action = evidence_for_disclosures(
        events, leaf.operation, artifact or '', record.get('disclosures') or [],
        leaf_id=leaf.id, leaf_version=leaf_version,
    )
    if action.get('status') != 'supported':
        return False, 'old_leaf_action_not_adopted'
    return True, 'old_leaf_executed'


def _receipt(task, task_index, repo, prediction, tree_version, outcome, reason, leaf_id, leaf_version, grade):
    return {
        'task_id': str(task.get('id') or ''),
        'task_index': task_index,
        'repo': repo,
        'prediction_id': prediction['prediction_id'],
        'tree_version': tree_version,
        'condition_change': prediction['condition_change'],
        'stress_outcome': outcome,
        'reason': reason,
        'leaf_id': leaf_id,
        'leaf_version': leaf_version,
        'grade': {
            'success': grade.get('success') is True,
            'checked_behavior': grade.get('checked_behavior') is True,
        },
    }


def _choose_prediction(ledger, repo, task_index):
    sealed = [item for item in ledger['predictions'] if item['status'] == 'sealed' and item['repo'] == repo]
    fresh = [item for item in sealed if item['sealed_at_task_index'] == task_index]
    return (fresh or sealed or [None])[0]


def _find_mount(tree, results):
    for result in sorted(results or [], key=lambda item: item.get('rollout') if item.get('rollout') is not None else -1):
        grounded = grounded_mount(tree, results, result.get('rollout'))
        if grounded.get('mount') is not None:
            return grounded
    return None


def run_all_pass_stress(task, task_index, results, skill, config, folder, output, tree, tree_path,
                        ledger, model_call, model_factory, backend_factory, accepted_leaves):
    """One stress probe. A new failure still has to pass the three-evidence gate.

    The returned tree result is present only when that gate writes a leaf.
    Passing the old leaf, or bypassing it, never marks the forecast as hit.
    """
    from rsi.agent.execution import execute_one
    from rsi.expansion.pipeline import _grade_synth_variant, _orphan_synth_backend
    from rsi.expansion.tree_learning import (
        _evidences, _passed, _solve, _source_mount, generate_variant, mirrored_synth_variant,
    )
    ledger = copy.deepcopy(ledger)
    repo = task_repo(task)
    prediction = _choose_prediction(ledger, repo, task_index)
    version = hashlib.sha256(Path(tree_path).read_bytes()).hexdigest()
    if prediction is None:
        return None, ledger
    grounded = _find_mount(tree, results)
    if grounded is None:
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, 'bypassed_or_unverified',
            'missing_mount', None, None, {})]
        return None, validate_prediction_ledger(ledger)
    from rsi.expansion.mechanism import Mechanism
    placeholder = Mechanism(
        mechanism_id='stress-probe', source_task_id=str(task.get('id') or ''), repo=repo,
        category='prediction', trigger_conditions=prediction['condition_change'],
        anti_pattern='The stored leaf was not exercised under the predicted condition.',
        invariant_behavior='STRESS_PROBE_DOES_NOT_WRITE_A_LEAF',
        check='Run the predicted condition once and record whether the stored action ran.',
        applicability_boundary=prediction['condition_change'],
        candidate_skill_bullet='- **Stress probe:** run `stress-probe` and record the observed action.',
        search_hints=[], excluded_files=[], excluded_symbols=[],
    )
    produced = generate_variant(
        placeholder, task, model_call, Path(folder) / 'expansion' / 'stress-test' / 'diverge', config,
        prediction_context=sealed_context(ledger, repo), purpose='stress',
    )
    if not produced.get('accepted') or not produced.get('variant'):
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, 'bypassed_or_unverified',
            produced.get('reason') or 'no_valid_variant', None, None, {})]
        return None, validate_prediction_ledger(ledger)
    variant = produced['variant']
    leaf = tree.nodes[grounded['previous_child']]
    leaf_version = content_version(leaf.premise, leaf.operation, leaf.verification, leaf.exclusions)
    probe_config = copy.deepcopy(config)
    probe_config['progressive_tree'] = {'enabled': True, 'tree': str(tree_path), 'allocation': 'shared'}
    probe_config['skill_routing'] = {**(probe_config.get('skill_routing') or {}), 'enabled': False}
    probe_config['repository_skill'] = {**(probe_config.get('repository_skill') or {}), 'enabled': False}
    mirrored = mirrored_synth_variant(variant)
    if mirrored:
        probe_config['progressive_tree']['capture_disclosure_baseline'] = True
        probe_config['progressive_tree']['disclosure_leaf_id'] = leaf.id
    probe_dir = Path(folder) / 'expansion' / 'stress-test' / 'probe'
    result, backend = execute_one(
        variant, 0, probe_dir / 'rollout-0', skill, probe_config,
        backend_factory=_orphan_synth_backend if mirrored else backend_factory,
        model_factory=model_factory,
    )
    try:
        if result.get('error'):
            grade = {'success': False, 'checked_behavior': False}
        elif mirrored:
            grade = _grade_synth_variant(variant, result.get('artifact') or '', probe_dir / 'grade')
        elif backend is not None:
            grade = backend.score(result.get('artifact') or '')
        else:
            grade = {'success': False}
    finally:
        if backend is not None:
            backend.close()
    if not isinstance(grade, dict):
        grade = {'success': False}
    if result.get('error'):
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, 'bypassed_or_unverified',
            'probe_failed', None, None, grade)]
        return None, validate_prediction_ledger(ledger)
    if grade.get('success') is True:
        confirmed, reason = _old_leaf_confirmed(
            tree, grounded['check'], result.get('tree_navigation') or [],
            result.get('artifact') or '', grade, leaf, leaf_version)
        outcome = 'boundary_verified_on_version' if confirmed else 'bypassed_or_unverified'
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, outcome, reason,
            leaf.id if confirmed else None, leaf_version if confirmed else None, grade)]
        return None, validate_prediction_ledger(ledger)
    if grade.get('success') is not False:
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, 'bypassed_or_unverified',
            'grade_incomplete', None, None, grade)]
        return None, validate_prediction_ledger(ledger)
    try:
        mechanism = induce_mechanism({
            'task_id': task.get('id'), 'repo': repo, 'changed_files': [],
            'failure_output': str(grade.get('test_output') or result.get('artifact') or ''),
            'stress': True, 'condition_change': prediction['condition_change'],
        }, model_call)
    except Exception as exc:  # noqa: BLE001
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, 'bypassed_or_unverified',
            f'induce_failed: {exc}', None, None, grade)]
        return None, validate_prediction_ledger(ledger)
    gate_dir = Path(folder) / 'expansion' / 'stress-test' / 'gate'
    solve = _solve(config, skill, mechanism, grounded['mount'], variant, gate_dir,
                   model_factory, backend_factory, tree_path)
    evidences = _evidences(solve, mechanism)
    from rsi.expansion.tree_learning import _write_evidences
    _write_evidences(gate_dir, evidences)
    if not _passed(evidences):
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, 'bypassed_or_unverified',
            'gate_rejected', None, None, grade)]
        return None, validate_prediction_ledger(ledger)
    try:
        adopted = adopt_verified_leaf(tree, grounded, mechanism, accepted_leaves)
    except ValueError:
        adopted = None
    if adopted is None:
        ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
            task, task_index, repo, prediction, version, 'bypassed_or_unverified',
            'already_present', None, None, grade)]
        return None, validate_prediction_ledger(ledger)
    stored = commit_tree(output, adopted['document'], adopted['accepted_leaves'], config=config)
    ledger['variant_verifications'] = [*ledger['variant_verifications'], _receipt(
        task, task_index, repo, prediction, stored['version'], 'stress_test_leaf_accepted',
        'three_evidence_passed', adopted['leaf_id'], adopted['version'], solve.get('grade') or grade)]
    overlay = {
        'accepted': True,
        'decision': 'stress_test_leaf_accepted',
        'fallback': 'none',
        'version': stored['version'],
        'accepted_leaves': stored['accepted_leaves'],
        'leaf': {'leaf_id': adopted['leaf_id'], 'version': adopted['version'],
                 'session': 'stress-test', 'written': True},
        'evidences': evidences,
        'source_mount': _source_mount(grounded),
        'declares_skill_effective': False,
        'skill_written': False,
    }
    return overlay, validate_prediction_ledger(ledger)
