"""Asymmetric A or B on the run's progressive tree.

Success rollouts stay with Trace2Skill. Failure rollouts induce M0, build a variant,
and verify it on the tree. A leaf is staged only when navigation, the key action,
and a distinguishing grade all pass. Asymmetric B may publish one original-task
PASS lesson when that verification never completed. The task commit publishes the tree.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
from pathlib import Path

import yaml

from rsi import ROOT
from rsi.core.common import read_json, write_json
from rsi.expansion.config import expansion_settings
from rsi.expansion.mechanism import (
    Mechanism, TEST_FUNC_RE, _diff_source_files, extract_failure_evidence, induce_mechanism,
    parse_json_reply, revise_mechanism_rule, summarize_cross_rollout_failures, validate_skill_bullet,
)
from rsi.expansion.pipeline import _make_model_caller, solve_synth_variant, synthesize_variant_in_docker
from rsi.expansion.skill_refinement import LeafMerge, refine_candidate, with_expansion_hint
from rsi.skills.progressive_tree import (
    adopt_verified_leaf, candidate_leaf_id, candidate_texts, commit_tree, content_version,
    empty_pending_pool, evidence_for_disclosures, explicit_action_evidence,
    grounded_mount, load_tree, materialize_open_leaf, normalize_facet, official_tree_identity,
    revise_route_text, stage_open_leaf_tree, validate_pending_pool, verification_from_open_leaf,
    withhold_candidate_text,
)
from rsi.skills.store import SkillProposalRejected

VARIANT_REQUEST_PROMPT = """PROGRESSIVE_VARIANT_REQUEST
Build one lightweight cross-path variant for the supplied mechanism.
Return ONLY JSON with keys action, prompt, and issue_description.
action is the single command token a correct fix runs.
prompt is the solver task. Do not name a leaf id or tell the solver which child to open.
"""

ROUTE_REPAIR_PROMPT = """PROGRESSIVE_ROUTE_REPAIR
Revise only the summary or body of the parent contract or the check node.
Return ONLY JSON with keys node_id, summary, and body.
The text must help a later natural session choose a child.
Do not include candidate leaf text, an invariant, or a leaf id.
"""

_CHEAT_REASONS = {'body_visible_before_expand', 'version_mismatch'}
_PENDING_STATUS = {
    'mount_deferred': ('pending_mount', 'classifiable_mount', 'classifiable_observation'),
    'no_valid_variant': ('pending_variant', 'valid_variant', 'variant_available'),
    'behavior_verified_routing_unrepaired': ('pending_routing', 'natural_route', 'natural_retest'),
    'grade_unknown': ('pending_regrade', 'behavior_grade', 'regrade'),
}


def unsupported_learning(config) -> str | None:
    """Tree learning allows asymmetric A or B only while expansion writes stay off."""
    options = expansion_settings(config)
    if options['mode'] == 'off' and options['asymmetric'] in ('A', 'B'):
        return None
    return 'progressive_tree learning supports asymmetric A or B only when expansion.mode is off'


def _empty_proposal(reason: str, completion: str = 'no_changes') -> dict:
    return {'changes': {}, 'reason': reason, 'completion': completion, 'evidence_rollouts': [],
            'changelog': [], 'model_changelog': []}


def _prepare_failure_mechanism(mechanism, tree, evidence, config, folder, model_factory,
                               accepted_leaves, usage, *, output=None, origin_pass_rollouts=()):
    source = {
        key: str(evidence.get(key) or '')[:2000]
        for key in ('task_prompt', 'analysis_report', 'wrong_patch', 'passing_patch', 'trajectory_excerpt')
    }
    if origin_pass_rollouts:
        source['passing_patch'] = str(evidence.get('passing_patch') or '')[:4000]
    mechanism = refine_candidate(
        mechanism, tree=tree, config=config, evidence=source, model_factory=model_factory,
        receipt_path=folder / 'skill-self-refine' / 'failure.json', request_expansion_hint=True,
        accepted_leaves=accepted_leaves,
        verification_tier='origin_pass' if origin_pass_rollouts else None,
    )
    expansion = folder / 'expansion'
    if isinstance(mechanism, LeafMerge):
        merge = mechanism
        mechanism = merge.mechanism
        write_json(expansion / 'mechanism.json', mechanism.to_dict())
        merged = {
            'accepted': False, 'decision': 'already_present', 'fallback': 'none',
            'origin_pass': True, 'mechanism_id': mechanism.mechanism_id,
            'accepted_leaves': dict(accepted_leaves or {}), 'usage': usage,
            'declares_skill_effective': False, 'skill_written': False,
        }
        try:
            committed = _commit_open_leaf(
                {'id': mechanism.source_task_id}, mechanism, tree, config, output, accepted_leaves,
                source='trace2skill_pass', verification_tier='origin_pass',
                provisional=True, cross_path_verified=False, revise_leaf_id=merge.leaf_id,
                extra_provenance={'origin_pass': True, 'evidence_rollouts': origin_pass_rollouts},
            )
        except ValueError as exc:
            merged.update(decision='origin_pass_materialize_rejected', reason=str(exc))
        else:
            if committed is not None:
                merged.update(
                    accepted=True, decision='origin_pass_leaf_merged', skill_written=True,
                    version=committed['version'], accepted_leaves=committed['accepted_leaves'],
                    leaf={'leaf_id': committed['leaf_id'], 'version': committed['leaf_version'],
                          'session': 'origin-pass', 'written': True, 'revised': True},
                )
        write_json(expansion / 'expansion.json', merged)
        return None, merged
    if mechanism is not None:
        write_json(expansion / 'mechanism.json', mechanism.to_dict())
        return mechanism, None
    skipped = {
        'accepted': False, 'decision': 'self_refine_skipped', 'fallback': 'none',
        'accepted_leaves': dict(accepted_leaves or {}), 'usage': usage,
        'declares_skill_effective': False, 'skill_written': False,
    }
    write_json(expansion / 'expansion.json', skipped)
    return None, skipped


def _candidate_expansion_context(config, folder, prediction_context):
    if not config.get('progressive_tree', {}).get('self_refine', {}).get('use_expansion_hint'):
        return prediction_context
    receipt = folder / 'skill-self-refine' / 'failure.json'
    if not receipt.is_file():
        return prediction_context
    return with_expansion_hint(prediction_context, read_json(receipt).get('expansion_hint'))


def _grade_with_backend(backend_factory, config):
    def grade_fn(variant, patch, grade_dir):
        backend = backend_factory(variant, grade_dir, config)
        try:
            grade = backend.score(patch) if backend is not None else {'success': False}
        finally:
            if backend is not None:
                backend.close()
        if not isinstance(grade, dict):
            grade = {'success': False}
        grade = dict(grade)
        grade['resolved'] = grade.get('success') is True
        grade.setdefault('test_output', str(grade.get('reason') or grade.get('error') or ''))
        return grade
    return grade_fn


_UNKNOWN_GRADE_REASONS = {
    'empty_patch', 'empty_bug_patch', 'bug_patch_apply_failed', 'patch_apply_failed',
    'base_commit_unavailable', 'defect_base_unreadable', 'defect_history_visible',
    'collection_failed', 'all_skipped', 'execution_record_missing', 'execution_inconsistent',
    'execution_interrupted', 'grade_timeout', 'assertion_unresolved',
    'verification_basis_missing', 'verification_not_aligned', 'missing_target_tests',
}
_GRADE_RECEIPT = (
    'variant_id', 'image', 'base_commit', 'bug_patch_sha256', 'patch_sha256',
    'target_tests', 'nearby_tests', 'target_results', 'nearby_results', 'basis', 'contrary',
    'failures', 'new_failures', 'container_rc', 'container_name',
)


def _tests_evidence(grade: dict) -> dict:
    """Navigation and action stay out of this record. A zero exit code is not behavior."""
    grade = grade or {}
    success = grade.get('resolved') is True or grade.get('success') is True
    checked = grade.get('checked_behavior') is True
    stated = grade.get('reason') if isinstance(grade.get('reason'), str) and grade.get('reason') else None
    if stated in _UNKNOWN_GRADE_REASONS:
        status, reason, checked = 'unknown', stated, False
        success = False
    elif success and checked:
        status, reason = 'supported', 'distinguishing_tests_passed'
    elif not success and checked:
        status, reason = 'unsupported', stated or 'distinguishing_tests_failed'
    else:
        status, reason = 'unknown', stated or 'grade_did_not_inspect_behavior'
    evidence = {'status': status, 'reason': reason, 'success': bool(success), 'checked_behavior': checked}
    for key in _GRADE_RECEIPT:
        if key in grade:
            evidence[key] = grade[key]
    return evidence


def _evidences(solve: dict, mechanism: Mechanism) -> dict:
    record = solve.get('verification') or {}
    support = record.get('support') or {}
    navigation = {
        'status': 'supported' if record.get('opened_naturally') else (support.get('status') or 'unsupported'),
        'reason': support.get('reason'),
        'leaf_read': bool(record.get('leaf_read')),
        'opened_naturally': bool(record.get('opened_naturally')),
        'support': support,
        'target_leaf_id': record.get('target_leaf_id'),
        'target_version': record.get('target_version'),
        'opened_leaf_id': record.get('opened_leaf_id'),
        'opened_version': record.get('opened_version'),
    }
    action = evidence_for_disclosures(
        (solve.get('trajectory') or {}).get('tree_navigation') or [],
        candidate_texts(mechanism)[1], solve.get('artifact') or '',
        record.get('disclosures') or [],
        leaf_id=record.get('target_leaf_id'), leaf_version=record.get('target_version'),
    )
    return {'navigation': navigation, 'action': action, 'tests': _tests_evidence(solve.get('grade') or solve)}


def _source_mount(grounded: dict) -> dict:
    return {
        'rollout': grounded.get('rollout'),
        'check': grounded.get('check'),
        'observation': grounded.get('observation'),
        'sequence': grounded.get('sequence'),
        'command': grounded.get('command'),
        'output': grounded.get('output'),
        'reason': grounded.get('reason'),
        'candidates': list(grounded.get('candidates') or []),
    }


def _passed(evidences: dict) -> bool:
    return all(evidences[name]['status'] == 'supported' for name in ('navigation', 'action', 'tests'))


def _failure_invites_revision(evidences: dict) -> bool:
    """A different assertion does not send the original mechanism to residual revision."""
    tests = evidences.get('tests') or {}
    return (not _passed(evidences)
            and (evidences.get('navigation') or {}).get('status') == 'supported'
            and (evidences.get('action') or {}).get('status') == 'supported'
            and tests.get('status') == 'unsupported'
            and tests.get('reason') != 'unexpected_assertion_failed')


def _open_root_invites_revision(evidences: dict) -> bool:
    """Open-root M0 -> M1 triggers when M0 was opened naturally but variant verification failed."""
    if _passed(evidences):
        return False
    nav = evidences.get('navigation') or {}
    tests = evidences.get('tests') or {}
    action = evidences.get('action') or {}
    if nav.get('status') != 'supported':
        return False
    if tests.get('status') == 'unknown':
        return False
    if tests.get('reason') == 'unexpected_assertion_failed':
        return False
    return tests.get('status') == 'unsupported' or action.get('status') != 'supported'


def _write_evidences(folder: Path, evidences: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'evidence-navigation.json', evidences['navigation'])
    write_json(folder / 'evidence-action.json', evidences['action'])
    write_json(folder / 'evidence-tests.json', evidences['tests'])


def generate_variant(mechanism: Mechanism, task: dict, model_call, out_dir: Path, config,
                     prediction_context=None, purpose=None) -> dict:
    """Use the docker generator when the task has an image. Otherwise ask for one local variant."""
    out_dir.mkdir(parents=True, exist_ok=True)
    instance = task.get('instance') or {}
    if instance.get('image') and instance.get('base_commit'):
        options = expansion_settings(config)
        extra = {'prediction_context': prediction_context} if prediction_context else {}
        return synthesize_variant_in_docker(
            mechanism, task, model_call, out_dir, max_turns=options['max_diverge_turns'],
            allow_same_file=options['allow_same_file'], **extra,
        )
    payload = {'task_id': task.get('id'), 'mechanism': mechanism.to_dict()}
    if prediction_context:
        payload['prediction_context'] = prediction_context
    if purpose:
        payload['purpose'] = purpose
    raw = model_call(VARIANT_REQUEST_PROMPT, json.dumps(payload, ensure_ascii=False))
    try:
        parsed = parse_json_reply(raw)
    except Exception as exc:  # noqa: BLE001
        result = {'accepted': False, 'reason': f'invalid_variant: {exc}', 'variant': None}
        write_json(out_dir / 'diverge-result.json', result)
        return result
    action = parsed.get('action')
    prompt = str(parsed.get('prompt') or '').strip()
    if not isinstance(action, str) or re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', action) is None or not prompt:
        result = {'accepted': False, 'reason': 'no_valid_variant', 'variant': None}
        write_json(out_dir / 'diverge-result.json', result)
        return result
    instance = {'problem_statement': prompt, 'repo': mechanism.repo or ''}
    supplied = parsed.get('instance')
    if isinstance(supplied, dict):
        repo_name = supplied.get('repo')
        if isinstance(repo_name, str) and repo_name.strip():
            instance['repo'] = repo_name.strip()
        for key in ('image', 'base_commit', 'instance_id'):
            value = supplied.get(key)
            if isinstance(value, str) and value.strip():
                instance[key] = value.strip()
    variant = {
        'id': f'synth-{mechanism.mechanism_id}',
        'benchmark': task.get('benchmark') or 'terminal',
        'prompt': prompt,
        'mechanism_id': mechanism.mechanism_id,
        'expected_action': action,
        'instance': instance,
        'target_tests': [action],
        'issue_description': str(parsed.get('issue_description') or ''),
    }
    named_tests = parsed.get('target_tests')
    if (isinstance(named_tests, list) and named_tests
            and all(isinstance(item, str) and item.strip() for item in named_tests)):
        variant['target_tests'] = [item.strip() for item in named_tests]
    bug_patch = parsed.get('bug_patch')
    if isinstance(bug_patch, str) and bug_patch.strip():
        variant['bug_patch'] = bug_patch
    benchmark = parsed.get('benchmark')
    if isinstance(benchmark, str) and benchmark.strip():
        variant['benchmark'] = benchmark.strip()
    write_json(out_dir / 'variant.json', variant)
    return {'accepted': True, 'reason': 'local_variant', 'variant': variant}


def _revised(mechanism: Mechanism, revision: dict) -> Mechanism:
    return Mechanism(
        mechanism_id=mechanism.mechanism_id,
        source_task_id=mechanism.source_task_id,
        repo=mechanism.repo,
        category=mechanism.category,
        trigger_conditions=str(revision.get('trigger_conditions') or mechanism.trigger_conditions).strip(),
        anti_pattern=mechanism.anti_pattern,
        invariant_behavior=mechanism.invariant_behavior,
        check=mechanism.check,
        applicability_boundary=str(revision.get('applicability_boundary') or mechanism.applicability_boundary).strip(),
        candidate_skill_bullet=revision['candidate_skill_bullet'].strip(),
        search_hints=list(mechanism.search_hints),
        excluded_files=list(mechanism.excluded_files),
        excluded_symbols=list(mechanism.excluded_symbols),
        facet=mechanism.facet,
        secondary_facet=mechanism.secondary_facet,
    )


def mirrored_synth_variant(variant) -> bool:
    """A synth-debug variant with its own image, base, and bug patch."""
    if not isinstance(variant, dict) or variant.get('benchmark') != 'synth-debug':
        return False
    instance = variant.get('instance') or {}
    return bool(instance.get('image') and instance.get('base_commit') and str(variant.get('bug_patch') or '').strip())


def _solve(config, skill, mechanism, mount, variant, folder, model_factory, backend_factory, tree_path):
    solver_config = copy.deepcopy(config)
    solver_config['progressive_tree'] = {'enabled': True, 'tree': str(tree_path), 'allocation': 'shared'}
    routing = dict(solver_config.get('skill_routing') or {})
    routing['enabled'] = False
    repository = dict(solver_config.get('repository_skill') or {})
    repository['enabled'] = False
    solver_config['skill_routing'] = routing
    solver_config['repository_skill'] = repository
    if mirrored_synth_variant(variant):
        solve = solve_synth_variant(
            variant, None, {}, skill, solver_config, folder,
            mechanism=mechanism, mount=mount, model_factory=model_factory,
        )
        solve['grade'] = solve.get('grade') or {}
        return solve
    holder = {}

    def grade_fn(variant, patch, grade_dir):
        grade = _grade_with_backend(backend_factory, solver_config)(variant, patch, grade_dir)
        holder['grade'] = grade
        return grade

    solve = solve_synth_variant(
        variant, None, {}, skill, solver_config, folder,
        mechanism=mechanism, mount=mount, model_factory=model_factory,
        backend_factory=backend_factory, grade_fn=grade_fn,
    )
    solve['grade'] = holder.get('grade') or solve.get('grade') or {}
    return solve


def _absorb_usage(usage, solve):
    extra = (solve or {}).get('usage') or {}
    for key in ('calls', 'input_tokens', 'output_tokens'):
        if key in extra and extra[key] is not None:
            usage[key] = int(usage.get(key) or 0) + int(extra[key] or 0)
    return usage


def _candidate_key(mechanism):
    payload = '\n'.join(part.strip() for part in (
        mechanism.trigger_conditions, mechanism.anti_pattern, mechanism.invariant_behavior,
        mechanism.check, mechanism.applicability_boundary, mechanism.candidate_skill_bullet,
    ))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _pending_entry(mechanism, task_id, kind):
    status, missing, trigger = _PENDING_STATUS[kind]
    return {
        'candidate_key': _candidate_key(mechanism),
        'source_task_id': task_id,
        'leaf_id': candidate_leaf_id(mechanism.mechanism_id),
        'leaf_version': content_version(*candidate_texts(mechanism)),
        'mechanism': mechanism.to_dict(),
        'status': status,
        'missing_evidence': missing,
        'retry_trigger': trigger,
        'attempts': 0,
        'max_attempts': 1,
    }


def _pool_with(pool, entry):
    current = validate_pending_pool(pool or empty_pending_pool())
    entries = [dict(item) for item in current['entries']]
    if entry is None:
        return {'schema': 1, 'entries': entries}
    for item in entries:
        if item['candidate_key'] == entry['candidate_key']:
            return {'schema': 1, 'entries': entries}
    entries.append(entry)
    return {'schema': 1, 'entries': entries}


def _navigation_reason(navigation):
    return navigation.get('reason') or (navigation.get('support') or {}).get('reason')


def _unopened(navigation):
    return navigation.get('status') != 'supported' and not navigation.get('leaf_read')


def _explicit_variant(variant, mechanism):
    premise, operation, verification = candidate_texts(mechanism)
    strategy = '\n'.join((
        'EXPLICIT_DIAGNOSIS',
        'This isolated session is not a natural disclosure.',
        'Candidate strategy:',
        premise, operation, verification,
    ))
    return {**variant, 'prompt': (variant.get('prompt') or '') + '\n\n' + strategy}


def _mark_explicit(folder):
    path = Path(folder) / 'progressive-verification.json'
    if not path.is_file():
        return
    record = read_json(path)
    record['opened_naturally'] = False
    record['explicit_disclosure'] = True
    write_json(path, record)


def _route_secrets(mechanism):
    premise, operation, verification = candidate_texts(mechanism)
    return [mechanism.trigger_conditions, mechanism.applicability_boundary, mechanism.invariant_behavior,
            mechanism.candidate_skill_bullet, mechanism.check, premise, operation, verification,
            candidate_leaf_id(mechanism.mechanism_id)]


def _write_document(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')
    return path


def _load_mechanism(data):
    return Mechanism(
        mechanism_id=data['mechanism_id'], source_task_id=data['source_task_id'], repo=data.get('repo') or '',
        category=data.get('category') or '', trigger_conditions=data['trigger_conditions'],
        anti_pattern=data.get('anti_pattern') or '', invariant_behavior=data['invariant_behavior'],
        check=data['check'], applicability_boundary=data['applicability_boundary'],
        candidate_skill_bullet=data['candidate_skill_bullet'],
        search_hints=list(data.get('search_hints') or []),
        excluded_files=list(data.get('excluded_files') or []),
        excluded_symbols=list(data.get('excluded_symbols') or []),
        facet=normalize_facet(data.get('facet')),
        secondary_facet=normalize_facet(data.get('secondary_facet')),
    )


def _safe_trigger_cue(text, *forbidden, strip_test_names: bool = True):
    """Short symptom cue for rich navigation rows; returns empty string if it overlaps forbidden answer text."""
    cue = _plain_sentence(text or '', 160, strip_test_names=strip_test_names).strip(' :*')
    if len(cue) < 8 or 'NODE_BODY' in cue:
        return ''
    low = cue.lower()
    for secret in forbidden:
        s = ' '.join(str(secret or '').split()).strip()
        if not s:
            continue
        if cue in s or s in cue or low in s.lower() or s.lower() in low:
            return ''
    return cue


def _failure_ids(scores):
    return [rid for rid, score in sorted(scores.items())
            if score.get('graded', True) is not False and score.get('success') is False]


def _preferred_failure_rollout(tree, failure_results, scores):
    """Prefer the smallest failed route that has both a patch and its own classifiable mount.

    A route that does not qualify leaves the historical order in place: the first
    non-empty failed patch, otherwise the first failed rollout. Success routes are
    not in this list and cannot vote.
    """
    failed_ids = _failure_ids(scores)
    if not failed_ids:
        return None
    by_rollout = {int(item['rollout']): item for item in failure_results or [] if 'rollout' in item}
    mounted = []
    for rid in failed_ids:
        artifact = (by_rollout.get(rid, {}).get('artifact') or '').strip()
        if not artifact:
            continue
        if grounded_mount(tree, failure_results, rid).get('mount') is not None:
            mounted.append(rid)
    if mounted:
        return mounted[0]
    return next((rid for rid in failed_ids if (by_rollout.get(rid, {}).get('artifact') or '').strip()),
                failed_ids[0])


def _open_root_enabled(config):
    block = config.get('progressive_tree') if isinstance(config, dict) else None
    return isinstance(block, dict) and block.get('enabled') is True and block.get('open_root_expansion') is True


def _success_to_tree_enabled(config):
    block = config.get('progressive_tree') if isinstance(config, dict) else None
    return isinstance(block, dict) and block.get('enabled') is True and block.get('success_to_tree') is True


def _failure_pipeline(config):
    block = config.get('progressive_tree') if isinstance(config, dict) else None
    if isinstance(block, dict) and block.get('enabled') is True:
        mode = block.get('failure_pipeline')
        if mode in ('diverge_first', 'trace2skill_first', 'trace2skill_pass'):
            return mode
    return 'diverge_first'


def _max_failure_rollouts(config):
    block = config.get('progressive_tree') if isinstance(config, dict) else None
    if isinstance(block, dict) and block.get('enabled') is True:
        cap = block.get('max_failure_rollouts')
        if type(cap) is int and cap > 0:
            return cap
    return None


def _select_failure_rollouts(failure_ids, results, max_rollouts=None):
    """Return all failed rollouts by default (matching Trace2Skill paper), or cap preferring non-empty patches."""
    ordered = sorted(int(rid) for rid in failure_ids)
    if max_rollouts is None or len(ordered) <= max_rollouts:
        return ordered
    by_rollout = {int(item['rollout']): item for item in (results or []) if 'rollout' in item}
    with_patch = [rid for rid in ordered if (by_rollout.get(rid, {}).get('artifact') or '').strip()]
    without_patch = [rid for rid in ordered if rid not in with_patch]
    return (with_patch + without_patch)[:max_rollouts]


def _accepts_kwarg(fn, name):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _solve_open_root(config, skill, mechanism, variant, folder, model_factory, backend_factory, tree_path):
    """Solve against a temporary direct leaf. The run tree and the repository seed stay byte-identical."""
    from rsi.agent.execution import execute_one
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    repo_identity = official_tree_identity()
    repo_bytes = repo_identity['path'].read_bytes()
    pointer_bytes = (ROOT / 'skills/progressive/current.json').read_bytes()
    active_path = Path(tree_path)
    active_bytes = active_path.read_bytes()
    staged = stage_open_leaf_tree(load_tree(active_path), mechanism, folder / 'candidate-tree.yaml')
    public_skill = withhold_candidate_text(skill, mechanism, folder / 'public-skill')
    solver_config = copy.deepcopy(config)
    routing = dict(solver_config.get('skill_routing') or {})
    routing['enabled'] = False
    repository = dict(solver_config.get('repository_skill') or {})
    repository['enabled'] = False
    solver_config['skill_routing'] = routing
    solver_config['repository_skill'] = repository
    solver_config['progressive_tree'] = {
        'enabled': True, 'tree': str(staged['path']), 'allocation': 'shared',
        'capture_disclosure_baseline': True, 'disclosure_leaf_id': staged['leaf_id'],
    }
    from rsi.expansion.pipeline import _grade_synth_variant, _orphan_synth_backend
    mirrored = mirrored_synth_variant(variant)
    result, backend = execute_one(
        variant, 0, folder / 'rollout-0', public_skill, solver_config,
        backend_factory=_orphan_synth_backend if mirrored else backend_factory,
        model_factory=model_factory,
    )
    holder = {}

    def grade_fn(variant, patch, grade_dir):
        if mirrored:
            grade = _grade_synth_variant(variant, patch, grade_dir)
        else:
            grade = _grade_with_backend(backend_factory, solver_config)(variant, patch, grade_dir)
        holder['grade'] = grade
        return grade

    try:
        grade = grade_fn(variant, result.get('artifact') or '', folder / 'grade')
    finally:
        if backend is not None:
            backend.close()
    if (repo_identity['path'].read_bytes() != repo_bytes
            or (ROOT / 'skills/progressive/current.json').read_bytes() != pointer_bytes
            or active_path.read_bytes() != active_bytes):
        raise RuntimeError('official skill tree changed during verification')
    record = verification_from_open_leaf(
        result.get('tree_navigation') or [], load_tree(staged['path']),
        target_leaf_id=staged['leaf_id'], target_version=staged['version'],
        secret_text=mechanism.invariant_behavior.strip(),
        operation_entry=mechanism.candidate_skill_bullet.strip(),
        session=f'{folder.name}/rollout-0',
    )
    record.update(official_tree=str(active_path), official_version=hashlib.sha256(active_bytes).hexdigest(),
                  rollout=result.get('rollout'), solve_status=result.get('status'),
                  score_resolved=bool(grade.get('resolved')),
                  declares_skill_effective=False, written_back=False)
    write_json(folder / 'progressive-verification.json', record)
    return {
        'resolved': bool(grade.get('resolved')),
        'status': result.get('status'),
        'skipped_solver': False,
        'artifact': result.get('artifact') or '',
        'trajectory': result,
        'test_output': grade.get('test_output') or '',
        'context_text': '',
        'receipt': None,
        'route_id': None,
        'usage': result.get('usage') or {},
        'verification': record,
        'grade': holder.get('grade') or grade,
    }


def _open_root_result(task, mechanism, *, accepted, decision, usage, source_mount, evidences=None,
                      reason=None, version=None, accepted_leaves=None, leaf_written=False,
                      pending_entry=None, session='solve-open'):
    leaf_id = candidate_leaf_id(mechanism.mechanism_id)
    leaf_version = content_version(*candidate_texts(mechanism))
    out = {
        'accepted': accepted,
        'decision': decision,
        'mode': 'asymmetric-A',
        'asymmetric': 'A',
        'fallback': 'none',
        'mechanism_id': mechanism.mechanism_id,
        'leaf': {'leaf_id': leaf_id, 'version': leaf_version, 'session': session, 'written': leaf_written},
        'evidences': evidences,
        'session': session,
        'version': version,
        'source_mount': source_mount,
        'accepted_leaves': dict(accepted_leaves or {}),
        'usage': usage,
        'declares_skill_effective': False,
        'skill_written': False,
    }
    if mechanism.facet:
        out['facet'] = mechanism.facet
    if mechanism.secondary_facet:
        out['secondary_facet'] = mechanism.secondary_facet
    if reason:
        out['reason'] = reason
    if pending_entry is not None:
        out['pending_entry'] = pending_entry
    return out


def _open_leaf_title_and_summary(mechanism):
    """Readable official leaf metadata derived from the mechanism without leaking its full procedure."""
    match = re.match(r'^\s*-\s*\*\*([^*]+?)(?::)?\*\*', mechanism.candidate_skill_bullet or '')
    raw_title = match.group(1) if match else (mechanism.category or '')
    title = _plain_sentence(raw_title, 100).strip(' :*') or 'Cross path lesson'
    summary = _plain_sentence(mechanism.trigger_conditions or mechanism.applicability_boundary or '', 240)
    return title, summary or 'Verified cross-path lesson.'


def _commit_open_leaf(task, mechanism, tree, config, output, accepted_leaves, *,
                      source, verification_tier, provisional, cross_path_verified,
                      extra_provenance=None, revise_leaf_id=None):
    """Materialize one open-root leaf with consistent facet, trigger_cue, calibration, and compaction."""
    provenance = {
        'source': source,
        'verification_tier': verification_tier,
        'source_task_id': str(task.get('id') or ''),
    }
    if isinstance(extra_provenance, dict):
        for key, value in extra_provenance.items():
            if value not in (None, '', []):
                provenance[key] = value
    facet = normalize_facet(mechanism.facet)
    secondary_facet = normalize_facet(mechanism.secondary_facet)
    if facet:
        provenance['facet'] = facet
    if secondary_facet and secondary_facet != facet:
        provenance['secondary_facet'] = secondary_facet
    cue = _safe_trigger_cue(mechanism.trigger_conditions, mechanism.invariant_behavior,
                            mechanism.candidate_skill_bullet)
    if cue:
        provenance['trigger_cue'] = cue
    calibration = {'provisional': bool(provisional), 'cross_path_verified': bool(cross_path_verified)}
    title, summary = _open_leaf_title_and_summary(mechanism)
    adopted = materialize_open_leaf(
        tree, tree.root, mechanism, accepted_leaves,
        title=title,
        summary=summary,
        provenance=provenance, calibration=calibration,
        revise_leaf_id=revise_leaf_id,
    )
    if adopted is None:
        return None
    stored = commit_tree(output, adopted['document'], adopted['accepted_leaves'], config=config)
    return {
        'version': stored['version'],
        'accepted_leaves': stored['accepted_leaves'],
        'leaf_id': adopted['leaf_id'],
        'leaf_version': adopted['version'],
    }


def _finish_open_root(task, mechanism, tree, skill, config, folder, output, *,
                      model_call, model_factory, backend_factory, tree_path, accepted_leaves,
                      usage, source_mount, prediction_context, variant=None,
                      origin_pass=False, origin_pass_rollouts=None,
                      allow_m0_fallback=False, allow_direct_m1=False,
                      enable_open_root_revision=False):
    """Hang M0/M1 under the contract according to 3-evidence verification (and optional PASS-grounded fallback/M1)."""
    exp = Path(folder) / 'expansion'
    pass_rollouts = list(origin_pass_rollouts or [])
    if variant is None:
        produced = generate_variant(mechanism, task, model_call, exp / 'diverge', config,
                                    prediction_context=prediction_context)
        if not produced.get('accepted') or not produced.get('variant'):
            if allow_m0_fallback:
                try:
                    committed = _commit_open_leaf(
                        task, mechanism, tree, config, output, accepted_leaves,
                        source='trace2skill_pass', verification_tier='origin_pass_fallback',
                        provisional=True, cross_path_verified=False,
                        extra_provenance={'fallback_trigger': 'no_valid_variant',
                                          'evidence_rollouts': pass_rollouts},
                    )
                except ValueError as exc:
                    out = _open_root_result(
                        task, mechanism, accepted=False, decision='verification_rejected', usage=usage,
                        source_mount=source_mount, reason=str(exc), accepted_leaves=accepted_leaves,
                    )
                else:
                    if committed is None:
                        out = _open_root_result(
                            task, mechanism, accepted=False, decision='already_present', usage=usage,
                            source_mount=source_mount, accepted_leaves=accepted_leaves,
                        )
                    else:
                        out = _open_root_result(
                            task, mechanism, accepted=True, decision='trace2skill_m0_leaf_accepted',
                            usage=usage, source_mount=source_mount, version=committed['version'],
                            accepted_leaves=committed['accepted_leaves'], leaf_written=True,
                            session='trace2skill-m0-direct',
                        )
                        out['fallback'] = 'trace2skill_m0_direct'
                        out['fallback_trigger'] = 'no_valid_variant'
                out['origin_pass'] = bool(origin_pass)
                out['diverge_reason'] = produced.get('reason')
                write_json(exp / 'expansion.json', out)
                return out
            out = _open_root_result(
                task, mechanism, accepted=False, decision='no_valid_variant', usage=usage,
                source_mount=source_mount, accepted_leaves=accepted_leaves,
                pending_entry=_pending_entry(mechanism, task.get('id'), 'no_valid_variant'),
            )
            out['diverge_reason'] = produced.get('reason')
            if origin_pass:
                out['origin_pass'] = True
            write_json(exp / 'expansion.json', out)
            return out
        variant = produced['variant']
    solve = _solve_open_root(config, skill, mechanism, variant, exp / 'solve-open',
                             model_factory, backend_factory, tree_path)
    _absorb_usage(usage, solve)
    evidences = _evidences(solve, mechanism)
    _write_evidences(exp / 'solve-open', evidences)
    _write_evidences(exp, evidences)
    used = mechanism
    session = 'solve-open'
    decision = 'verification_rejected'
    reason = None
    version = None
    accepted_now = dict(accepted_leaves or {})
    leaf_written = False
    pending_entry = None
    fallback_mode = 'none'
    fallback_trigger = None
    revision_mode = None

    if _passed(evidences):
        extra = {'origin_pass': True, 'evidence_rollouts': pass_rollouts} if origin_pass else None
        try:
            committed = _commit_open_leaf(
                task, mechanism, tree, config, output, accepted_leaves,
                source='cross_path_open_leaf', verification_tier='cross_path_open_leaf',
                provisional=False, cross_path_verified=True, extra_provenance=extra,
            )
        except ValueError as exc:
            decision = 'verification_rejected'
            reason = str(exc)
        else:
            if committed is None:
                decision = 'already_present'
            else:
                version = committed['version']
                accepted_now = committed['accepted_leaves']
                leaf_written = True
                decision = 'open_leaf_accepted'
    elif enable_open_root_revision and _open_root_invites_revision(evidences):
        m0_version = content_version(*candidate_texts(mechanism))
        residual_payload = {
            'variant_prompt': (variant.get('prompt') or '')[:3000],
            'solve_status': solve.get('status'),
            'artifact': (solve.get('artifact') or '')[:6000],
            'test_output_tail': (solve.get('test_output') or '')[-3000:],
            'action_evidence': evidences.get('action'),
            'tests_evidence': {k: evidences['tests'].get(k)
                               for k in ('status', 'reason', 'failures', 'new_failures')},
        }
        try:
            revision = revise_mechanism_rule(mechanism, 'residual', residual_payload, model_call)
            revised = _revised(mechanism, revision)
        except Exception as exc:  # noqa: BLE001
            write_json(exp / 'revision-error.json', {'error': str(exc)})
            reason = f'revision_failed:{exc}'
        else:
            revised_version = content_version(*candidate_texts(revised))
            if revised_version == m0_version:
                write_json(exp / 'revision.json', {'m0_version': m0_version, 'm1_version': revised_version,
                                                   'mode': 'unchanged',
                                                   'revision_reason': revision.get('revision_reason')})
                reason = 'revision_unchanged'
            elif allow_direct_m1:
                write_json(exp / 'revision.json', {'m0_version': m0_version, 'm1_version': revised_version,
                                                   'mode': 'direct_write',
                                                   'revision_reason': revision.get('revision_reason')})
                try:
                    committed = _commit_open_leaf(
                        task, revised, tree, config, output, accepted_leaves,
                        source='trace2skill_m1_direct', verification_tier='trace2skill_m1_direct',
                        provisional=True, cross_path_verified=False,
                        extra_provenance={'origin_pass': True,
                                          'evidence_rollouts': pass_rollouts,
                                          'm0_mechanism_id': mechanism.mechanism_id,
                                          'm0_version': m0_version,
                                          'revision_reason': revision.get('revision_reason')},
                    )
                except ValueError as exc:
                    decision = 'verification_rejected'
                    reason = str(exc)
                else:
                    if committed is None:
                        decision = 'already_present'
                    else:
                        used = revised
                        session = 'revise-m1-direct'
                        revision_mode = 'direct_write'
                        version = committed['version']
                        accepted_now = committed['accepted_leaves']
                        leaf_written = True
                        decision = 'm1_direct_leaf_accepted'
            else:
                retest = _solve_open_root(config, skill, revised, variant, exp / 'retest-m1',
                                          model_factory, backend_factory, tree_path)
                _absorb_usage(usage, retest)
                revised_evidences = _evidences(retest, revised)
                _write_evidences(exp / 'retest-m1', revised_evidences)
                write_json(exp / 'revision.json', {'m0_version': m0_version, 'm1_version': revised_version,
                                                   'mode': 'retest', 'session': 'retest-m1',
                                                   'revision_reason': revision.get('revision_reason')})
                if _passed(revised_evidences):
                    _write_evidences(exp, revised_evidences)
                    evidences = revised_evidences
                    try:
                        committed = _commit_open_leaf(
                            task, revised, tree, config, output, accepted_leaves,
                            source='cross_path_m1_open_leaf', verification_tier='cross_path_open_leaf',
                            provisional=False, cross_path_verified=True,
                            extra_provenance={'m0_mechanism_id': mechanism.mechanism_id,
                                              'm0_version': m0_version,
                                              'revision_reason': revision.get('revision_reason')},
                        )
                    except ValueError as exc:
                        decision = 'verification_rejected'
                        reason = str(exc)
                    else:
                        if committed is None:
                            decision = 'already_present'
                        else:
                            used = revised
                            session = 'retest-m1'
                            revision_mode = 'retest'
                            version = committed['version']
                            accepted_now = committed['accepted_leaves']
                            leaf_written = True
                            decision = 'm1_leaf_accepted'
                else:
                    evidences = revised_evidences
                    _write_evidences(exp, revised_evidences)
                    session = 'retest-m1'
                    revision_mode = 'retest_failed'
                    if revised_evidences['navigation']['status'] != 'supported':
                        reason = _navigation_reason(revised_evidences['navigation'])
                    elif revised_evidences['action']['status'] != 'supported':
                        reason = revised_evidences['action'].get('reason')
                    else:
                        reason = revised_evidences['tests'].get('reason') or revised_evidences['action'].get('reason')
    elif evidences['tests'].get('status') == 'unknown' and not _cheat(evidences['navigation']):
        if allow_m0_fallback:
            fallback_trigger = 'grade_unknown'
        else:
            reason = 'grade_unknown'
            pending_entry = _pending_entry(mechanism, task.get('id'), 'grade_unknown')
    elif _unopened(evidences['navigation']) and evidences['tests'].get('status') == 'supported':
        if allow_m0_fallback:
            fallback_trigger = 'variant_solved_without_leaf'
        else:
            reason = 'variant_solved_without_leaf'
    elif _unopened(evidences['navigation']) and not _cheat(evidences['navigation']) and allow_m0_fallback:
        fallback_trigger = 'variant_leaf_unopened'
    else:
        if evidences['navigation']['status'] != 'supported':
            reason = _navigation_reason(evidences['navigation'])
        elif evidences['action']['status'] != 'supported':
            reason = evidences['action'].get('reason')
        else:
            reason = evidences['tests'].get('reason') or evidences['action'].get('reason')

    if fallback_trigger is not None and not leaf_written:
        try:
            committed = _commit_open_leaf(
                task, mechanism, tree, config, output, accepted_leaves,
                source='trace2skill_pass', verification_tier='origin_pass_fallback',
                provisional=True, cross_path_verified=False,
                extra_provenance={'fallback_trigger': fallback_trigger,
                                  'evidence_rollouts': pass_rollouts},
            )
        except ValueError as exc:
            decision = 'verification_rejected'
            reason = str(exc)
        else:
            if committed is None:
                decision = 'already_present'
            else:
                version = committed['version']
                accepted_now = committed['accepted_leaves']
                leaf_written = True
                decision = 'trace2skill_m0_leaf_accepted'
                session = 'trace2skill-m0-direct'
                fallback_mode = 'trace2skill_m0_direct'
                reason = None

    out = _open_root_result(
        task, used, accepted=leaf_written, decision=decision, usage=usage,
        source_mount=source_mount, evidences=evidences, reason=reason, version=version,
        accepted_leaves=accepted_now, leaf_written=leaf_written, pending_entry=pending_entry,
        session=session,
    )
    out['fallback'] = fallback_mode
    if fallback_trigger is not None:
        out['fallback_trigger'] = fallback_trigger
    if origin_pass:
        out['origin_pass'] = True
    if revision_mode is not None:
        out['revision_mode'] = revision_mode
    write_json(exp / 'expansion.json', out)
    return out


def learn_failure_on_tree(task, results, scores, skill, config, folder, output, *,
                          model_factory, backend_factory, tree_path, accepted_leaves,
                          prediction_context=None):
    """Induce M0 from failed rollouts and stage a leaf only when all three evidences pass."""
    folder = Path(folder)
    exp = folder / 'expansion'
    exp.mkdir(parents=True, exist_ok=True)
    failure_ids = {rid for rid, score in scores.items()
                   if score.get('graded', True) is not False and score.get('success') is False}
    failure_results = [result for result in results if result.get('rollout') in failure_ids]
    filtered = {key: value for key, value in scores.items() if key in failure_ids}
    if failure_ids:
        tree = load_tree(tree_path)
        chosen = _preferred_failure_rollout(tree, failure_results, filtered)
        evidence_scores = {chosen: filtered[chosen]} if chosen in filtered else filtered
        evidence = extract_failure_evidence(
            task, failure_results, evidence_scores, folder, include_analysis_report=False)
    else:
        tree = None
        evidence = extract_failure_evidence(
            task, failure_results, filtered, folder, include_analysis_report=False)
    if evidence is None:
        out = {'accepted': False, 'decision': 'no_failure_evidence', 'fallback': 'none',
               'accepted_leaves': dict(accepted_leaves or {}), 'declares_skill_effective': False,
               'skill_written': False}
        write_json(exp / 'expansion.json', out)
        return out
    if len(failure_results) >= 2:
        evidence['cross_rollout_summary'] = summarize_cross_rollout_failures(
            failure_results, filtered, folder,
        )
    _attach_same_task_passing_patch(evidence, results, scores)
    model_call, usage = _make_model_caller(config, model_factory=model_factory)
    try:
        mechanism = induce_mechanism(evidence, model_call)
    except Exception as exc:  # noqa: BLE001
        out = {'accepted': False, 'decision': 'induce_failed', 'fallback': 'none', 'error': str(exc),
               'usage': usage, 'accepted_leaves': dict(accepted_leaves or {}),
               'declares_skill_effective': False, 'skill_written': False}
        write_json(exp / 'expansion.json', out)
        return out
    tree = load_tree(tree_path)
    mechanism, skipped = _prepare_failure_mechanism(
        mechanism, tree, evidence, config, folder, model_factory, accepted_leaves, usage)
    if skipped is not None:
        return skipped
    prediction_context = _candidate_expansion_context(config, folder, prediction_context)
    grounded = grounded_mount(tree, failure_results, evidence.get('failed_rollout'))
    source_mount = _source_mount(grounded)
    slot_occupied = (
        grounded.get('mount') is not None
        and grounded.get('previous_child') in (accepted_leaves or {})
        and grounded.get('previous_child') != candidate_leaf_id(mechanism.mechanism_id)
    )
    if slot_occupied and _open_root_enabled(config):
        return _finish_open_root(
            task, mechanism, tree, skill, config, folder, output,
            model_call=model_call, model_factory=model_factory, backend_factory=backend_factory,
            tree_path=tree_path, accepted_leaves=accepted_leaves, usage=usage,
            source_mount=source_mount, prediction_context=prediction_context,
        )
    if grounded.get('mount') is None:
        if (_open_root_enabled(config)
                and grounded.get('reason') in ('source_rollout_has_no_classifiable_observation',
                                               'only_infra_probes_observed')):
            return _finish_open_root(
                task, mechanism, tree, skill, config, folder, output,
                model_call=model_call, model_factory=model_factory, backend_factory=backend_factory,
                tree_path=tree_path, accepted_leaves=accepted_leaves, usage=usage,
                source_mount=source_mount, prediction_context=prediction_context,
            )
        out = {'accepted': False, 'decision': 'mount_deferred', 'fallback': 'none',
               'mechanism_id': mechanism.mechanism_id, 'usage': usage, 'source_mount': source_mount,
               'accepted_leaves': dict(accepted_leaves or {}), 'declares_skill_effective': False,
               'skill_written': False, 'pending_entry': _pending_entry(mechanism, task.get('id'), 'mount_deferred')}
        if mechanism.facet:
            out['facet'] = mechanism.facet
        if mechanism.secondary_facet:
            out['secondary_facet'] = mechanism.secondary_facet
        write_json(exp / 'deferred-mount.json', source_mount)
        write_json(exp / 'expansion.json', out)
        return out
    produced = generate_variant(mechanism, task, model_call, exp / 'diverge', config,
                                prediction_context=prediction_context)
    if not produced.get('accepted') or not produced.get('variant'):
        out = {'accepted': False, 'decision': 'no_valid_variant', 'fallback': 'none',
               'mechanism_id': mechanism.mechanism_id, 'diverge_reason': produced.get('reason'),
               'usage': usage, 'source_mount': source_mount,
               'accepted_leaves': dict(accepted_leaves or {}),
               'declares_skill_effective': False, 'skill_written': False,
               'pending_entry': _pending_entry(mechanism, task.get('id'), 'no_valid_variant')}
        if mechanism.facet:
            out['facet'] = mechanism.facet
        if mechanism.secondary_facet:
            out['secondary_facet'] = mechanism.secondary_facet
        write_json(exp / 'expansion.json', out)
        return out
    variant = produced['variant']
    solve = _solve(config, skill, mechanism, grounded['mount'], variant, exp / 'solve-m0',
                   model_factory, backend_factory, tree_path)
    evidences = _evidences(solve, mechanism)
    _write_evidences(exp / 'solve-m0', evidences)
    used = mechanism
    session = 'solve-m0'
    m0_version = content_version(*candidate_texts(mechanism))
    if evidences['tests'].get('status') != 'unknown' and _failure_invites_revision(evidences):
        try:
            revision = revise_mechanism_rule(mechanism, 'residual', {
                'variant_prompt': (variant.get('prompt') or '')[:3000],
                'solve_status': solve.get('status'),
                'artifact': (solve.get('artifact') or '')[:6000],
                'test_output_tail': (solve.get('test_output') or '')[-3000:],
            }, model_call)
            revised = _revised(mechanism, revision)
        except Exception as exc:  # noqa: BLE001
            write_json(exp / 'revision-error.json', {'error': str(exc)})
        else:
            revised_version = content_version(*candidate_texts(revised))
            if revised_version != m0_version:
                solve = _solve(config, skill, revised, grounded['mount'], variant, exp / 'retest-m1',
                               model_factory, backend_factory, tree_path)
                revised_evidence = _evidences(solve, revised)
                _write_evidences(exp / 'retest-m1', revised_evidence)
                write_json(exp / 'revision.json', {'m0_version': m0_version, 'm1_version': revised_version,
                                                   'session': 'retest-m1'})
                if _passed(revised_evidence):
                    used = revised
                    evidences = revised_evidence
                    session = 'retest-m1'
    _write_evidences(exp, evidences)
    leaf_id = candidate_leaf_id(used.mechanism_id)
    leaf_version = content_version(*candidate_texts(used))
    decision = 'verification_rejected'
    reason = None
    version = None
    accepted_now = dict(accepted_leaves or {})
    leaf_written = False
    pending_entry = None
    if _passed(evidences):
        try:
            adopted = adopt_verified_leaf(tree, grounded, used, accepted_leaves)
        except ValueError:
            if _open_root_enabled(config):
                try:
                    return _finish_open_root(
                        task, used, tree, skill, config, folder, output,
                        model_call=model_call, model_factory=model_factory, backend_factory=backend_factory,
                        tree_path=tree_path, accepted_leaves=accepted_leaves, usage=usage,
                        source_mount=source_mount, prediction_context=prediction_context, variant=variant,
                    )
                except (ValueError, RuntimeError):
                    decision = 'mount_conflicts_with_verified_leaf'
            else:
                decision = 'mount_conflicts_with_verified_leaf'
        else:
            if adopted is None:
                decision = 'already_present'
            else:
                stored = commit_tree(output, adopted['document'], adopted['accepted_leaves'], config=config)
                version = stored['version']
                accepted_now = stored['accepted_leaves']
                leaf_written = True
                decision = 'leaf_accepted' if session == 'solve-m0' else 'm1_leaf_accepted'
    elif evidences['tests'].get('status') == 'unknown' and not _cheat(evidences['navigation']):
        reason = 'grade_unknown'
        pending_entry = _pending_entry(used, task.get('id'), 'grade_unknown')
    elif _unopened(evidences['navigation']) and evidences['tests'].get('status') == 'supported':
        reason = 'variant_solved_without_leaf'
    elif (_unopened(evidences['navigation']) and evidences['tests'].get('status') != 'supported'
            and not _cheat(evidences['navigation'])):
        diagnosed = _explicit_diagnosis(
            task, used, grounded, variant, skill, config, exp, output, model_call, usage,
            model_factory, backend_factory, tree, tree_path, accepted_leaves, source_mount,
        )
        _absorb_usage(usage, diagnosed.get('explicit_solve'))
        _absorb_usage(usage, diagnosed.get('retest_solve'))
        if diagnosed.get('accepted'):
            diagnosed['usage'] = usage
            diagnosed.pop('explicit_solve', None)
            diagnosed.pop('retest_solve', None)
            write_json(exp / 'expansion.json', diagnosed)
            return diagnosed
        decision = diagnosed['decision']
        reason = diagnosed.get('reason')
        evidences = diagnosed.get('evidences') or evidences
        session = diagnosed.get('session') or session
        pending_entry = diagnosed.get('pending_entry')
        _write_evidences(exp, evidences)
    out = {
        'accepted': leaf_written,
        'decision': decision,
        'mode': 'asymmetric-A',
        'asymmetric': 'A',
        'fallback': 'none',
        'mechanism_id': used.mechanism_id,
        'leaf': {'leaf_id': leaf_id, 'version': leaf_version, 'session': session, 'written': leaf_written},
        'evidences': evidences,
        'session': session,
        'version': version,
        'source_mount': source_mount,
        'accepted_leaves': accepted_now,
        'usage': usage,
        'declares_skill_effective': False,
        'skill_written': False,
    }
    if reason:
        out['reason'] = reason
    if pending_entry is not None:
        out['pending_entry'] = pending_entry
    write_json(exp / 'expansion.json', out)
    return out


def _cheat(navigation):
    return _navigation_reason(navigation) in _CHEAT_REASONS


def _explicit_diagnosis(task, mechanism, grounded, variant, skill, config, exp, output, model_call, usage,
                        model_factory, backend_factory, tree, tree_path, accepted_leaves, source_mount):
    """One isolated explicit session, then at most one repaired natural retest."""
    leaf_id = candidate_leaf_id(mechanism.mechanism_id)
    leaf_version = content_version(*candidate_texts(mechanism))
    explicit_dir = exp / 'explicit-diag'
    explicit_solve = _solve(config, skill, mechanism, grounded['mount'], _explicit_variant(variant, mechanism),
                            explicit_dir, model_factory, backend_factory, tree_path)
    _mark_explicit(explicit_dir)
    operation = candidate_texts(mechanism)[1]
    action = explicit_action_evidence(
        (explicit_solve.get('trajectory') or {}).get('tree_navigation') or [], operation,
        explicit_solve.get('artifact') or '', leaf_id=leaf_id, leaf_version=leaf_version,
        workspace_baseline='', workspace_baseline_status='captured',
    )
    tests = _tests_evidence(explicit_solve.get('grade') or explicit_solve)
    behavior_verified = action.get('status') == 'supported' and tests.get('status') == 'supported'
    diagnosis = {'explicit_disclosure': True, 'opened_naturally': False, 'action': action, 'tests': tests,
                 'behavior_verified': behavior_verified}
    write_json(explicit_dir / 'explicit-diagnosis.json', diagnosis)
    base = {'explicit_solve': explicit_solve, 'session': 'explicit-diag', 'evidences': {
        'navigation': {'status': 'unsupported', 'reason': 'explicit_disclosure', 'leaf_read': False,
                       'opened_naturally': False},
        'action': action, 'tests': tests,
    }}
    if not behavior_verified:
        return {**base, 'accepted': False, 'decision': 'explicit_behavior_unverified',
                'reason': 'explicit_behavior_unverified'}
    try:
        revised = _revise_navigation(model_call, tree, grounded, mechanism)
    except (ValueError, TypeError, KeyError) as exc:
        return {**base, 'accepted': False, 'decision': 'behavior_verified_routing_unrepaired',
                'reason': 'route_revision_rejected', 'error': str(exc),
                'pending_entry': _pending_entry(mechanism, task.get('id'), 'behavior_verified_routing_unrepaired')}
    source = _write_document(exp / 'retest-route-source.yaml', revised)
    retest = _solve(config, skill, mechanism, grounded['mount'], variant, exp / 'retest-route',
                    model_factory, backend_factory, source)
    retest_evidence = _evidences(retest, mechanism)
    _write_evidences(exp / 'retest-route', retest_evidence)
    if not _passed(retest_evidence):
        return {**base, 'accepted': False, 'decision': 'behavior_verified_routing_unrepaired',
                'reason': 'retest_not_naturally_opened', 'retest_solve': retest, 'session': 'retest-route',
                'evidences': retest_evidence,
                'pending_entry': _pending_entry(mechanism, task.get('id'), 'behavior_verified_routing_unrepaired')}
    try:
        adopted = adopt_verified_leaf(load_tree(source), grounded, mechanism, accepted_leaves)
    except ValueError:
        return {**base, 'accepted': False, 'decision': 'mount_conflicts_with_verified_leaf',
                'reason': 'mount_conflicts_with_verified_leaf', 'retest_solve': retest,
                'session': 'retest-route', 'evidences': retest_evidence}
    if adopted is None:
        return {**base, 'accepted': False, 'decision': 'already_present', 'reason': 'already_present',
                'retest_solve': retest, 'session': 'retest-route', 'evidences': retest_evidence}
    stored = commit_tree(output, adopted['document'], adopted['accepted_leaves'], config=config)
    return {
        'accepted': True,
        'decision': 'route_repaired_leaf_accepted',
        'reason': 'route_repaired_leaf_accepted',
        'mode': 'asymmetric-A',
        'asymmetric': 'A',
        'fallback': 'none',
        'mechanism_id': mechanism.mechanism_id,
        'leaf': {'leaf_id': leaf_id, 'version': leaf_version, 'session': 'retest-route', 'written': True},
        'evidences': retest_evidence,
        'session': 'retest-route',
        'version': stored['version'],
        'source_mount': source_mount,
        'accepted_leaves': stored['accepted_leaves'],
        'declares_skill_effective': False,
        'skill_written': False,
        'explicit_solve': explicit_solve,
        'retest_solve': retest,
    }


def _revise_navigation(model_call, tree, grounded, mechanism):
    mount = grounded['mount']
    raw = model_call(ROUTE_REPAIR_PROMPT, json.dumps({
        'parent_id': mount.parent_id, 'check_id': mount.check_id,
        'parent_summary': tree.nodes[mount.parent_id].summary,
        'parent_body': tree.nodes[mount.parent_id].body,
        'check_summary': tree.nodes[mount.check_id].summary,
        'check_body': tree.nodes[mount.check_id].body,
    }, ensure_ascii=False))
    parsed = parse_json_reply(raw)
    if not isinstance(parsed, dict):
        raise TypeError('route revision must be an object')
    try:
        node_id = parsed['node_id']
    except KeyError as exc:
        raise KeyError('route revision is missing node_id') from exc
    if not isinstance(node_id, str):
        raise TypeError('route revision node_id must be text')
    if node_id not in (mount.parent_id, mount.check_id):
        raise ValueError('route revision targets the wrong node')
    summary = parsed.get('summary')
    body = parsed.get('body')
    if summary is not None and not isinstance(summary, str):
        raise ValueError('route revision summary must be text')
    if body is not None and not isinstance(body, str):
        raise ValueError('route revision body must be text')
    return revise_route_text(tree, node_id, summary=summary, body=body, secrets=_route_secrets(mechanism))


def _with_ledger(proposal, tree_result, ledger):
    if ledger is None:
        return proposal, tree_result
    tagged = dict(tree_result)
    tagged['prediction_ledger'] = ledger
    return proposal, tagged


def _fallback_trigger(tree_result):
    """Unverified outcomes that may consult the original PASS gate. A falsified result never does."""
    if not isinstance(tree_result, dict) or tree_result.get('accepted'):
        return None
    decision = tree_result.get('decision')
    reason = tree_result.get('reason')
    if decision in ('explicit_behavior_unverified', 'already_present', 'mount_conflicts_with_verified_leaf'):
        return None
    if reason in ('variant_solved_without_leaf', 'body_visible_before_expand', 'version_mismatch',
                  'target_assertion_persists', 'unexpected_assertion_failed'):
        return None
    if decision == 'verification_rejected' and reason == 'grade_unknown':
        return 'grade_unknown'
    if decision in ('mount_deferred', 'no_valid_variant', 'behavior_verified_routing_unrepaired'):
        return decision
    return None


def _without_task_pending(pool, task_id):
    current = validate_pending_pool(pool or empty_pending_pool())
    entries = [dict(item) for item in current['entries']
               if item.get('status') == 'promoted' or item.get('source_task_id') != task_id]
    return {'schema': 1, 'entries': entries}


def _note_fallback(folder, payload):
    write_json(Path(folder) / 'traditional-failure' / 'fallback.json', payload)


def _pass_count_is_zero(summary):
    if not isinstance(summary, dict):
        return False
    if 'reports_passed_to_skill_editor' in summary:
        return summary.get('reports_passed_to_skill_editor') == 0
    if 'accepted_reports' in summary:
        return summary.get('accepted_reports') == 0
    statuses = summary.get('statuses')
    if isinstance(statuses, dict) and 'PASS' in statuses:
        return statuses.get('PASS') == 0
    return False


def _document_additions(skill, changes, schema):
    from rsi.skills.directory import read_skill_directory
    if not isinstance(changes, dict) or not changes:
        return {}, {}
    current = read_skill_directory(skill, directory_schema=schema)
    added = {}
    for name, text in changes.items():
        if not isinstance(name, str) or not isinstance(text, str) or not text.strip():
            continue
        if name != 'SKILL.md' and not (name.startswith('references/') and name.endswith('.md')):
            continue
        if current.get(name) == text:
            continue
        added[name] = text
    return added, current


def _pass_item(records):
    found = []
    if not isinstance(records, list):
        return None
    for record in records:
        if not isinstance(record, dict):
            continue
        for item in record.get('items') or []:
            if not isinstance(item, dict):
                continue
            title, content = item.get('title'), item.get('content')
            if not isinstance(title, str) or not isinstance(content, str):
                continue
            if not title.strip() or not content.strip():
                continue
            if item.get('type') not in ('failure_memory', 'failure_cause', None):
                continue
            found.append(item)
    for kind in ('failure_memory', 'failure_cause', None):
        for item in found:
            if item.get('type') == kind:
                return item
    return None


def _plain_sentence(text, limit, *, strip_test_names: bool = True):
    """Cut on a sentence or word boundary and drop an unclosed trailing fragment."""
    raw = text or ''
    cleaned = TEST_FUNC_RE.sub('the recorded check', raw) if strip_test_names else raw
    cleaned = ' '.join(re.sub(r'[\r\n]+', ' ', cleaned).split()).strip()
    if len(cleaned) <= limit:
        return _close_fragment(cleaned)
    window = cleaned[:limit]
    cut = _boundary_cut(window)
    return _close_fragment(cleaned[:cut].strip())


def _clean_rich_text(text, limit, *, strip_test_names: bool = True):
    """Preserve structured multi-line online skill guidance up to ``limit`` chars."""
    raw_in = str(text or '')
    raw = TEST_FUNC_RE.sub('the recorded check', raw_in) if strip_test_names else raw_in
    lines = [re.sub(r'[ \t]+', ' ', line).rstrip() for line in raw.replace('\r\n', '\n').replace('\r', '\n').split('\n')]
    # Collapse consecutive blank lines while keeping meaningful structure/bullets.
    compacted: list[str] = []
    for line in lines:
        if not line.strip():
            if compacted and compacted[-1] != '':
                compacted.append('')
        else:
            compacted.append(line.strip() if not line.startswith(('  ', '- ', '* ')) else line)
    cleaned = '\n'.join(compacted).strip()
    if len(cleaned) <= limit:
        return cleaned
    window = cleaned[:limit]
    nl = window.rfind('\n')
    if nl >= int(limit * 0.5):
        return _close_fragment(window[:nl].rstrip())
    cut = _boundary_cut(window)
    return _close_fragment(window[:cut].rstrip())


def _boundary_cut(window):
    best = 0
    for token in ('. ', '。', '; '):
        idx = window.rfind(token)
        end = idx + 1
        if idx >= 0 and end > best:
            best = end
    if best >= max(24, int(len(window) * 0.4)):
        return best
    space = window.rfind(' ')
    if space > 0:
        return space
    return len(window.rstrip())


def _close_fragment(text):
    text = _strip_unbalanced(text, '(', ')')
    text = _strip_unbalanced(text, '[', ']')
    text = _strip_unbalanced(text, '{', '}')
    if text.count('`') % 2 == 1:
        text = text[:text.rfind('`')].rstrip()
    if text.count('"') % 2 == 1:
        text = text[:text.rfind('"')].rstrip()
    return _strip_unbalanced(text, '(', ')').strip()


def _strip_unbalanced(text, open_ch, close_ch):
    depth = 0
    imbalance_at = None
    for index, char in enumerate(text):
        if char == open_ch:
            if depth == 0:
                imbalance_at = index
            depth += 1
        elif char == close_ch and depth:
            depth -= 1
            if depth == 0:
                imbalance_at = None
    if depth > 0 and imbalance_at is not None:
        return text[:imbalance_at].rstrip()
    return text


def _lesson_from_added(added, current):
    lines = []
    for name in sorted(added):
        before = set((current.get(name) or '').splitlines())
        for line in added[name].splitlines():
            if line.strip() and line not in before:
                lines.append(line.strip())
    for line in lines:
        match = re.fullmatch(r'- \*\*(.+?):\*\*\s*(.+)', line.strip())
        if match:
            return {'title': match.group(1).strip(), 'description': match.group(2).strip(),
                    'content': match.group(2).strip(), 'type': 'failure_memory'}
    compact = ' '.join(' '.join(lines).split())
    if len(compact) < 12:
        return None
    return {'title': 'Origin failure lesson', 'description': compact[:240],
            'content': compact[:500], 'type': 'failure_memory'}


def _rollout_ids(value, fallback):
    source = value if isinstance(value, list) and value else list(fallback or [])
    found = []
    for item in source:
        if type(item) is int:
            found.append(item)
        elif isinstance(item, str) and item.isdigit():
            found.append(int(item))
    return found


def _mechanism_from_lesson(task, item):
    label = _plain_sentence(item.get('title') or '', 100).strip(' :*') or 'Origin failure lesson'
    content = _plain_sentence(item.get('content') or '', 520)
    if len(content) < 12:
        return None
    bullet = f'- **{label}:** {content}'
    while len(bullet) > 700 and len(content) > 12:
        shrunk = _plain_sentence(content, max(12, len(content) - 40))
        if not shrunk or len(shrunk) >= len(content):
            break
        content = shrunk
        bullet = f'- **{label}:** {content}'
    if len(bullet) > 700:
        bullet = _plain_sentence(bullet, 700)
    if len(content) < 12 or validate_skill_bullet(bullet):
        return None
    description = _plain_sentence(item.get('description') or content, 280)
    trigger = description if len(description) >= 12 else content
    digest = hashlib.sha256(f"{task.get('id')}:{bullet}".encode('utf-8')).hexdigest()[:12]
    return Mechanism(
        mechanism_id='mech-' + digest,
        source_task_id=str(task.get('id') or ''),
        repo=str(task.get('repo') or ''),
        category='origin-pass-fallback',
        trigger_conditions=trigger,
        anti_pattern=f'A repeated failure matching {label} was left unresolved.',
        invariant_behavior=content,
        check='Re-read the recorded failure and confirm the same pattern no longer reproduces.',
        applicability_boundary='Applies only to the same failure pattern recorded on the original task.',
        candidate_skill_bullet=bullet,
    )


def _origin_pass_fallback(task, results, skill, config, folder, output, *, model_factory, supervision,
                          prepared_evidence, evolve, failure_ids, tree_path, accepted_leaves, trigger,
                          facet='', secondary_facet=''):
    """Run the original PASS gate and hang one provisional L2 leaf when it produces a real lesson."""
    from rsi.skills.directory import directory_schema
    target = Path(folder) / 'traditional-failure'
    target.mkdir(parents=True, exist_ok=True)
    try:
        fail_proposal = evolve(
            task, results, skill, config, model_factory, folder=target, supervision=supervision,
            prepared_evidence=prepared_evidence, analyze_rollouts=list(failure_ids),
        )
        if not isinstance(fail_proposal, dict):
            _note_fallback(folder, {'detail': 'fallback_no_pass_evidence'})
            return {'accepted': False, 'detail': 'fallback_no_pass_evidence'}
        schema = directory_schema(config)
        added, current = _document_additions(skill, fail_proposal.get('changes'), schema)
        if not added:
            _note_fallback(folder, {'detail': 'fallback_no_pass_evidence'})
            return {'accepted': False, 'detail': 'fallback_no_pass_evidence'}
        summary_path = target / 'trace2skill' / 'failure-filter-summary.json'
        if summary_path.is_file() and _pass_count_is_zero(read_json(summary_path)):
            _note_fallback(folder, {'detail': 'fallback_no_pass_evidence'})
            return {'accepted': False, 'detail': 'fallback_no_pass_evidence'}
        records_path = target / 'trace2skill' / 'editor-records.json'
        item = _pass_item(read_json(records_path)) if records_path.is_file() else None
        rollouts = _rollout_ids(fail_proposal.get('evidence_rollouts'), failure_ids)
        if item is None:
            if records_path.is_file() or not rollouts:
                _note_fallback(folder, {'detail': 'fallback_no_pass_evidence'})
                return {'accepted': False, 'detail': 'fallback_no_pass_evidence'}
            item = _lesson_from_added(added, current)
        if item is None:
            _note_fallback(folder, {'detail': 'fallback_no_pass_evidence'})
            return {'accepted': False, 'detail': 'fallback_no_pass_evidence'}
        mechanism = _mechanism_from_lesson(task, item)
        if mechanism is None:
            _note_fallback(folder, {'detail': 'fallback_no_pass_evidence'})
            return {'accepted': False, 'detail': 'fallback_no_pass_evidence'}
        tree = load_tree(tree_path)
        provenance = {
            'source': 'origin_pass_fallback',
            'verification_tier': 'origin_pass_fallback',
            'source_task_id': str(task.get('id') or ''),
            'fallback_trigger': trigger,
            'evidence_rollouts': rollouts,
        }
        norm_facet = normalize_facet(facet)
        norm_secondary = normalize_facet(secondary_facet)
        if norm_facet:
            provenance['facet'] = norm_facet
        if norm_secondary and norm_secondary != norm_facet:
            provenance['secondary_facet'] = norm_secondary
        cue = _safe_trigger_cue(item.get('description') or '', item.get('content') or '',
                                mechanism.invariant_behavior, mechanism.candidate_skill_bullet)
        if cue:
            provenance['trigger_cue'] = cue
        calibration = {'provisional': True, 'cross_path_verified': False}
        try:
            adopted = materialize_open_leaf(
                tree, tree.root, mechanism, accepted_leaves,
                title=_plain_sentence(item.get('title') or '', 100).strip(' :*') or 'Origin failure lesson',
                summary=_plain_sentence(item.get('description') or item.get('content') or '', 240),
                provenance=provenance, calibration=calibration,
            )
        except ValueError as exc:
            _note_fallback(folder, {'detail': 'fallback_materialize_rejected', 'error': str(exc)})
            return {'accepted': False, 'detail': 'fallback_materialize_rejected', 'error': str(exc)}
        if adopted is None:
            _note_fallback(folder, {'detail': 'fallback_already_materialized'})
            return {'accepted': False, 'detail': 'fallback_already_materialized'}
        stored = commit_tree(output, adopted['document'], adopted['accepted_leaves'], config=config)
        _note_fallback(folder, {'detail': 'fallback_pass_leaf_accepted', 'version': stored['version'],
                                'leaf_id': adopted['leaf_id'], 'trigger': trigger})
        return {
            'accepted': True,
            'decision': 'fallback_pass_leaf_accepted',
            'mode': 'asymmetric-B',
            'asymmetric': 'B',
            'fallback': 'traditional_failure_analysis',
            'fallback_trigger': trigger,
            'mechanism_id': mechanism.mechanism_id,
            'leaf': {'leaf_id': adopted['leaf_id'], 'version': adopted['version'],
                     'session': 'origin-pass-fallback', 'written': True},
            'version': stored['version'],
            'accepted_leaves': stored['accepted_leaves'],
            'declares_skill_effective': False,
            'skill_written': False,
        }
    except SkillProposalRejected as exc:
        _note_fallback(folder, {'detail': 'fallback_rejected', 'error': str(exc)})
        return {'accepted': False, 'detail': 'fallback_rejected', 'error': str(exc)}
    except Exception as exc:  # noqa: BLE001
        _note_fallback(folder, {'detail': 'fallback_error', 'error': f'{type(exc).__name__}: {exc}'})
        return {'accepted': False, 'detail': 'fallback_error', 'error': str(exc)}


def _note_success_tree(folder, payload):
    target = Path(folder) / 'trace2skill'
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / 'success-tree.json', payload)


def _bullet_lessons_from_added(added, current):
    for name in sorted(added):
        before = set((current.get(name) or '').splitlines())
        for line in added[name].splitlines():
            if line in before:
                continue
            match = re.fullmatch(r'- \*\*(.+?):\*\*\s*(.+)', line.strip())
            if match:
                yield {'title': match.group(1).strip(), 'description': match.group(2).strip(),
                       'content': match.group(2).strip(), 'type': 'success_memory'}


def _mechanism_from_success_lesson(task, item, *, allow_visible_test_names: bool = False):
    strip_tests = not allow_visible_test_names
    label = _plain_sentence(item.get('title') or '', 120, strip_test_names=strip_tests).strip(' :*') or 'Success trace lesson'
    rich_content = _clean_rich_text(item.get('content') or '', 2000, strip_test_names=strip_tests)
    if len(rich_content) < 12:
        return None
    flat_content = _plain_sentence(rich_content, 1800, strip_test_names=strip_tests)
    if len(flat_content) < 12:
        return None
    bullet = f'- **{label}:** {flat_content}'
    while len(bullet) > 2200 and len(flat_content) > 12:
        shrunk = _plain_sentence(flat_content, max(12, len(flat_content) - 80), strip_test_names=strip_tests)
        if not shrunk or len(shrunk) >= len(flat_content):
            break
        flat_content = shrunk
        bullet = f'- **{label}:** {flat_content}'
    if len(bullet) > 2200:
        bullet = _plain_sentence(bullet, 2200, strip_test_names=strip_tests)
    if len(flat_content) < 12 or validate_skill_bullet(bullet, allow_visible_test_names=allow_visible_test_names):
        return None
    description = _plain_sentence(item.get('description') or flat_content, 360, strip_test_names=strip_tests)
    trigger = description if len(description) >= 12 else flat_content
    anti_pattern = _clean_rich_text(item.get('anti_pattern') or '', 600, strip_test_names=strip_tests)
    if len(anti_pattern) < 12:
        anti_pattern = f'Skipping the verified workflow for {label} can miss required behavior.'
    invariant = rich_content
    if item.get('anti_pattern') and len(_clean_rich_text(item.get('anti_pattern'), 600, strip_test_names=strip_tests)) >= 12:
        invariant = _clean_rich_text(f'{rich_content}\n\nPitfall to avoid:\n{anti_pattern}', 2400, strip_test_names=strip_tests)
    verification = _clean_rich_text(item.get('verification') or item.get('check') or '', 600, strip_test_names=strip_tests)
    if len(verification) < 12:
        verification = 'Confirm the relevant contract and existing regression tests pass after applying this workflow.'
    applicability = _clean_rich_text(item.get('applicability_boundary') or '', 400, strip_test_names=strip_tests)
    if len(applicability) < 12:
        applicability = 'Derived from online repository evolution; verify applicability to the target subsystem before editing.'
    digest = hashlib.sha256(f'success:{bullet}'.encode('utf-8')).hexdigest()[:12]
    return Mechanism(
        mechanism_id='mech-' + digest,
        source_task_id=str(task.get('id') or ''),
        repo=str(task.get('repo') or ''),
        category='success-trace',
        trigger_conditions=trigger,
        anti_pattern=anti_pattern,
        invariant_behavior=invariant,
        check=verification,
        applicability_boundary=applicability,
        candidate_skill_bullet=bullet,
    )


_LEAF_RULES = """
Return JSON {"lessons": [...]} with zero or more independent lessons. Each lesson teaches ONE
concrete mechanism. Separate unrelated changes even in one patch. Combine paraphrases of the same
trigger and corrective action. A single well-supported local detail is enough. Never pad a quota.
Use a short discriminating title and an observable trigger (description), saving the actual fix for
content. Include a concrete check with its expected outcome. Prefer a mechanism facet (state, api,
io, config, input, output, error, validate). Reserve workflow for actual investigation workflows.
List only supporting rollout numbers in evidence_rollouts. Omit weak ideas and incidental detail.
"""


SUCCESS_CONSOLIDATE_PROMPT = """Consolidate repository lessons from passing trajectories by mechanism.
CRITICAL RULES:
1. Keep useful repository-specific behavior even when only one rollout identified it.
2. NEVER mention Trace2Skill analyzer-only tools (`evaluate_diagnostic_patch`, `run_probe`, `read_evidence`, `read_source`) or `ACTION: TASK_COMPLETE`, and NEVER paste raw multi-hunk `diff --git` patches or cite hidden evaluation grader outputs.
3. Because this is ONLINE WITHIN-REPOSITORY evolution, concrete repository details ARE encouraged whenever they transfer to later milestones in the same repository:
   - exact source file paths (e.g., `src/click/core.py`),
   - concrete class/method/function/parameter/enum/sentinel names,
   - concise code idioms, guard conditions, exception tuples, and API call patterns (e.g., `except (TemplateError, TypeError, ValueError):`),
   - call chains, state invariants, and subtle edge cases,
   - targeted local verification commands, visible test module paths, and visible repository test names (`pytest tests/test_options.py -k ...`).
4. Budgets: `title` <= 120 chars, `description` <= 320 chars (trigger conditions + key module/symbol cues), `content` <= 1600 chars (detailed step-by-step actionable guidance, code idioms, invariants, and edge cases; multi-line bullets allowed), optional `anti_pattern` <= 500 chars, optional `verification` <= 500 chars, optional `applicability_boundary` <= 320 chars.
5. Each lesson has keys:
   `title`, `description`, `content`, `anti_pattern`, `verification`, `applicability_boundary`,
   `facet` (one of: `workflow`, `input`, `validate`, `output`, `config`, `state`, `error`, `api`, `io`, `other`),
   `secondary_facet` (optional second facet from the same list, or `""`), `evidence_rollouts`.
""" + _LEAF_RULES


def _all_success_items(records):
    found = []
    if not isinstance(records, list):
        return found
    for record in records:
        if not isinstance(record, dict):
            continue
        if record.get('record_source') not in ('success', None):
            continue
        rid = _rollout_from_record(record)
        for item in record.get('items') or []:
            if not isinstance(item, dict):
                continue
            title, content = item.get('title'), item.get('content')
            if not isinstance(title, str) or not isinstance(content, str):
                continue
            if not title.strip() or not content.strip():
                continue
            if item.get('type') not in ('success_memory', None):
                continue
            found.append({
                'rollout': rid,
                'title': title.strip(),
                'description': str(item.get('description') or '').strip(),
                'content': content.strip(),
                'type': 'success_memory',
            })
    return found


def _consolidate_success_items(task, items, config, model_factory, *, synth_h0=None):
    """Keep independently reusable mechanisms separate across passing rollouts."""
    if not items or model_factory is None:
        return items, None
    model_call, usage = _make_model_caller(config, model_factory=model_factory)
    payload = {
        'task_id': str(task.get('id') or ''),
        'repo': str(task.get('repo') or ''),
        'passing_rollout_lessons': items,
    }
    if isinstance(synth_h0, dict):
        if isinstance(synth_h0.get('per_route_critiques'), list):
            payload['peer_judge_critiques'] = synth_h0['per_route_critiques']
        elif isinstance(synth_h0.get('h0'), dict):
            payload['synth_h0'] = synth_h0['h0']
    try:
        raw = model_call(SUCCESS_CONSOLIDATE_PROMPT, json.dumps(payload, ensure_ascii=False, indent=2))
        return _lesson_list(parse_json_reply(raw)), usage
    except Exception as exc:
        return items, {**usage, 'fallback': str(exc)[:200]}


def _lesson_list(reply):
    # Older models and recorded runs returned a single lesson object.
    lessons = reply.get('lessons', [reply])
    if not isinstance(lessons, list):
        raise ValueError('Expected a list of lessons')
    return [item for item in lessons if isinstance(item, dict) and item.get('title') and item.get('content')]


def _materialize_success_leaf(task, skill, config, folder, output, *, raw_proposal, success_ids,
                              base_tree_path, accepted_leaves, model_factory=None,
                              source_tag='success_trace', verification_tier='success_trace',
                              ground_truth_used=None, results=()):
    """Write independent passing-rollout lessons directly into the progressive tree without touching SKILL.md."""
    from rsi.skills.directory import directory_schema
    if not isinstance(raw_proposal, dict):
        _note_success_tree(folder, {'detail': 'success_no_lesson'})
        return {'accepted': False, 'detail': 'success_no_lesson'}
    schema = directory_schema(config)
    added, current = _document_additions(skill, raw_proposal.get('changes'), schema)
    rollouts = _rollout_ids(raw_proposal.get('evidence_rollouts'), success_ids)
    records_path = Path(folder) / 'trace2skill' / 'editor-records.json'
    records = read_json(records_path) if records_path.is_file() else raw_proposal.get('editor_records')
    lessons = []
    consolidate_usage = None
    if added:
        # Legacy editors may emit several Markdown additions in a single task.
        lessons = list(_bullet_lessons_from_added(added, current))
        if not lessons:
            # Legacy editor evidence was attributed at the proposal level.
            lessons = [dict(item, evidence_rollouts=rollouts) for item in _all_success_items(records)]
        if not lessons:
            item = _lesson_from_added(added, current)
            if item:
                lessons = [dict(item, title='Success trace lesson', type='success_memory')]
    else:
        lessons, consolidate_usage = _consolidate_success_items(
            task, _all_success_items(records), config, model_factory, synth_h0=_load_synth_h0(folder))
    result = _publish_lessons(task, lessons, config, folder, output, base_tree_path, accepted_leaves,
                              rollouts, source_tag, verification_tier, ground_truth_used,
                              model_factory=model_factory, records=records, results=results)
    receipt = {'detail': result.get('decision') or result.get('detail'),
               'editor_skipped': raw_proposal.get('completion') == 'analysis_only',
               'outcomes': result.pop('outcomes'), 'evidence_rollouts': result.get('evidence_rollouts', [])}
    if result['accepted']:
        receipt.update(version=result['version'], leaf_id=result['leaf']['leaf_id'],
                       leaves=result['leaves'], facet=result['leaf']['facet'])
    if consolidate_usage:
        receipt['consolidation_usage'] = consolidate_usage
    _note_success_tree(folder, receipt)
    return result


def _publish_lessons(task, lessons, config, folder, output, base_tree_path, accepted_leaves,
                     rollouts, source_tag, verification_tier, ground_truth_used, *,
                     model_factory=None, records=(), results=()):
    from rsi.skills.progressive_tree import validate_tree
    tree = load_tree(base_tree_path)
    outcomes, written = [], {}
    accepted = dict(accepted_leaves or {})
    for index, item in enumerate(lessons):
        support = item.get('evidence_rollouts') or [item.get('rollout')]
        ids = [rid for rid in rollouts if rid in support] if isinstance(support, list) else []
        try:
            outcome = _stage_lesson(task, item, tree, accepted, ids or rollouts, config, folder,
                                    source_tag, verification_tier, ground_truth_used,
                                    model_factory, records, results, index)
        except (ValueError, TypeError, AttributeError) as exc:
            outcome = {'detail': 'success_materialize_rejected', 'error': str(exc)}
        adopted = outcome.pop('adopted', None)
        outcomes.append(outcome)
        if adopted:
            document = adopted['document']
            tree = validate_tree(document)
            accepted = adopted['accepted_leaves']
            written[adopted['leaf_id']] = outcome['leaf']
    if not written:
        return {'accepted': False, 'outcomes': outcomes,
                'detail': outcomes[-1]['detail'] if outcomes else 'success_no_lesson'}
    stored = commit_tree(output, document, accepted, config=config)
    leaves = list(written.values())
    return {'accepted': True, 'outcomes': outcomes, 'leaves': leaves, 'leaf': leaves[0],
            'mechanism_id': leaves[0]['mechanism_id'],
            'decision': 'success_leaf_merged' if all(l.get('revised') for l in leaves) else 'success_leaf_accepted',
            'version': stored['version'], 'accepted_leaves': accepted,
            'evidence_rollouts': sorted({rid for l in leaves for rid in l['evidence_rollouts']})}


def _stage_lesson(task, item, tree, accepted_leaves, rollouts, config, folder, source_tag,
                  verification_tier, ground_truth_used, model_factory, records, results, index):
    allow_visible_tests = ground_truth_used is False
    mechanism = _mechanism_from_success_lesson(task, item, allow_visible_test_names=allow_visible_tests)
    if mechanism is None:
        return {'detail': 'success_invalid_lesson'}
    initial_mechanism = mechanism
    refinement_enabled = config.get('progressive_tree', {}).get('self_refine', {}).get('enabled')
    revise_leaf_id = None
    if refinement_enabled:
        evidence = {'task_prompt': str(task.get('prompt') or '')[:2000]}
        for number, lesson in enumerate(_all_success_items(records)):
            if lesson['rollout'] is None or lesson['rollout'] in rollouts:
                evidence[f'success_lesson_{number}'] = json.dumps(lesson, ensure_ascii=False)[:1400]
        for result in results:
            if result.get('rollout') in rollouts:
                evidence[f'passing_patch_{result["rollout"]}'] = str(result.get('artifact') or '')[:4000]
        failure_path = Path(folder) / 'expansion' / 'mechanism.json'
        if not failure_path.is_file():
            failure_path = Path(folder) / 'trace2skill-failure' / 'mechanism.json'
        sibling = None
        if failure_path.is_file():
            failed_candidate = read_json(failure_path)
            sibling = {key: str(failed_candidate.get(key) or '')[:500]
                       for key in ('trigger_conditions', 'invariant_behavior', 'check')}
        mechanism = refine_candidate(
            mechanism, tree=tree, config=config, evidence=evidence, model_factory=model_factory,
            receipt_path=Path(folder) / 'skill-self-refine' / (f'success-{index}.json' if index else 'success.json'),
            sibling_candidate=sibling,
            accepted_leaves=accepted_leaves, verification_tier=verification_tier,
        )
        if mechanism is None:
            return {'accepted': False, 'detail': 'self_refine_skipped'}
        if isinstance(mechanism, LeafMerge):
            revise_leaf_id, mechanism = mechanism.leaf_id, mechanism.mechanism
    if not refinement_enabled and candidate_leaf_id(mechanism.mechanism_id) in tree.nodes:
        return {'detail': 'success_already_materialized'}
    facet = normalize_facet(item.get('facet')) or 'other'
    secondary_facet = normalize_facet(item.get('secondary_facet'))
    provenance = {
        'source': source_tag,
        'verification_tier': verification_tier,
        'source_task_id': str(task.get('id') or ''),
        'evidence_rollouts': rollouts,
        'facet': facet,
    }
    if ground_truth_used is not None:
        provenance['ground_truth_used'] = bool(ground_truth_used)
    if secondary_facet and secondary_facet != facet:
        provenance['secondary_facet'] = secondary_facet
    description = item.get('description') or ''
    content = item.get('content') or ''
    if mechanism is not initial_mechanism:
        description, content = mechanism.trigger_conditions, mechanism.invariant_behavior
    cue = _safe_trigger_cue(description, content,
                            mechanism.invariant_behavior, mechanism.candidate_skill_bullet,
                            strip_test_names=not allow_visible_tests)
    if cue:
        provenance['trigger_cue'] = cue
    calibration = {'provisional': True, 'cross_path_verified': False}
    adopted = materialize_open_leaf(
        tree, tree.root, mechanism, accepted_leaves,
        title=_plain_sentence(item.get('title') or '', 120, strip_test_names=not allow_visible_tests).strip(' :*') or 'Success trace lesson',
        summary=_plain_sentence(description or content, 360, strip_test_names=not allow_visible_tests),
        provenance=provenance, calibration=calibration,
        revise_leaf_id=revise_leaf_id,
    )
    if adopted is None:
        return {'detail': 'success_already_materialized'}
    leaf = {'leaf_id': adopted['leaf_id'], 'version': adopted['version'], 'facet': facet,
            'mechanism_id': mechanism.mechanism_id, 'evidence_rollouts': rollouts,
            'session': 'zero-gt-proxy-contrast' if verification_tier == 'proxy_contrast' else 'success-trace',
            'written': True}
    if revise_leaf_id:
        leaf['revised'] = True
    return {'detail': 'merged' if revise_leaf_id else 'added', 'adopted': adopted, 'leaf': leaf}


def _rollout_from_record(record):
    source_file = str(record.get('source_file') or '')
    match = re.search(r'rollout-(\d+)', source_file)
    if match:
        return int(match.group(1))
    inst = str(record.get('instance_id') or '')
    match = re.search(r'rollout-(\d+)', inst)
    if match:
        return int(match.group(1))
    return None


def _format_record_items(items):
    lines = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get('title') or '').strip()
        content = str(item.get('content') or '').strip()
        kind = str(item.get('type') or 'lesson').strip()
        if title and content:
            lines.append(f'- [{kind}] **{title}:** {content}')
    return '\n'.join(lines)


def _run_trace2skill_failure_analysis(task, results, skill, config, folder, *,
                                      model_factory, supervision, prepared_evidence,
                                      evolve, failure_ids):
    """Run Trace2Skill failure analysis first (analysis-only when supported) and return PASS-gated evidence."""
    from rsi.skills.directory import directory_schema
    selected = _select_failure_rollouts(failure_ids, results, max_rollouts=_max_failure_rollouts(config))
    target = Path(folder) / 'trace2skill-failure'
    target.mkdir(parents=True, exist_ok=True)
    receipt = {
        'selected_rollouts': selected,
        'passed': False,
        'pass_count': 0,
        'pass_rollouts': [],
        'detail': 'no_pass_evidence',
    }
    if not selected:
        write_json(target / 'preanalysis.json', receipt)
        return {**receipt, 'pass_records': [], 'reports': {}, 'diagnostic_patches': {}, 'pass_item': None}
    kwargs = {'skip_editor': True} if _accepts_kwarg(evolve, 'skip_editor') else {}
    try:
        proposal = evolve(
            task, results, skill, config, model_factory, folder=target, supervision=supervision,
            prepared_evidence=prepared_evidence, analyze_rollouts=selected, **kwargs,
        )
    except SkillProposalRejected as exc:
        receipt['detail'] = f'preanalysis_rejected:{exc}'
        write_json(target / 'preanalysis.json', receipt)
        return {**receipt, 'pass_records': [], 'reports': {}, 'diagnostic_patches': {}, 'pass_item': None}

    t2s_dir = target / 'trace2skill'
    summary_path = t2s_dir / 'failure-filter-summary.json'
    if summary_path.is_file() and _pass_count_is_zero(read_json(summary_path)):
        receipt['detail'] = 'zero_pass_reports'
        write_json(target / 'preanalysis.json', receipt)
        return {**receipt, 'pass_records': [], 'reports': {}, 'diagnostic_patches': {}, 'pass_item': None}

    records_path = t2s_dir / 'editor-records.json'
    raw_records = None
    if records_path.is_file():
        raw_records = read_json(records_path)
    elif isinstance(proposal, dict) and isinstance(proposal.get('editor_records'), list):
        raw_records = proposal.get('editor_records')

    pass_records = []
    reports = {}
    diagnostic_patches = {}
    pass_rollouts = []
    if isinstance(raw_records, list):
        for record in raw_records:
            if not isinstance(record, dict):
                continue
            if record.get('record_source') not in ('error', None):
                continue
            items = [item for item in (record.get('items') or [])
                     if isinstance(item, dict) and item.get('title') and item.get('content')]
            if not items:
                continue
            pass_records.append(record)
            rid = _rollout_from_record(record)
            if rid is not None and rid not in pass_rollouts:
                pass_rollouts.append(rid)
            src = Path(str(record.get('source_file') or '')) if record.get('source_file') else None
            report_text = ''
            if src is not None and src.is_file():
                report_text = src.read_text(encoding='utf-8', errors='replace')[:8000]
                patch_path = src.parent / 'diagnostic-final.patch'
                if patch_path.is_file():
                    patch_text = patch_path.read_text(encoding='utf-8', errors='replace')
                    if patch_text.strip() and rid is not None:
                        diagnostic_patches[rid] = patch_text[:12000]
            if not report_text:
                report_text = _format_record_items(items)
            if rid is not None and report_text:
                reports[rid] = report_text

    if not pass_records and not records_path.is_file() and isinstance(proposal, dict):
        # Support lightweight test stubs that return proposal changes without writing editor-records.json.
        schema = directory_schema(config)
        added, current = _document_additions(skill, proposal.get('changes'), schema)
        fallback_item = _lesson_from_added(added, current) if added else None
        ev_rollouts = _rollout_ids(proposal.get('evidence_rollouts'), [])
        if fallback_item is not None and ev_rollouts:
            rid = ev_rollouts[0]
            pass_rollouts = list(ev_rollouts)
            pass_records = [{'record_source': 'error', 'instance_id': f"{task.get('id')}:rollout-{rid}",
                             'items': [fallback_item]}]
            reports[rid] = _format_record_items([fallback_item])

    if not pass_rollouts and pass_records:
        ev_rollouts = _rollout_ids(proposal.get('evidence_rollouts') if isinstance(proposal, dict) else None, selected)
        pass_rollouts = list(ev_rollouts[:1])

    pass_item = _pass_item(pass_records)
    passed = bool(pass_records and pass_item is not None)
    receipt.update(
        passed=passed,
        pass_count=len(pass_records),
        pass_rollouts=pass_rollouts,
        detail='pass_reports_ready' if passed else 'zero_pass_reports',
    )
    write_json(target / 'preanalysis.json', receipt)
    return {
        **receipt,
        'pass_records': pass_records,
        'reports': reports,
        'diagnostic_patches': diagnostic_patches,
        'pass_item': pass_item,
    }


def _attach_same_task_passing_patch(evidence, results, scores):
    """Supply a same-task formally-passing rollout patch as contrastive fix F without affecting mount selection."""
    if not isinstance(evidence, dict) or (evidence.get('passing_patch') or '').strip():
        return evidence
    by_rollout = {int(r['rollout']): r for r in (results or []) if 'rollout' in r}
    for rid, score in sorted((scores or {}).items()):
        if score.get('graded', True) is False or score.get('success') is not True:
            continue
        patch = str(by_rollout.get(int(rid), {}).get('artifact') or '')
        if not patch.strip():
            continue
        evidence['passing_patch'] = patch[:12000]
        if evidence.get('passed_rollout') is None:
            evidence['passed_rollout'] = int(rid)
        changed = sorted(set((evidence.get('changed_files') or []) + _diff_source_files(patch)))
        evidence['changed_files'] = changed
        break
    return evidence


def _enrich_evidence_with_pass(task, failure_results, filtered_scores, folder, tree, preanalysis):
    """Build failure evidence grounded in Trace2Skill's verified PASS report(s) and diagnostic patch."""
    pass_rollouts = [rid for rid in (preanalysis.get('pass_rollouts') or []) if rid in filtered_scores]
    by_rollout = {int(item['rollout']): item for item in (failure_results or []) if 'rollout' in item}
    if pass_rollouts:
        chosen = next((rid for rid in pass_rollouts if (by_rollout.get(rid, {}).get('artifact') or '').strip()),
                      pass_rollouts[0])
    else:
        chosen = _preferred_failure_rollout(tree, failure_results, filtered_scores)
    evidence_scores = {chosen: filtered_scores[chosen]} if chosen in filtered_scores else filtered_scores
    evidence = extract_failure_evidence(
        task, failure_results, evidence_scores, folder, include_analysis_report=False,
    )
    if evidence is None:
        return None
    reports = preanalysis.get('reports') or {}
    primary_report = reports.get(chosen) or next(iter(reports.values()), '')
    extra_sections = []
    for record in preanalysis.get('pass_records') or []:
        rid = _rollout_from_record(record)
        if rid == chosen:
            continue
        formatted = _format_record_items(record.get('items'))
        if formatted:
            extra_sections.append(f'Rollout {rid}:\n{formatted}')
    combined = (primary_report or '').strip()[:6000]
    if extra_sections:
        extra_text = '\n\n### Additional verified PASS rollout lessons\n' + '\n\n'.join(extra_sections)
        combined = (combined + extra_text)[:8000]
    if not combined:
        combined = _format_record_items([preanalysis.get('pass_item')])[:8000]
    evidence['analysis_report'] = combined
    patches = preanalysis.get('diagnostic_patches') or {}
    diag_patch = patches.get(chosen) or next(iter(patches.values()), '')
    if diag_patch and not (evidence.get('passing_patch') or '').strip():
        evidence['passing_patch'] = diag_patch[:12000]
    all_diag_files = []
    for p_text in patches.values():
        all_diag_files.extend(_diff_source_files(p_text))
    if all_diag_files:
        evidence['changed_files'] = sorted(set((evidence.get('changed_files') or []) + all_diag_files))
    evidence['verified_pass_rollouts'] = list(preanalysis.get('pass_rollouts') or [])
    evidence['cross_rollout_summary'] = summarize_cross_rollout_failures(
        failure_results, filtered_scores, folder,
        pass_records=preanalysis.get('pass_records'),
        diagnostic_patches=patches,
    )
    return evidence


SYNTH_TRACK_SYSTEM_PROMPT = """You analyze the independent 5th-route (cross-route synthesizer) track after formal grading.
You are given:
- The unsupervised working hypothesis H0 that was synthesized from rollout-0..3 before rollout-4 ran.
- Rollout-4's actual patch, execution status, and formal test grade (`passed` = true or false, plus failed test details if false).

Produce a concise, general Track-2 engineering takeaway that will be merged with Track-1 (peer rollout-0..3 failure analysis) into ONE skill leaf.

RULES:
1. If rollout-4 formally PASSED (`outcome = "h0_verified"`): identify which parts of H0 were confirmed by the passing patch, why rollout-4 succeeded where peers failed, and the general invariant/check worth keeping.
2. If rollout-4 formally FAILED (`outcome = "h0_refuted"`): identify which assumption in H0 was falsified by formal tests, what boundary condition or check was missed, and the anti-pattern to avoid.
3. NEVER mention specific test names (`test_...`), file paths, line numbers, or analyzer-only tools.
4. Return ONLY a valid JSON object with keys:
   `h0_accuracy` ("confirmed" | "partial" | "refuted"),
   `what_worked_or_failed`,
   `key_mechanism_lesson`,
   `invariant_to_keep`,
   `anti_pattern_to_avoid`,
   `missing_boundary`.
"""


def _load_synth_h0(folder):
    path = Path(folder) / 'synth-h0.json'
    if not path.is_file():
        return None
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get('status') != 'ok':
        return None
    if isinstance(data.get('h0'), dict) or isinstance(data.get('per_route_critiques'), list):
        return data
    return None


def _find_synth_rollout(results, synth_h0=None):
    for item in results or []:
        if (item.get('progressive_tree') or {}).get('role') == 'cross_route_synthesizer':
            rid = item.get('rollout')
            if isinstance(rid, int):
                return rid
    if isinstance(synth_h0, dict):
        peers = set(int(x) for x in (synth_h0.get('peer_rollouts') or []) if isinstance(x, int))
        others = [int(item['rollout']) for item in (results or [])
                  if isinstance(item.get('rollout'), int) and int(item['rollout']) not in peers]
        if len(others) == 1:
            return others[0]
    return None


def _build_synth_track_report(task, results, scores, folder, synth_rollout, synth_h0, model_call):
    """Track 2: evaluate H0 against rollout-4's formal outcome into a mergeable skill perspective."""
    from rsi.expansion.mechanism import _report_failed_tests, _rollout_failure_tail

    by_rollout = {int(r['rollout']): r for r in (results or []) if 'rollout' in r}
    r4 = by_rollout.get(int(synth_rollout)) or {}
    r4_score = (scores or {}).get(int(synth_rollout)) or {}
    r4_passed = r4_score.get('graded', True) is not False and r4_score.get('success') is True
    outcome = 'h0_verified' if r4_passed else 'h0_refuted'
    patch = str(r4.get('artifact') or '')
    f2p_fail, p2p_fail = _report_failed_tests(r4_score)
    fail_tail = '' if r4_passed else _rollout_failure_tail(r4_score, r4, folder)
    h0 = synth_h0.get('h0') or {}
    mech_h0 = h0.get('working_mechanism_h0') or {}

    fallback = {
        'outcome': outcome,
        'mode': 'fallback',
        'synth_rollout': int(synth_rollout),
        'r4_passed': r4_passed,
        'r4_status': r4.get('status'),
        'h0_title': str(h0.get('hypothesis_title') or ''),
        'h0_accuracy': 'confirmed' if r4_passed else 'refuted',
        'what_worked_or_failed': (
            f"Rollout-{synth_rollout} passed formal tests following H0 ({h0.get('hypothesis_title') or 'hypothesis'})."
            if r4_passed else
            f"Rollout-{synth_rollout} failed formal tests (f2p_failures={len(f2p_fail)}, p2p_failures={len(p2p_fail)}) despite H0."
        ),
        'key_mechanism_lesson': str(
            mech_h0.get('invariant_behavior') or h0.get('suspected_root_cause') or ''
        )[:400],
        'invariant_to_keep': str(mech_h0.get('invariant_behavior') or mech_h0.get('guardrails') or '')[:320],
        'anti_pattern_to_avoid': (
            '; '.join(h0.get('peer_pitfalls') or [])[:320]
            if r4_passed else
            f"Relying on unverified H0 assumptions without checking failing assertions: {fail_tail[:240]}"
        ),
        'missing_boundary': '' if r4_passed else str(fail_tail[:300]),
        'r4_patch_files': _diff_source_files(patch),
    }

    payload = {
        'task_id': str(task.get('id') or ''),
        'outcome': outcome,
        'r4_passed': r4_passed,
        'r4_status': r4.get('status'),
        'h0': h0,
        'r4_patch_excerpt': patch[:6000],
        'r4_failed_f2p_count': len(f2p_fail),
        'r4_failed_p2p_count': len(p2p_fail),
        'r4_failure_output_tail': fail_tail[:1200],
    }
    report = dict(fallback)
    if model_call is not None:
        try:
            raw = model_call(SYNTH_TRACK_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False, indent=2))
            obj = parse_json_reply(raw)
            lesson = str(obj.get('key_mechanism_lesson') or '').strip()
            worked = str(obj.get('what_worked_or_failed') or '').strip()
            if lesson and worked:
                acc = str(obj.get('h0_accuracy') or '').strip().lower()
                if acc not in ('confirmed', 'partial', 'refuted'):
                    acc = 'confirmed' if r4_passed else 'refuted'
                report.update({
                    'mode': 'llm',
                    'h0_accuracy': acc,
                    'what_worked_or_failed': worked[:420],
                    'key_mechanism_lesson': lesson[:480],
                    'invariant_to_keep': str(obj.get('invariant_to_keep') or fallback['invariant_to_keep']).strip()[:360],
                    'anti_pattern_to_avoid': str(obj.get('anti_pattern_to_avoid') or fallback['anti_pattern_to_avoid']).strip()[:360],
                    'missing_boundary': str(obj.get('missing_boundary') or '').strip()[:360],
                })
        except Exception as exc:  # noqa: BLE001
            report['llm_error'] = f'{type(exc).__name__}: {exc}'
    write_json(Path(folder) / 'expansion' / 'synth-track.json', report)
    return report


def learn_failure_trace2skill_first(task, results, scores, skill, config, folder, output, *,
                                    model_factory, backend_factory, supervision, prepared_evidence,
                                    evolve, tree_path, accepted_leaves, prediction_context=None):
    """Run Trace2Skill failure analysis first to ground M0, then cross-path verify and refine.

    When Phase-1.5 H0 synthesis was used on rollout-4 (`synth-h0.json` present), splits
    post-grading learning into two tracks and merges them into ONE unified M0 leaf:
    - Track 1 (rollout-0..3): Trace2Skill failure analysis on peer failures only.
    - Track 2 (rollout-4 + H0): Independent H0_verified / H0_refuted track report.
    - Merge: Single `induce_mechanism` call fusing Track 1 + Track 2 into one M0.
    """
    folder = Path(folder)
    exp = folder / 'expansion'
    exp.mkdir(parents=True, exist_ok=True)
    failure_ids = _failure_ids(scores)
    if not failure_ids:
        out = {'accepted': False, 'decision': 'no_failure_evidence', 'fallback': 'none',
               'accepted_leaves': dict(accepted_leaves or {}), 'declares_skill_effective': False,
               'skill_written': False}
        write_json(exp / 'expansion.json', out)
        return out

    synth_h0 = _load_synth_h0(folder)
    synth_rollout = _find_synth_rollout(results, synth_h0) if synth_h0 is not None else None
    dual_track = (
        synth_h0 is not None
        and synth_rollout is not None
        and synth_rollout in scores
        and scores[synth_rollout].get('graded', True) is not False
    )

    if dual_track:
        peer_failure_ids = [rid for rid in failure_ids if rid != synth_rollout]
        track1_failure_ids = peer_failure_ids
        r4_passed = scores[synth_rollout].get('success') is True
    else:
        peer_failure_ids = list(failure_ids)
        track1_failure_ids = list(failure_ids)
        r4_passed = False

    if track1_failure_ids:
        preanalysis = _run_trace2skill_failure_analysis(
            task, results, skill, config, folder,
            model_factory=model_factory, supervision=supervision,
            prepared_evidence=prepared_evidence, evolve=evolve, failure_ids=track1_failure_ids,
        )
    else:
        preanalysis = {
            'status': 'skipped', 'passed': False, 'pass_count': 0,
            'pass_rollouts': [], 'selected_rollouts': [], 'pass_records': [],
            'reports': {}, 'diagnostic_patches': {}, 'pass_item': None,
            'detail': 'no_peer_failures',
        }

    preanalysis_pass = bool(preanalysis.get('passed'))
    pass_rollouts = list(preanalysis.get('pass_rollouts') or [])
    if dual_track and r4_passed and synth_rollout not in pass_rollouts:
        pass_rollouts.append(synth_rollout)
    origin_pass = preanalysis_pass or (dual_track and r4_passed)

    evidence_ids = track1_failure_ids if track1_failure_ids else list(failure_ids)
    failure_results = [result for result in results if result.get('rollout') in set(evidence_ids)]
    filtered = {key: value for key, value in scores.items() if key in set(evidence_ids)}
    tree = load_tree(tree_path)

    if preanalysis_pass:
        evidence = _enrich_evidence_with_pass(task, failure_results, filtered, folder, tree, preanalysis)
    else:
        chosen = _preferred_failure_rollout(tree, failure_results, filtered)
        evidence_scores = {chosen: filtered[chosen]} if chosen in filtered else filtered
        evidence = extract_failure_evidence(
            task, failure_results, evidence_scores, folder, include_analysis_report=False,
        )
        if evidence is not None and len(failure_results) >= 2:
            evidence['cross_rollout_summary'] = summarize_cross_rollout_failures(
                failure_results, filtered, folder,
            )
    if evidence is None:
        out = {'accepted': False, 'decision': 'no_failure_evidence', 'fallback': 'none',
               'origin_pass': origin_pass, 'accepted_leaves': dict(accepted_leaves or {}),
               'declares_skill_effective': False, 'skill_written': False}
        write_json(exp / 'expansion.json', out)
        return out

    model_call, usage = _make_model_caller(config, model_factory=model_factory)
    synth_track = None
    if dual_track:
        synth_track = _build_synth_track_report(
            task, results, scores, folder, synth_rollout, synth_h0, model_call,
        )
        evidence['synth_track'] = synth_track
        evidence['dual_track_mode'] = True
        if r4_passed:
            by_rollout = {int(r['rollout']): r for r in (results or []) if 'rollout' in r}
            r4_patch = str(by_rollout.get(int(synth_rollout), {}).get('artifact') or '')
            if r4_patch.strip() and not (evidence.get('passing_patch') or '').strip():
                evidence['passing_patch'] = r4_patch[:12000]
                evidence['passed_rollout'] = int(synth_rollout)
                evidence['changed_files'] = sorted(set((evidence.get('changed_files') or []) + _diff_source_files(r4_patch)))
    _attach_same_task_passing_patch(evidence, results, scores)

    dual_track_meta = (
        {
            'enabled': True,
            'synth_rollout': synth_rollout,
            'peer_failure_rollouts': peer_failure_ids,
            'r4_passed': r4_passed,
            'synth_track_outcome': synth_track.get('outcome') if synth_track else None,
            'synth_track_mode': synth_track.get('mode') if synth_track else None,
        }
        if dual_track else None
    )

    try:
        mechanism = induce_mechanism(evidence, model_call)
    except Exception as exc:  # noqa: BLE001
        if preanalysis_pass and preanalysis.get('pass_item') is not None:
            mechanism = _mechanism_from_lesson(task, preanalysis['pass_item'])
            if mechanism is None:
                out = {'accepted': False, 'decision': 'induce_failed', 'fallback': 'none',
                       'origin_pass': origin_pass, 'error': str(exc), 'usage': usage,
                       'accepted_leaves': dict(accepted_leaves or {}),
                       'declares_skill_effective': False, 'skill_written': False}
                if dual_track_meta is not None:
                    out['dual_track'] = dual_track_meta
                write_json(exp / 'expansion.json', out)
                return out
        else:
            out = {'accepted': False, 'decision': 'induce_failed', 'fallback': 'none',
                   'origin_pass': origin_pass, 'error': str(exc), 'usage': usage,
                   'accepted_leaves': dict(accepted_leaves or {}),
                   'declares_skill_effective': False, 'skill_written': False}
            if dual_track_meta is not None:
                out['dual_track'] = dual_track_meta
            write_json(exp / 'expansion.json', out)
            return out

    tree = load_tree(tree_path)
    mechanism, skipped = _prepare_failure_mechanism(
        mechanism, tree, evidence, config, folder, model_factory, accepted_leaves, usage,
        output=output, origin_pass_rollouts=preanalysis['pass_rollouts'] if preanalysis_pass else (),
    )
    if skipped is not None:
        return skipped
    prediction_context = _candidate_expansion_context(config, folder, prediction_context)
    grounded = grounded_mount(tree, failure_results, evidence.get('failed_rollout'))
    source_mount = _source_mount(grounded)
    slot_occupied = (
        grounded.get('mount') is not None
        and grounded.get('previous_child') in (accepted_leaves or {})
        and grounded.get('previous_child') != candidate_leaf_id(mechanism.mechanism_id)
    )
    use_open_root = _open_root_enabled(config) and (
        slot_occupied
        or (grounded.get('mount') is None
            and grounded.get('reason') in ('source_rollout_has_no_classifiable_observation',
                                           'only_infra_probes_observed'))
    )
    if use_open_root:
        out = _finish_open_root(
            task, mechanism, tree, skill, config, folder, output,
            model_call=model_call, model_factory=model_factory, backend_factory=backend_factory,
            tree_path=tree_path, accepted_leaves=accepted_leaves, usage=usage,
            source_mount=source_mount, prediction_context=prediction_context,
            origin_pass=origin_pass, origin_pass_rollouts=pass_rollouts,
            allow_m0_fallback=origin_pass, allow_direct_m1=origin_pass,
            enable_open_root_revision=True,
        )
        out['preanalysis'] = {
            'passed': preanalysis_pass,
            'pass_count': preanalysis.get('pass_count', 0),
            'pass_rollouts': pass_rollouts,
            'selected_rollouts': preanalysis.get('selected_rollouts') or [],
        }
        if dual_track_meta is not None:
            out['dual_track'] = dual_track_meta
        write_json(exp / 'expansion.json', out)
        return out

    if grounded.get('mount') is None:
        if origin_pass:
            try:
                committed = _commit_open_leaf(
                    task, mechanism, tree, config, output, accepted_leaves,
                    source='dual_track_h0_merge' if dual_track else 'trace2skill_pass',
                    verification_tier='origin_pass_fallback',
                    provisional=True, cross_path_verified=False,
                    extra_provenance={'fallback_trigger': 'mount_deferred',
                                      'evidence_rollouts': pass_rollouts},
                )
            except ValueError as exc:
                out = _open_root_result(
                    task, mechanism, accepted=False, decision='verification_rejected', usage=usage,
                    source_mount=source_mount, reason=str(exc), accepted_leaves=accepted_leaves,
                )
            else:
                if committed is None:
                    out = _open_root_result(
                        task, mechanism, accepted=False, decision='already_present', usage=usage,
                        source_mount=source_mount, accepted_leaves=accepted_leaves,
                    )
                else:
                    out = _open_root_result(
                        task, mechanism, accepted=True, decision='trace2skill_m0_leaf_accepted',
                        usage=usage, source_mount=source_mount, version=committed['version'],
                        accepted_leaves=committed['accepted_leaves'], leaf_written=True,
                        session='trace2skill-m0-direct',
                    )
                    out['fallback'] = 'trace2skill_m0_direct'
                    out['fallback_trigger'] = 'mount_deferred'
            out['origin_pass'] = True
            out['preanalysis'] = {
                'passed': preanalysis_pass, 'pass_count': preanalysis.get('pass_count', 0),
                'pass_rollouts': pass_rollouts,
                'selected_rollouts': preanalysis.get('selected_rollouts') or [],
            }
            if dual_track_meta is not None:
                out['dual_track'] = dual_track_meta
            write_json(exp / 'expansion.json', out)
            return out
        out = {'accepted': False, 'decision': 'mount_deferred', 'fallback': 'none',
               'origin_pass': False, 'mechanism_id': mechanism.mechanism_id, 'usage': usage,
               'source_mount': source_mount, 'accepted_leaves': dict(accepted_leaves or {}),
               'declares_skill_effective': False, 'skill_written': False,
               'pending_entry': _pending_entry(mechanism, task.get('id'), 'mount_deferred'),
               'preanalysis': {'passed': False, 'pass_count': 0, 'pass_rollouts': [],
                               'selected_rollouts': preanalysis.get('selected_rollouts') or []}}
        if dual_track_meta is not None:
            out['dual_track'] = dual_track_meta
        if mechanism.facet:
            out['facet'] = mechanism.facet
        if mechanism.secondary_facet:
            out['secondary_facet'] = mechanism.secondary_facet
        write_json(exp / 'deferred-mount.json', source_mount)
        write_json(exp / 'expansion.json', out)
        return out

    # Non-open-root check-mount tree: reuse _finish_open_root semantics if open_root_enabled,
    # otherwise fall back cleanly to open-root with PASS-grounded M0/M1 handling.
    out = _finish_open_root(
        task, mechanism, tree, skill, config, folder, output,
        model_call=model_call, model_factory=model_factory, backend_factory=backend_factory,
        tree_path=tree_path, accepted_leaves=accepted_leaves, usage=usage,
        source_mount=source_mount, prediction_context=prediction_context,
        origin_pass=origin_pass, origin_pass_rollouts=pass_rollouts,
        allow_m0_fallback=origin_pass, allow_direct_m1=origin_pass,
        enable_open_root_revision=True,
    )
    out['preanalysis'] = {
        'passed': preanalysis_pass,
        'pass_count': preanalysis.get('pass_count', 0),
        'pass_rollouts': pass_rollouts,
        'selected_rollouts': preanalysis.get('selected_rollouts') or [],
    }
    if dual_track_meta is not None:
        out['dual_track'] = dual_track_meta
    write_json(exp / 'expansion.json', out)
    return out


def learn_failure_from_origin_pass(task, results, skill, config, folder, output, *,
                                   model_factory, supervision, prepared_evidence,
                                   evolve, failure_ids, tree_path, accepted_leaves):
    """Review each independent memory item from verified diagnostics."""
    analysis = _run_trace2skill_failure_analysis(
        task, results, skill, config, folder, model_factory=model_factory, supervision=supervision,
        prepared_evidence=prepared_evidence, evolve=evolve, failure_ids=failure_ids,
    )
    result = {'accepted': False, 'decision': 'no_origin_pass_lesson', 'fallback': 'none',
              'accepted_leaves': dict(accepted_leaves or {})}
    if not analysis['passed']:
        return result
    folder = Path(folder)
    leaves = {}
    seen = set()
    for record in analysis['pass_records']:
        rid = _rollout_from_record(record)
        valid = [x for x in record['items'] if isinstance(x, dict) and x.get('content') and x.get('title')]
        items = [x for x in valid if x.get('type') == 'failure_memory']
        if not items:
            items = [x for x in valid if x.get('type') in ('failure_cause', None)]
        for item in items:
            mechanism = _mechanism_from_lesson(task, item)
            if not mechanism or mechanism.mechanism_id in seen:
                continue
            index = len(seen)
            seen.add(mechanism.mechanism_id)
            branch = _publish_diagnostic(task, item, mechanism, analysis, config, folder, output,
                                         model_factory, tree_path, result['accepted_leaves'], index, rid)
            if branch['accepted']:
                leaves[branch['leaf']['leaf_id']] = branch['leaf']
                result = branch
                tree_path = Path(output) / 'trees/versions' / (branch['version'] + '.yaml')
            elif not leaves:
                result = branch
    if leaves:
        result['leaves'] = list(leaves.values())
        write_json(folder / 'trace2skill-failure' / 'origin-pass-tree.json', result)
    return result


def _publish_diagnostic(task, item, mechanism, analysis, config, folder, output,
                        model_factory, tree_path, accepted_leaves, index, rid):
    result = {'accepted': False, 'fallback': 'none', 'accepted_leaves': accepted_leaves}
    rollouts = [rid] if rid is not None else analysis['pass_rollouts']
    suffix = f'-{index}' if index else ''
    tree = load_tree(tree_path)
    evidence = {'task_prompt': str(task.get('prompt') or '')[:2000],
                'diagnostic_lesson': _format_record_items([item])[:2000]}
    for rollout in rollouts:
        evidence[f'diagnostic_patch_{rollout}'] = analysis['diagnostic_patches'].get(rollout, '')[:4000]
    folder = Path(folder)
    mechanism = refine_candidate(
        mechanism, tree=tree, config=config, evidence=evidence, model_factory=model_factory,
        receipt_path=folder / 'skill-self-refine' / f'failure{suffix}.json',
        accepted_leaves=accepted_leaves, verification_tier='origin_pass',
    )
    if mechanism is None:
        return {**result, 'decision': 'self_refine_skipped'}
    revise_leaf_id = None
    if isinstance(mechanism, LeafMerge):
        revise_leaf_id, mechanism = mechanism.leaf_id, mechanism.mechanism
    archive = folder / 'trace2skill-failure'
    write_json(archive / f'mechanism{suffix}.json', mechanism.to_dict())
    try:
        adopted = _commit_open_leaf(
            task, mechanism, tree, config, output, accepted_leaves,
            source='trace2skill_pass', verification_tier='origin_pass',
            provisional=True, cross_path_verified=False,
            extra_provenance={'origin_pass': True, 'evidence_rollouts': rollouts},
            revise_leaf_id=revise_leaf_id,
        )
    except ValueError as exc:
        return {**result, 'decision': 'origin_pass_materialize_rejected', 'reason': str(exc)}
    if adopted is None:
        return {**result, 'decision': 'already_present'}
    result.update(
        accepted=True, decision='origin_pass_leaf_merged' if revise_leaf_id else 'origin_pass_leaf_accepted',
        version=adopted['version'], accepted_leaves=adopted['accepted_leaves'],
        leaf={'leaf_id': adopted['leaf_id'], 'version': adopted['leaf_version'],
              'session': 'origin-pass', 'written': True},
    )
    if revise_leaf_id:
        result['leaf']['revised'] = True
    return result


def run_progressive_asymmetric(task, results, scores, skill, config, folder, output, *,
                               model_factory, backend_factory, supervision, prepared_evidence,
                               evolve, tree_path, accepted_leaves, pending_pool=None,
                               task_index=None, prediction_ledger=None):
    """One success proposal plus one failure-leaf decision. The caller commits both together."""
    from rsi.skills.progressive_tree import load_tree, prediction_options
    options = prediction_options(config)
    route_success = _success_to_tree_enabled(config)
    failure_pipeline = _failure_pipeline(config)
    ledger = None
    context = None
    uses_expansion = failure_pipeline != 'trace2skill_pass'
    if uses_expansion and options['enabled'] and type(task_index) is int:
        from rsi.expansion.prediction import (
            judge_predictions, seal_predictions, sealed_context, task_repo,
        )
        ledger = prediction_ledger
        diversity_path = Path(folder) / 'exploration-diversity.json'
        diversity = read_json(diversity_path) if diversity_path.is_file() else None
        model_call, _usage = _make_model_caller(config, model_factory=model_factory)
        tree = load_tree(tree_path)
        ledger = judge_predictions(task, task_index, results, ledger)
        ledger = seal_predictions(
            task, task_index, tree, results, scores, diversity, ledger, options, model_call)
        context = sealed_context(ledger, task_repo(task)) or None
    success_ids = [rid for rid, score in sorted(scores.items())
                   if score.get('graded', True) is not False and score.get('success') is True]
    failure_ids = [rid for rid, score in sorted(scores.items())
                   if score.get('graded', True) is not False and score.get('success') is False]
    synth_h0_ready = (
        route_success
        and failure_pipeline == 'trace2skill_first'
        and bool(failure_ids)
        and _load_synth_h0(folder) is not None
        and _find_synth_rollout(results, _load_synth_h0(folder)) in scores
    )

    def _run_success_evolve():
        try:
            evolve_kwargs = {}
            if route_success and _accepts_kwarg(evolve, 'skip_editor'):
                evolve_kwargs['skip_editor'] = True
            return evolve(
                task, results, skill, config, model_factory, folder=folder, supervision=supervision,
                prepared_evidence=prepared_evidence, analyze_rollouts=success_ids, **evolve_kwargs,
            )
        except SkillProposalRejected as exc:
            return _empty_proposal(str(exc), 'rejected')

    proposal = _empty_proposal('No successful rollouts')
    ran_success_evolve = False
    if success_ids and not synth_h0_ready:
        proposal = _run_success_evolve()
        ran_success_evolve = True
    if failure_ids:
        if not uses_expansion:
            tree_result = learn_failure_from_origin_pass(
                task, results, skill, config, folder, output,
                model_factory=model_factory, supervision=supervision, prepared_evidence=prepared_evidence,
                evolve=evolve, failure_ids=failure_ids, tree_path=tree_path, accepted_leaves=accepted_leaves,
            )
        elif failure_pipeline == 'trace2skill_first':
            tree_result = learn_failure_trace2skill_first(
                task, results, scores, skill, config, folder, output,
                model_factory=model_factory, backend_factory=backend_factory,
                supervision=supervision, prepared_evidence=prepared_evidence,
                evolve=evolve, tree_path=tree_path, accepted_leaves=accepted_leaves,
                prediction_context=context,
            )
        else:
            tree_result = learn_failure_on_tree(
                task, results, scores, skill, config, folder, output,
                model_factory=model_factory, backend_factory=backend_factory,
                tree_path=tree_path, accepted_leaves=accepted_leaves,
                prediction_context=context,
            )
    else:
        tree_result = {'accepted': False, 'decision': 'no_failure_evidence', 'fallback': 'none',
                       'accepted_leaves': dict(accepted_leaves or {}), 'declares_skill_effective': False,
                       'skill_written': False}
        if ledger is not None and options.get('stress_test_all_pass'):
            from rsi.expansion.prediction import run_all_pass_stress
            from rsi.skills.progressive_tree import load_tree
            overlay, ledger = run_all_pass_stress(
                task, task_index, results, skill, config, folder, output, load_tree(tree_path), tree_path,
                ledger, model_call, model_factory, backend_factory, accepted_leaves,
            )
            if overlay is not None:
                tree_result = overlay
    tree_result['fallback'] = tree_result.get('fallback') or 'none'
    pool = _pool_with(pending_pool, None if tree_result.get('accepted') else tree_result.get('pending_entry'))
    if uses_expansion and not tree_result.get('accepted') and failure_ids:
        attempt = _retry_pending(
            task, results, scores, skill, config, folder, output, pool,
            model_factory=model_factory, backend_factory=backend_factory, tree_path=tree_path,
            accepted_leaves=tree_result.get('accepted_leaves') or accepted_leaves,
            prediction_context=context,
        )
        if attempt is not None:
            pool = attempt['pool']
            if attempt.get('accepted'):
                tree_result = dict(attempt)
                tree_result['fallback'] = 'none'
        if not tree_result.get('accepted'):
            trigger = None
            if failure_pipeline != 'trace2skill_first' and expansion_settings(config)['asymmetric'] == 'B':
                trigger = _fallback_trigger(tree_result)
            if trigger:
                produced = _origin_pass_fallback(
                    task, results, skill, config, folder, output, model_factory=model_factory,
                    supervision=supervision, prepared_evidence=prepared_evidence, evolve=evolve,
                    failure_ids=failure_ids, tree_path=tree_path,
                    accepted_leaves=tree_result.get('accepted_leaves') or accepted_leaves, trigger=trigger,
                    facet=tree_result.get('facet') or '',
                    secondary_facet=tree_result.get('secondary_facet') or '',
                )
                if produced.get('accepted'):
                    merged = dict(tree_result)
                    merged.update(produced)
                    merged.pop('reason', None)
                    merged.pop('pending_entry', None)
                    pool = _without_task_pending(pool, task.get('id'))
                    tree_result = merged
                else:
                    tree_result['fallback_detail'] = produced.get('detail')
    tree_result['pending_pool'] = pool
    merged_into_dual_track = (
        route_success
        and bool(success_ids)
        and bool((tree_result.get('dual_track') or {}).get('enabled'))
        and bool(tree_result.get('accepted'))
    )
    if merged_into_dual_track:
        tree_result['merged_success_rollouts'] = list(success_ids)
        proposal = _empty_proposal('Dual-track peer failures + synthesizer H0 merged into one progressive tree leaf')
        proposal['evidence_rollouts'] = list(success_ids)
    elif route_success and success_ids:
        if not ran_success_evolve:
            proposal = _run_success_evolve()
        current_tree_path = (
            Path(output) / 'trees' / 'versions' / f"{tree_result['version']}.yaml"
            if tree_result.get('accepted') and tree_result.get('version')
            else Path(tree_path)
        )
        current_leaves = tree_result.get('accepted_leaves') or accepted_leaves
        success_out = _materialize_success_leaf(
            task, skill, config, folder, output, raw_proposal=proposal,
            success_ids=success_ids, base_tree_path=current_tree_path,
            accepted_leaves=current_leaves, model_factory=model_factory, results=results,
        )
        if success_out.get('accepted'):
            tree_result['version'] = success_out['version']
            tree_result['accepted_leaves'] = success_out['accepted_leaves']
            tree_result['success_leaf'] = success_out['leaf']
            tree_result['leaves'] = list({leaf['leaf_id']: leaf for leaf in (
                *tree_result.get('leaves', []), *success_out['leaves'])}.values())
            if not tree_result.get('accepted'):
                prior = tree_result.get('decision')
                if prior and prior != 'no_failure_evidence':
                    tree_result['failure_decision'] = prior
                tree_result['accepted'] = True
                tree_result['decision'] = success_out['decision']
                tree_result['leaf'] = success_out['leaf']
                tree_result.pop('reason', None)
            proposal = _empty_proposal('Success experience routed to progressive tree')
            proposal['evidence_rollouts'] = success_out.get('evidence_rollouts') or list(success_ids)
        else:
            reason = proposal.get('reason') if isinstance(proposal, dict) else None
            proposal = _empty_proposal(reason or 'No success lesson written to progressive tree')
            proposal['evidence_rollouts'] = list(success_ids)
    return _with_ledger(proposal, tree_result, ledger)


_ZERO_GT_CONTRAST_PROMPT = """Extract repository-grounded lessons, each a separate software engineering skill leaf for ONLINE evolution
by contrasting high-confidence proxy-passing route(s) against proxy-failing route(s) on the SAME task.
You have NO hidden evaluation grades; rely ONLY on the visible patches, local repository test outputs,
and proxy judge reasoning.

Requirements:
- Because this skill tree evolves ONLINE within this repository across sequential milestones (and no hidden
  evaluation tests are visible here), BE SPECIFIC and thorough rather than overly abstract:
  * Name the exact repository files, classes, methods, parameters, sentinels/enums, and call chains involved.
  * Include concise code idioms, guard conditions, exception tuples, and exact API call patterns that
    separated passing routes from failing routes (e.g., `except (TemplateError, TypeError, ValueError):`
    or `if self.is_flag and not self.is_bool_flag:`).
  * Explain the architectural invariant, state transitions, and concrete edge cases.
  * Record concrete pitfalls / anti-patterns observed in failing routes so later milestones avoid them.
  * Record concrete local verification commands, visible test modules, and visible repository test names
    observed during execution (e.g., `pytest tests/test_options.py -k test_flag_value`).
- Do NOT paste raw multi-hunk `diff --git` patches, and NEVER mention analyzer-only tools
  (`read_evidence`, `read_source`, `run_probe`, `evaluate_diagnostic_patch`, `ACTION: TASK_COMPLETE`)
  or hidden evaluation graders (`FAIL_TO_PASS`).
- Choose `facet` and optional `secondary_facet` from: config, api, error, validate, state, workflow, input, output, io.
- If no genuinely transferable, well-supported lesson exists, set `"applicable": false`.

Return an object with applicable=true and a lessons array (or applicable=false). Each lesson looks like:
{
  "title": "Short imperative title with module/subsystem cue (<= 120 chars)",
  "description": "Observable trigger condition with relevant file/symbol cues (<= 320 chars)",
  "content": "Detailed actionable guidance, concise code idioms, invariants, call paths, and edge cases; multi-line bullets encouraged (<= 1800 chars)",
  "anti_pattern": "Concrete pitfalls observed in failing routes and why they fail (<= 500 chars)",
  "verification": "Concrete local verification steps / exact pytest -k commands with visible test names (<= 500 chars)",
  "applicability_boundary": "When this guidance applies or does not apply within the repository (<= 320 chars)",
  "facet": "api",
  "secondary_facet": "validate"
}""" + _LEAF_RULES


def _extract_zero_gt_contrast_leaf(
    task, results, config, folder, output, *,
    supervision, pass_ids, fail_ids, base_tree_path, accepted_leaves, model_factory,
):
    """Extract and commit one contrastive leaf strictly from zero-GT visible evidence."""
    from rsi.core.responses import generate_object
    from rsi.skills.proxy_judge import extract_visible_route_evidence

    root = Path(folder) / 'zero-gt-learning'
    root.mkdir(parents=True, exist_ok=True)
    by_rollout = {int(r['rollout']): r for r in results}
    verdicts = {int(r['rollout']): r for r in supervision.get('routes', [])}
    pass_ev = [
        {**extract_visible_route_evidence(by_rollout[rid], max_chars=8000), 'proxy_verdict': verdicts[rid]['grade']}
        for rid in pass_ids if rid in by_rollout
    ]
    fail_ev = [
        {**extract_visible_route_evidence(by_rollout[rid], max_chars=6000), 'proxy_verdict': verdicts[rid]['grade']}
        for rid in fail_ids[:2] if rid in by_rollout
    ]
    payload = {
        'task_id': task['id'],
        'task': task['prompt'],
        'proxy_summary': supervision.get('summary') or '',
        'passing_routes': pass_ev,
        'failing_routes': fail_ev,
    }
    h0 = _load_synth_h0(folder)
    if isinstance(h0, dict):
        if isinstance(h0.get('per_route_critiques'), list):
            payload['peer_judge_critiques'] = h0['per_route_critiques']
        elif isinstance(h0.get('h0'), dict):
            payload['synth_h0'] = str(h0['h0'])[:2000]
    write_json(root / 'contrast-input.json', payload)
    client = model_factory(config['skill_success_model'] | {'response_format': {'type': 'json_object'}})
    answer = None
    try:
        answer = generate_object(client, _ZERO_GT_CONTRAST_PROMPT, payload, root, 'contrast')
    finally:
        usage = client.stats()
        write_json(root / 'usage.json', {'total': usage})
    if not isinstance(answer, dict) or answer.get('applicable', bool(answer.get('lessons'))) is not True:
        return {'accepted': False, 'detail': 'zero_gt_contrast_not_applicable', 'usage': usage}
    result = _publish_lessons(task, _lesson_list(answer), config, folder, output, base_tree_path,
                              accepted_leaves, sorted(set(pass_ids) | set(fail_ids[:2])),
                              'zero_gt_proxy_contrast', 'proxy_contrast', False)
    result.update(usage=usage, ground_truth_used=False, fallback='none')
    if result['accepted']:
        result['decision'] = 'zero_gt_contrast_leaf_accepted'
    write_json(root / 'contrast-leaves.json', result['outcomes'])
    return result


def run_progressive_zero_gt(
    task, results, skill, config, folder, output, *,
    model_factory, supervision, prepared_evidence, evolve, tree_path, accepted_leaves,
):
    """Online Zero-GT progressive tree update. Structurally has NO backend/grader access."""
    from rsi.skills.proxy_judge import confidence_meets, online_zero_gt_settings

    if supervision.get('source') != 'llm_proxy_judge' or supervision.get('ground_truth_used') is not False:
        raise ValueError('run_progressive_zero_gt requires zero-ground-truth llm_proxy_judge supervision')
    opts = online_zero_gt_settings(config)
    min_conf = opts.get('min_confidence', 'high')
    routes = supervision.get('routes') or []
    confident_pass_ids = sorted(
        int(r['rollout']) for r in routes
        if r.get('success') is True and confidence_meets(r.get('confidence', 'low'), min_conf)
    )
    confident_fail_ids = sorted(
        int(r['rollout']) for r in routes
        if r.get('success') is False and confidence_meets(r.get('confidence', 'low'), min_conf)
    )
    if not confident_pass_ids:
        tree_result = {
            'accepted': False,
            'decision': 'zero_gt_no_confident_signal',
            'fallback': 'none',
            'accepted_leaves': dict(accepted_leaves or {}),
            'ground_truth_used': False,
        }
        return _empty_proposal('Zero-GT: no route met proxy confidence threshold'), tree_result

    # Path 1: High-confidence proxy contrast (pass vs fail on visible local evidence).
    if opts.get('contrast_to_tree', True) and confident_fail_ids:
        contrast_out = _extract_zero_gt_contrast_leaf(
            task, results, config, folder, output,
            supervision=supervision, pass_ids=confident_pass_ids, fail_ids=confident_fail_ids,
            base_tree_path=tree_path, accepted_leaves=accepted_leaves, model_factory=model_factory,
        )
        if contrast_out.get('accepted'):
            proposal = _empty_proposal('Zero-GT proxy contrast lesson routed to progressive tree')
            proposal['evidence_rollouts'] = contrast_out.get('evidence_rollouts') or list(confident_pass_ids)
            return proposal, contrast_out

    # Path 2: High-confidence proxy success (pure success-trace analysis; never invokes hidden grader).
    try:
        evolve_kwargs = {}
        if _accepts_kwarg(evolve, 'skip_editor'):
            evolve_kwargs['skip_editor'] = True
        raw_proposal = evolve(
            task, results, skill, config, model_factory, folder=folder,
            supervision=supervision, prepared_evidence=prepared_evidence,
            analyze_rollouts=confident_pass_ids, **evolve_kwargs,
        )
    except SkillProposalRejected as exc:
        raw_proposal = _empty_proposal(str(exc), 'rejected')

    success_out = _materialize_success_leaf(
        task, skill, config, folder, output,
        raw_proposal=raw_proposal, success_ids=confident_pass_ids,
        base_tree_path=tree_path, accepted_leaves=accepted_leaves,
        model_factory=model_factory,
        source_tag='zero_gt_proxy_success',
        verification_tier='proxy_success',
        ground_truth_used=False,
    )
    if success_out.get('accepted'):
        tree_result = {
            'accepted': True,
            'decision': 'zero_gt_success_leaf_accepted',
            'leaf': success_out['leaf'],
            'success_leaf': success_out['leaf'],
            'leaves': success_out['leaves'],
            'version': success_out['version'],
            'accepted_leaves': success_out['accepted_leaves'],
            'ground_truth_used': False,
            'fallback': 'none',
        }
        proposal = _empty_proposal('Zero-GT proxy success experience routed to progressive tree')
        proposal['evidence_rollouts'] = success_out.get('evidence_rollouts') or list(confident_pass_ids)
        return proposal, tree_result

    tree_result = {
        'accepted': False,
        'decision': success_out.get('detail') or 'zero_gt_no_leaf_written',
        'fallback': 'none',
        'accepted_leaves': dict(accepted_leaves or {}),
        'ground_truth_used': False,
    }
    proposal = _empty_proposal(raw_proposal.get('reason') or 'Zero-GT: no tree leaf written')
    proposal['evidence_rollouts'] = list(confident_pass_ids)
    return proposal, tree_result


def _retry_mount(tree, results, scores):
    """Use the first failed route, in rollout order, that yields a classifiable mount."""
    failure_ids = [rid for rid, score in sorted(scores.items())
                   if score.get('graded', True) is not False and score.get('success') is False]
    by_rollout = {}
    for result in results or []:
        by_rollout.setdefault(result.get('rollout'), result)
    for rollout in failure_ids:
        if rollout not in by_rollout:
            continue
        grounded = grounded_mount(tree, results, rollout)
        if grounded.get('mount') is not None:
            return grounded
    return None


def _select_pending(entries, task_id, grounded, *, allow_open_root=False):
    for entry in entries:
        if entry.get('status') == 'promoted' or entry.get('source_task_id') == task_id:
            continue
        if int(entry.get('attempts') or 0) >= int(entry.get('max_attempts') or 1):
            continue
        trigger = entry.get('retry_trigger')
        if trigger in ('classifiable_observation', 'natural_retest', 'regrade', 'variant_available'):
            if grounded is None and not allow_open_root:
                continue
        else:
            continue
        return entry
    return None


def _retry_pending(task, results, scores, skill, config, folder, output, pool, *,
                   model_factory, backend_factory, tree_path, accepted_leaves, prediction_context=None):
    """Re-verify at most one saved candidate. Attempts advance only in the returned pool."""
    tree = load_tree(tree_path)
    grounded = _retry_mount(tree, results, scores)
    allow_open = _open_root_enabled(config)
    selected = _select_pending(pool['entries'], task.get('id'), grounded, allow_open_root=allow_open)
    if selected is None or (grounded is None and not allow_open):
        return None
    entries = []
    for item in pool['entries']:
        current = dict(item)
        if current['candidate_key'] == selected['candidate_key']:
            current['attempts'] = int(current['attempts']) + 1
            selected = current
        entries.append(current)
    mechanism = _load_mechanism(selected['mechanism'])
    model_call, usage = _make_model_caller(config, model_factory=model_factory)
    retry_dir = Path(folder) / 'expansion' / 'pending-retry'
    produced = generate_variant(mechanism, task, model_call, retry_dir / 'diverge', config,
                                prediction_context=prediction_context)
    solve = None
    adopted = None
    evidences = None
    use_open_root = grounded is None
    if produced.get('accepted') and produced.get('variant'):
        if use_open_root:
            solve = _solve_open_root(config, skill, mechanism, produced['variant'], retry_dir,
                                     model_factory, backend_factory, tree_path)
        else:
            solve = _solve(config, skill, mechanism, grounded['mount'], produced['variant'], retry_dir,
                           model_factory, backend_factory, tree_path)
        _absorb_usage(usage, solve)
        evidences = _evidences(solve, mechanism)
        _write_evidences(retry_dir, evidences)
        if _passed(evidences):
            try:
                if use_open_root:
                    provenance = {
                        'source': 'pending_promoted_open_leaf',
                        'verification_tier': 'cross_path_open_leaf',
                        'source_task_id': str(selected.get('source_task_id') or task.get('id') or ''),
                    }
                    facet = normalize_facet(mechanism.facet)
                    secondary_facet = normalize_facet(mechanism.secondary_facet)
                    if facet:
                        provenance['facet'] = facet
                    if secondary_facet and secondary_facet != facet:
                        provenance['secondary_facet'] = secondary_facet
                    cue = _safe_trigger_cue(mechanism.trigger_conditions, mechanism.invariant_behavior,
                                            mechanism.candidate_skill_bullet)
                    if cue:
                        provenance['trigger_cue'] = cue
                    title, summary = _open_leaf_title_and_summary(mechanism)
                    adopted = materialize_open_leaf(
                        tree, tree.root, mechanism, accepted_leaves,
                        title=title, summary=summary,
                        provenance=provenance,
                        calibration={'provisional': False, 'cross_path_verified': True},
                    )
                else:
                    adopted = adopt_verified_leaf(tree, grounded, mechanism, accepted_leaves)
            except ValueError:
                adopted = None
    if adopted is not None:
        stored = commit_tree(output, adopted['document'], adopted['accepted_leaves'], config=config)
        for item in entries:
            if item['candidate_key'] == selected['candidate_key']:
                item['status'] = 'promoted'
                item['promoted_in_task'] = task.get('id')
        leaf_id = candidate_leaf_id(mechanism.mechanism_id)
        leaf_version = content_version(*candidate_texts(mechanism))
        return {
            'accepted': True,
            'decision': 'pending_promoted',
            'pool': validate_pending_pool({'schema': 1, 'entries': entries}),
            'version': stored['version'],
            'accepted_leaves': stored['accepted_leaves'],
            'leaf': {'leaf_id': leaf_id, 'version': leaf_version, 'session': 'pending-retry', 'written': True},
            'evidences': evidences,
            'session': 'pending-retry',
            'source_mount': _source_mount(grounded) if grounded is not None else None,
            'usage': usage,
            'mechanism_id': mechanism.mechanism_id,
            'declares_skill_effective': False,
            'skill_written': False,
        }
    return {'accepted': False, 'pool': validate_pending_pool({'schema': 1, 'entries': entries})}
