"""Asymmetric skill evolution: legacy stays unchanged; A/B split success and failure writes."""
from __future__ import annotations

import inspect
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi.agent.repository_runner import run_repository_experiment
from rsi.core.common import read_json
from rsi.expansion.asymmetric import merge_branch_blocks
from rsi.expansion.config import expansion_settings
from rsi.expansion.mechanism import (
    append_bullet_to_skill_md,
    check_block_accepted,
    classify_diverge,
    extract_failure_evidence,
)
from rsi.skills.directory import read_skill_directory
from rsi.skills.maintenance import movable_units
from rsi.skills.markdown_units import parse_experience_units
from rsi.skills.protected_blocks import format_protected_item, restore_protected_blocks
from rsi.skills.trace2skill.pipeline import analysis_targets
from test_expansion_integration import _exp_config, _fake_diverge, _fake_route, _m0_json, _m1_json, _task


SUCCESS_BULLET = (
    '- **Exception handler scope:** when a fix exposes a new exception type, update the enclosing '
    'except clause to convert it cleanly. Run the focused unit tests for the edited module before submitting.'
)
STEP = 'Run the focused unit tests for the edited module before submitting.'
M0_BULLET = json.loads(_m0_json())['candidate_skill_bullet']
M1_BULLET = json.loads(_m1_json('trigger'))['candidate_skill_bullet']
FALLBACK_BULLET = '- **Fallback lesson:** when a conversion fails closed, keep the original error cause.'


def _arm_config(arm, **extra):
    cfg = _exp_config(mode='off')
    cfg['expansion'] = {'mode': 'off', 'asymmetric': arm, **extra}
    return cfg


def _group(flags):
    def run(task_arg, folder, skill, config_arg, **kwargs):
        results, scores = [], []
        empty_at = flags.index(False) if False in flags else None
        for index, ok in enumerate(flags):
            route = folder / f'rollout-{index}'
            route.mkdir(parents=True, exist_ok=True)
            report = route / 'report.json'
            from rsi.core.common import write_json
            write_json(report, {task_arg['id']: {'resolved': ok, 'patch_applied': True}})
            artifact = '' if index == empty_at else (
                'diff --git a/src/pkg/a.py b/src/pkg/a.py\n--- a/src/pkg/a.py\n+++ b/src/pkg/a.py\n@@ -1 +1 @@\n-x\n+y\n'
            )
            messages = []
            if not artifact:
                messages = [{'role': 'assistant', 'content': '$ pytest tests/test_a.py -q\nE   AssertionError: sentinel mismatch\n'}]
            results.append({'rollout': index, 'status': 'Submitted', 'artifact': artifact, 'messages': messages})
            scores.append({'rollout': index, 'success': ok, 'report': str(report)})
        from rsi.core.common import write_json
        write_json(folder / 'all-route-scores.json', {'scores': scores})
        return {
            'task_id': task_arg['id'], 'phase': 'test', 'success': flags[0], 'selected': 0,
            'input_tokens': 10, 'output_tokens': 5, 'tokens': 15,
        }, results, ([], {})
    return run


def _selected(pool, bullet, *, resolved):
    from rsi.expansion.mechanism import find_block_unit_id
    uid = find_block_unit_id(pool, 'pallets/click', bullet)
    if uid is None:
        raise AssertionError(f'block was not indexed: {bullet}')
    return {
        'resolved': resolved, 'status': 'Submitted', 'artifact': 'diff',
        'context_text': bullet + '\n',
        'receipt': {
            'candidates': [{'unit_id': uid, 'status': 'selected', 'source_path': 'SKILL.md'}],
            'selected': [{'source_unit_ids': [uid]}],
            'curator_excluded_ids': [], 'budget_skipped_ids': [],
        },
        'route_id': 'verified-' + uid[:8], 'test_output': '' if resolved else 'AssertionError: mismatch',
    }


def _path_diverge(mech, task_arg, out_dir):
    return {
        'accepted': False,
        'reason': 'candidate src/pkg/b.py has no native test coverage',
        'variant': None,
        'history': [
            {'action': 'read_source', 'path': 'src/pkg/b.py'},
            {'action': 'run_pytest', 'targets': ['tests/test_b.py'], 'rc': 5, 'output': 'collected 0 items'},
            {'action': 'give_up', 'reason': 'candidate src/pkg/b.py has no native test coverage'},
        ],
    }


def _budget_diverge(mech, task_arg, out_dir):
    return {
        'accepted': False,
        'reason': 'turn_budget_exhausted',
        'variant': None,
        'history': [
            {'action': 'read_source', 'path': 'src/pkg/c.py'},
            {'action': 'run_pytest', 'targets': ['tests/test_c.py'], 'rc': 5, 'output': 'collected 0 items'},
        ],
    }


class AsymmetricUnitTests(unittest.TestCase):
    def test_config_defaults_to_legacy_and_accepts_only_a_or_b(self):
        self.assertEqual(expansion_settings({})['asymmetric'], 'legacy')
        self.assertEqual(expansion_settings({'expansion': {'mode': 'mech_practice'}})['asymmetric'], 'legacy')
        self.assertEqual(expansion_settings({'expansion': {'asymmetric': 'A'}})['asymmetric'], 'A')
        self.assertEqual(expansion_settings({'expansion': {'asymmetric': 'B'}})['asymmetric'], 'B')
        with self.assertRaises(ValueError):
            expansion_settings({'expansion': {'asymmetric': 'C'}})

    def test_analysis_filter_keeps_any_success_count(self):
        results = [{'rollout': index} for index in range(5)]
        self.assertEqual([item['rollout'] for item in analysis_targets(results, None)], [0, 1, 2, 3, 4])
        self.assertEqual([item['rollout'] for item in analysis_targets(results, {0, 3})], [0, 3])
        self.assertEqual(analysis_targets(results, []), [])
        source = inspect.getsource(inspect.getmodule(analysis_targets).evolve_skill)
        self.assertIn('analysis_targets(results, analyze_rollouts)', source)
        self.assertIn('restore_protected_blocks', source)
        self.assertIn('attach_protected_blocks(evolver)', source)
        maintenance = inspect.getsource(__import__('rsi.skills.maintenance', fromlist=['maintain_candidate']).maintain_candidate)
        self.assertIn('restore_protected_blocks', maintenance)

    def test_failure_evidence_ignores_analysis_report_and_uses_trajectory_when_patch_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = folder / 'trace2skill' / 'rollout-0'
            report.mkdir(parents=True)
            (report / 'analysis_report.md').write_text('SENTINEL_REPORT do not use\n', encoding='utf-8')
            task = _task('pallets/click', 't1')
            result = {
                'rollout': 0, 'status': 'Submitted', 'artifact': '',
                'messages': [{'role': 'assistant', 'content': '$ pytest tests/test_a.py -q\nE   AssertionError: sentinel mismatch\n'}],
            }
            scores = {0: {'success': False, 'graded': True}}
            raw = extract_failure_evidence(task, [result], scores, folder, include_analysis_report=False)
            self.assertNotIn('SENTINEL_REPORT', json.dumps(raw))
            self.assertEqual(raw['analysis_report'], '')
            self.assertEqual(raw['wrong_patch'], '')
            self.assertIn('pytest tests/test_a.py', raw['trajectory_excerpt'])
            self.assertIn('AssertionError: sentinel mismatch', raw['trajectory_excerpt'])
            legacy = extract_failure_evidence(task, [result], scores, folder)
            self.assertIn('SENTINEL_REPORT', legacy['analysis_report'])
            patched = dict(result, artifact='diff --git a/src/a.py b/src/a.py\n')
            with_patch = extract_failure_evidence(task, [patched], scores, folder, include_analysis_report=False)
            self.assertNotIn('trajectory_excerpt', with_patch)

    def test_search_record_separates_coverage_budget_and_runtime(self):
        coverage = classify_diverge(_path_diverge(None, None, None))
        self.assertEqual(coverage['class'], 'path_or_coverage')
        self.assertTrue(coverage['eligible'])
        self.assertIn('src/pkg/b.py', coverage['inspected_paths'])
        budget = classify_diverge(_budget_diverge(None, None, None))
        self.assertEqual(budget['class'], 'budget_exhausted')
        self.assertFalse(budget['eligible'])
        runtime = classify_diverge({'accepted': False, 'reason': 'missing_image_or_base_commit', 'variant': None})
        self.assertEqual(runtime['class'], 'runtime_error')
        self.assertFalse(runtime['eligible'])
        vague = classify_diverge({
            'accepted': False, 'reason': 'no second path', 'variant': None,
            'history': [{'action': 'read_source', 'path': 'src/pkg/d.py'}, {'action': 'give_up', 'reason': 'no second path'}],
        })
        self.assertEqual(vague['class'], 'other')
        self.assertFalse(vague['eligible'])
        found = classify_diverge({'accepted': True, 'variant': {'id': 'v'}})
        self.assertEqual(found['class'], 'variant_found')
        self.assertFalse(found['eligible'])

    def test_acceptance_requires_selected_unit_and_full_block(self):
        bullet = M0_BULLET
        title = 'Exception handler scope'
        selected = {'candidates': [{'unit_id': 'u1', 'status': 'selected'}], 'selected': [{'source_unit_ids': ['u1']}]}
        exact = check_block_accepted(bullet, bullet + '\nmore', selected, 'u1')
        self.assertTrue(exact['injected'])
        self.assertEqual(exact['match'], 'exact')
        title_only = check_block_accepted(bullet, title, selected, 'u1')
        self.assertFalse(title_only['injected'])
        self.assertEqual(title_only['match'], 'title_only')
        missed = check_block_accepted(bullet, bullet, {'candidates': [{'unit_id': 'u1', 'status': 'recalled'}]}, 'u1')
        self.assertFalse(missed['injected'])
        self.assertEqual(missed['match'], 'not_selected')

    def test_protected_block_is_restored_and_not_movable(self):
        block = format_protected_item(M1_BULLET, 'mech-abc123')
        original = '# Demo\n\n## Common Fix Pitfalls\n\n' + block
        units = [unit for unit in parse_experience_units(original) if 'rsi-protected-mark:mech-abc123' in unit.text]
        self.assertEqual(len(units), 1)
        self.assertTrue(units[0].protected)
        self.assertIn(M1_BULLET, units[0].text)
        self.assertFalse(any('rsi-protected-mark:mech-abc123' in item['text'] for item in movable_units({'SKILL.md': original})))
        deleted = restore_protected_blocks(original, '# Demo\n\n## Common Fix Pitfalls\n\n- **Other:** when parsing fails, keep the cause.\n')
        self.assertIn(M1_BULLET, deleted)
        self.assertIn('rsi-protected-mark:mech-abc123', deleted)
        rewritten = original.replace('update the enclosing except clause to convert it cleanly.', 'do something else.')
        restored = restore_protected_blocks(original, rewritten)
        self.assertIn(M1_BULLET, restored)
        self.assertNotIn('do something else.', restored)

    def test_merge_keeps_verified_text_and_independent_step_without_rewriting_the_file(self):
        base = '---\nname: demo\ndescription: Demo workflow for tests.\n---\n# Demo\n\nUse the repository.\n'
        success = append_bullet_to_skill_md(base, SUCCESS_BULLET)
        protected = format_protected_item(M1_BULLET, 'mech-abc123')
        calls = {'n': 0}

        def model(system, user):
            calls['n'] += 1
            self.assertIn('BLOCK_EQUIVALENCE', system)
            data = json.loads(user)
            self.assertNotIn('SKILL.md', data)
            return json.dumps({'pairs': [{
                'success_id': data['success_blocks'][0]['id'],
                'failure_id': data['failure_blocks'][0]['id'],
                'decision': 'keep_independent_steps',
                'independent_steps': [STEP],
                'SKILL.md': 'LLM REWROTE EVERYTHING',
            }]})

        merged, meta = merge_branch_blocks(base, success, [{'id': 'mech-abc123', 'text': protected}], model)
        self.assertEqual(calls['n'], 1)
        self.assertTrue(meta['called'])
        self.assertIn(M1_BULLET, merged)
        self.assertIn('rsi-protected-mark:mech-abc123', merged)
        self.assertIn(STEP, merged)
        self.assertNotIn('a new exception type', merged)
        self.assertNotIn('LLM REWROTE EVERYTHING', merged)
        self.assertNotIn(SUCCESS_BULLET, merged)

        def keep_both(system, user):
            data = json.loads(user)
            return json.dumps({'pairs': [{
                'success_id': data['success_blocks'][0]['id'],
                'failure_id': data['failure_blocks'][0]['id'],
                'decision': 'keep_both',
            }]})

        both, _ = merge_branch_blocks(base, success, [{'id': 'mech-abc123', 'text': protected}], keep_both)
        self.assertIn(SUCCESS_BULLET, both)
        self.assertIn(M1_BULLET, both)


class AsymmetricRunnerTests(unittest.TestCase):
    def _run(self, flags, cfg, *, hooks=None, evolve=None):
        calls = []

        def fake_evolve(*args, **kwargs):
            calls.append({'ids': kwargs.get('analyze_rollouts'), 'folder': str(kwargs.get('folder'))})
            if evolve is not None:
                return evolve(*args, **kwargs)
            skill = Path(args[2])
            base = (skill / 'SKILL.md').read_text(encoding='utf-8')
            fallback = str(kwargs.get('folder') or '').endswith('traditional-failure')
            bullet = FALLBACK_BULLET if fallback else SUCCESS_BULLET
            return {
                'changes': {'SKILL.md': append_bullet_to_skill_md(base, bullet)},
                'reason': 'analyzed', 'completion': 'complete',
                'evidence_rollouts': list(kwargs.get('analyze_rollouts') or []),
                'changelog': [], 'model_changelog': [],
            }

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / 'run'
        with patch('rsi.agent.repository_runner.route_task', side_effect=_fake_route), \
             patch('rsi.agent.repository_runner.run_group', side_effect=_group(flags)), \
             patch('rsi.agent.repository_runner.evolve_skill', side_effect=fake_evolve):
            run_repository_experiment(
                [_task('pallets/click', 't1')], cfg, out,
                model_factory=lambda _: None, backend_factory=lambda *a: None,
                expansion_hooks=hooks,
            )
        return out, calls

    def _skill(self, out):
        update = read_json(out / 't1' / 'update.json')
        if not update['accepted']:
            return update, ''
        version = update['after_skill_version']
        folder = next((out / 'repository-skills').glob('*/store/versions/' + version))
        return update, read_skill_directory(folder, directory_schema=1)['SKILL.md']

    def test_legacy_does_not_filter_rollouts(self):
        seen = {}

        def evolve(*args, **kwargs):
            seen['filtered'] = 'analyze_rollouts' in kwargs
            return {'changes': {}, 'reason': 'none', 'completion': 'no_changes',
                    'evidence_rollouts': [], 'changelog': [], 'model_changelog': []}

        out, _ = self._run([False], _exp_config(mode='mech_direct'),
                           hooks={'model_call': lambda s, u: _m0_json()}, evolve=evolve)
        self.assertFalse(seen['filtered'])
        update = read_json(out / 't1' / 'update.json')
        self.assertEqual(update['expansion']['decision'], 'mech_direct_proposed')
        self.assertNotIn('asymmetric', update['expansion'])

    def test_all_success_skips_the_failure_branch(self):
        out, calls = self._run([True, True, True, True, True], _arm_config('A'))
        update, skill = self._skill(out)
        self.assertEqual(update['expansion']['decision'], 'no_failure_evidence')
        self.assertEqual(update['expansion']['fallback'], 'none')
        self.assertEqual([set(item['ids']) for item in calls], [{0, 1, 2, 3, 4}])
        self.assertIn(SUCCESS_BULLET, skill)
        self.assertFalse((out / 't1' / 'traditional-failure').exists())
        routes = read_json(out / 't1' / 'supervision.json')['routes']
        self.assertEqual(len(routes), 5)
        self.assertTrue(all(route['graded'] and route['success'] for route in routes))

    def test_all_failure_a_writes_passed_block_and_reuses_the_receipt(self):
        rechecks = []

        def solve(variant, pool, skill, folder):
            return _selected(pool, M0_BULLET, resolved=True)

        def recheck(*args):
            rechecks.append(args)
            return True

        out, calls = self._run(
            [False], _arm_config('A'),
            hooks={'model_call': lambda s, u: _m0_json(), 'diverge_fn': _fake_diverge,
                   'solve_variant_fn': solve, 'route_recheck_fn': recheck},
        )
        update, skill = self._skill(out)
        self.assertEqual(calls, [])
        self.assertEqual(rechecks, [])
        self.assertEqual(update['expansion']['decision'], 'kept_compatible')
        self.assertEqual(update['expansion']['injection_outcome'], 'injected_solved')
        self.assertEqual(update['expansion']['route_recheck'], 'reused')
        self.assertEqual(update['expansion']['fallback'], 'none')
        self.assertIn(M0_BULLET, skill)
        self.assertIn('rsi-protected-mark:', skill)
        routes = read_json(out / 't1' / 'supervision.json')['routes']
        self.assertEqual(len(routes), 1)
        self.assertTrue(routes[0]['graded'])
        self.assertFalse(routes[0]['success'])

    def test_a_does_not_fall_back_when_no_variant_but_b_does_only_for_path_coverage(self):
        out_a, calls_a = self._run(
            [False, False, False, False, False], _arm_config('A'),
            hooks={'model_call': lambda s, u: _m0_json(), 'diverge_fn': _path_diverge},
        )
        update_a, skill_a = self._skill(out_a)
        self.assertEqual(calls_a, [])
        self.assertEqual(update_a['expansion']['diverge_class'], 'path_or_coverage')
        self.assertEqual(update_a['expansion']['fallback'], 'none')
        self.assertFalse(update_a['accepted'])
        self.assertNotIn(FALLBACK_BULLET, skill_a)

        out_b, calls_b = self._run(
            [False, False, False, False, False], _arm_config('B'),
            hooks={'model_call': lambda s, u: _m0_json(), 'diverge_fn': _path_diverge},
        )
        update_b, skill_b = self._skill(out_b)
        self.assertEqual([set(item['ids']) for item in calls_b], [{0, 1, 2, 3, 4}])
        self.assertTrue(str(calls_b[0]['folder']).endswith('traditional-failure'))
        self.assertEqual(update_b['expansion']['fallback'], 'traditional_failure_analysis')
        self.assertEqual(update_b['expansion']['diverge_class'], 'path_or_coverage')
        self.assertIn(FALLBACK_BULLET, skill_b)
        self.assertNotIn(M0_BULLET, skill_b)

        out_budget, calls_budget = self._run(
            [False, False, False, False, False], _arm_config('B'),
            hooks={'model_call': lambda s, u: _m0_json(), 'diverge_fn': _budget_diverge},
        )
        update_budget, _ = self._skill(out_budget)
        self.assertEqual(calls_budget, [])
        self.assertEqual(update_budget['expansion']['diverge_class'], 'budget_exhausted')
        self.assertEqual(update_budget['expansion']['fallback'], 'none')

    def test_existing_variant_not_injected_does_not_fall_back_for_b(self):
        def model(system, user):
            if 'refine ONLY' in system or 'residual refinement' in system:
                return _m1_json('trigger')
            return _m0_json()

        def solve(variant, pool, skill, folder):
            return {
                'resolved': False, 'status': 'Submitted', 'artifact': '',
                'context_text': '# Core\n(no rule)\n',
                'receipt': {'candidates': [], 'curator_excluded_ids': [], 'budget_skipped_ids': []},
                'route_id': 'miss', 'test_output': 'AssertionError: mismatch',
            }

        for arm in ('A', 'B'):
            with self.subTest(arm=arm):
                out, calls = self._run(
                    [False], _arm_config(arm),
                    hooks={'model_call': model, 'diverge_fn': _fake_diverge, 'solve_variant_fn': solve},
                )
                update, skill = self._skill(out)
                self.assertEqual(calls, [])
                self.assertEqual(update['expansion']['injection_outcome'], 'not_injected')
                self.assertEqual(update['expansion']['fallback'], 'none')
                self.assertFalse(update['expansion']['fallback_eligible'])
                self.assertFalse(update['accepted'])
                self.assertNotIn(M0_BULLET, skill)
                self.assertNotIn(M1_BULLET, skill)

    def test_title_only_match_is_not_injection_and_b_does_not_fall_back(self):
        def solve(variant, pool, skill, folder):
            from rsi.expansion.mechanism import find_block_unit_id
            uid = find_block_unit_id(pool, 'pallets/click', M0_BULLET)
            return {
                'resolved': False, 'status': 'Submitted', 'artifact': '',
                'context_text': 'Exception handler scope',
                'receipt': {
                    'candidates': [{'unit_id': uid, 'status': 'selected'}],
                    'selected': [{'source_unit_ids': [uid]}],
                },
                'route_id': 'title', 'test_output': '',
            }

        out, calls = self._run(
            [False], _arm_config('B', max_retests=0),
            hooks={'model_call': lambda s, u: _m0_json(), 'diverge_fn': _fake_diverge, 'solve_variant_fn': solve},
        )
        update, _ = self._skill(out)
        self.assertEqual(calls, [])
        self.assertEqual(update['expansion']['injection_outcome'], 'not_injected')
        self.assertEqual(update['expansion']['injection_match'], 'title_only')
        self.assertEqual(update['expansion']['fallback'], 'none')
        self.assertEqual(update['expansion']['decision'], 'rejected_no_retest_budget')

    def test_injected_but_unsolved_does_not_fall_back(self):
        def model(system, user):
            if 'residual refinement' in system:
                return _m1_json('residual')
            return _m0_json()

        def solve(variant, pool, skill, folder):
            text = Path(skill).joinpath('SKILL.md').read_text(encoding='utf-8')
            bullet = M1_BULLET if M1_BULLET in text else M0_BULLET
            solved = _selected(pool, bullet, resolved=False)
            solved['test_output'] = 'AssertionError: mismatch'
            return solved

        for arm in ('A', 'B'):
            with self.subTest(arm=arm):
                out, calls = self._run(
                    [False], _arm_config(arm),
                    hooks={'model_call': model, 'diverge_fn': _fake_diverge, 'solve_variant_fn': solve},
                )
                update, skill = self._skill(out)
                self.assertEqual(calls, [])
                self.assertEqual(update['expansion']['injection_outcome'], 'injected_unsolved')
                self.assertEqual(update['expansion']['injection_match'], 'exact')
                self.assertEqual(update['expansion']['fallback'], 'none')
                self.assertFalse(update['accepted'])
                self.assertNotIn(M1_BULLET, skill)

    def test_mixed_merge_keeps_m1_verbatim_and_the_independent_test_step(self):
        solves = {'n': 0}
        rechecks = []

        def model(system, user):
            if 'BLOCK_EQUIVALENCE' in system:
                data = json.loads(user)
                return json.dumps({'pairs': [{
                    'success_id': data['success_blocks'][0]['id'],
                    'failure_id': data['failure_blocks'][0]['id'],
                    'decision': 'keep_independent_steps',
                    'independent_steps': [STEP],
                }]})
            if 'refine ONLY' in system or 'residual refinement' in system:
                return _m1_json('trigger')
            return _m0_json()

        def solve(variant, pool, skill, folder):
            solves['n'] += 1
            text = Path(skill).joinpath('SKILL.md').read_text(encoding='utf-8')
            bullet = M1_BULLET if M1_BULLET in text else M0_BULLET
            if solves['n'] == 1:
                return {
                    'resolved': False, 'status': 'Submitted', 'artifact': '',
                    'context_text': '# Core only\n',
                    'receipt': {'candidates': [], 'curator_excluded_ids': [], 'budget_skipped_ids': []},
                    'route_id': 'm0-miss', 'test_output': 'AssertionError: mismatch',
                }
            return _selected(pool, bullet, resolved=True)

        def recheck(task_arg, skill_md, bullet):
            rechecks.append(skill_md)
            return M1_BULLET in skill_md and STEP in skill_md and 'a new exception type' not in skill_md

        out, calls = self._run(
            [True, False, False, True, False], _arm_config('A'),
            hooks={'model_call': model, 'diverge_fn': _fake_diverge, 'solve_variant_fn': solve,
                   'route_recheck_fn': recheck},
        )
        update, skill = self._skill(out)
        self.assertEqual([set(item['ids']) for item in calls], [{0, 3}])
        self.assertEqual(solves['n'], 2)
        self.assertEqual(len(rechecks), 1)
        self.assertEqual(update['expansion']['route_recheck'], 'confirmed')
        self.assertEqual(update['expansion']['merge']['called'], True)
        self.assertIn(M1_BULLET, skill)
        self.assertIn(STEP, skill)
        self.assertNotIn('a new exception type', skill)
        self.assertNotIn(SUCCESS_BULLET, skill)
        self.assertIn('rsi-protected-mark:', skill)
        routes = read_json(out / 't1' / 'supervision.json')['routes']
        self.assertEqual([route['success'] for route in routes], [True, False, False, True, False])
        self.assertTrue(all(route['graded'] for route in routes))

    def test_rejected_failure_block_keeps_the_success_update(self):
        def model(system, user):
            if 'refine ONLY' in system or 'residual refinement' in system:
                return _m1_json('trigger')
            return _m0_json()

        def solve(variant, pool, skill, folder):
            return {
                'resolved': False, 'status': 'Submitted', 'artifact': '',
                'context_text': '# Core\n',
                'receipt': {'candidates': [], 'curator_excluded_ids': [], 'budget_skipped_ids': []},
                'route_id': 'miss', 'test_output': 'AssertionError: mismatch',
            }

        out, calls = self._run(
            [True, False, False, False, False], _arm_config('B'),
            hooks={'model_call': model, 'diverge_fn': _fake_diverge, 'solve_variant_fn': solve},
        )
        update, skill = self._skill(out)
        self.assertEqual([set(item['ids']) for item in calls], [{0}])
        self.assertTrue(update['accepted'])
        self.assertEqual(update['expansion']['fallback'], 'none')
        self.assertEqual(update['expansion']['injection_outcome'], 'not_injected')
        self.assertIn(SUCCESS_BULLET, skill)
        self.assertNotIn('rsi-protected-mark:', skill)
        self.assertNotIn(M1_BULLET, skill)


if __name__ == '__main__':
    unittest.main()
