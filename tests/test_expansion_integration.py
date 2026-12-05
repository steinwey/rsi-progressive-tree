"""Offline integration & resume tests for opt-in Skill expansion in repository_runner."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi.agent.repository_runner import run_repository_experiment
from rsi.core.common import read_json, write_json
from rsi.expansion import expansion_settings
from rsi.expansion.mechanism import diagnose_non_injection, validate_skill_bullet
from rsi.skills.budget import SkillContext
from rsi.skills.directory import read_skill_directory
from rsi.skills.repository_skill import task_repo


def _exp_config(mode='off', evolve=True):
    cfg = {
        'model': {'name': 'test-model'},
        'judge_model': {'name': 'test-model'},
        'skill_editor_model': {'name': 'test-model'},
        'skill_error_model': {'name': 'test-model'},
        'skill_success_model': {'name': 'test-model'},
        'skill_update_method': 'trace2skill',
        'evolve': evolve,
        'execution_mode': 'single',
        'rollouts': 1,
        'parallel': False,
        'action_format_max_consecutive': 3,
        'action_format_repair_enabled': False,
        'skill_directory': {'schema': 1},
        'skill_routing': {'enabled': True, 'max_initial_skill_tokens': 4000, 'top_k': 2, 'budget_mode': 'strict'},
        'repository_skill': {'enabled': True, 'recall_k': 50, 'max_blocks': 10},
        'skill_maintenance': {'enabled': False},
    }
    if mode is not None:
        cfg['expansion'] = {'mode': mode}
    return cfg


def _task(repo, tid, prompt='Fix sentinel handling bug'):
    return {
        'id': tid,
        'prompt': prompt,
        'benchmark': 'swe',
        'instance': {'instance_id': tid, 'repo': repo, 'base_commit': 'abc123', 'image': 'fake/img:1'},
    }


def _fake_route(task_arg, pool, seed_files, skill, config_arg, folder, **kwargs):
    context = SkillContext('runtime-context', 'h', 1, (), route_id='route-' + task_arg['id'])
    receipt = {
        'route_id': context.route_id,
        'source_skill_versions': {task_repo(task_arg): skill.name},
        'curator_usage': {'input_tokens': 2, 'output_tokens': 1},
    }
    write_json(folder / 'skill-route.json', receipt)
    runtime = folder / 'task-skill'
    runtime.mkdir(exist_ok=True)
    (runtime / 'SKILL.md').write_text('runtime\n', encoding='utf-8')
    return type('RR', (), {'context': context})(), runtime, receipt


def _fake_group_with_failure(task_arg, folder, skill, config_arg, **kwargs):
    # Match exact real all-route-scores.json schema (no 'graded' key; uses 'report').
    rdir = folder / 'rollout-0'
    rdir.mkdir(parents=True, exist_ok=True)
    rep_path = rdir / 'report.json'
    write_json(rep_path, {task_arg['id']: {'resolved': False, 'patch_applied': True}})
    (rdir / 'test_output.txt').write_text('FAILED tests/test_a.py::test_x - AssertionError\n', encoding='utf-8')
    scores = [{'rollout': 0, 'success': False, 'report': str(rep_path)}]
    write_json(folder / 'all-route-scores.json', {'scores': scores})
    results = [{
        'rollout': 0,
        'status': 'Submitted',
        'artifact': 'diff --git a/src/pkg/a.py b/src/pkg/a.py\n--- a/src/pkg/a.py\n+++ b/src/pkg/a.py\n@@ -1 +1 @@\n-x\n+y\n',
        'messages': [],
    }]
    report = {
        'task_id': task_arg['id'],
        'phase': 'test',
        'success': False,
        'selected': 0,
        'input_tokens': 10,
        'output_tokens': 5,
        'tokens': 15,
    }
    return report, results, ([], {})


def _m0_json():
    return json.dumps({
        'category': 'exception_diagnostics',
        'trigger_conditions': 'When catching exceptions in a guarded conversion path',
        'anti_pattern': 'Catching the wrong exception type so raw errors escape',
        'invariant_behavior': 'Convert newly exposed exception types into framework errors',
        'check': 'Run targeted error-handling tests',
        'applicability_boundary': 'Applies to error-wrapping layers',
        'candidate_skill_bullet': '- **Exception handler scope:** when a fix exposes a new exception type, update the enclosing except clause to convert it cleanly.',
        'search_hints': ['except', 'ValueError'],
        'excluded_symbols': ['orig_fn'],
    })


def _m1_json(mode='trigger'):
    return json.dumps({
        'trigger_conditions': 'When catching ValueError or TypeError during CLI option conversion and validation',
        'applicability_boundary': 'Applies to CLI and parser conversion wrappers',
        'candidate_skill_bullet': '- **Exception handler scope for option validation:** when a fix exposes a new exception during conversion or validation, update the enclosing except clause to convert it cleanly.',
        'revision_reason': f'Refined rule in {mode} mode',
    })


def _fake_diverge(mech, task_arg, out_dir):
    return {
        'accepted': True,
        'variant': {
            'id': f'synth-{mech.mechanism_id}-v1',
            'benchmark': 'synth-debug',
            'source_task': task_arg['id'],
            'mechanism_id': mech.mechanism_id,
            'instance': dict(task_arg['instance']),
            'prompt': 'Fix ValueError conversion in CLI option handler',
            'bug_patch': 'diff --git a/src/pkg/b.py b/src/pkg/b.py\n--- a/src/pkg/b.py\n+++ b/src/pkg/b.py\n@@ -1 +1 @@\n-ok\n+bad\n',
            'target_tests': ['tests/test_b.py::test_x'],
            'nearby_tests': [],
            'nearby_passed': True,
            'accepted': True,
        },
    }


class ExpansionConfigAndDiagnosisTests(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        self.assertEqual(expansion_settings({})['mode'], 'off')
        self.assertEqual(expansion_settings({})['max_diverge_turns'], 36)
        self.assertEqual(expansion_settings({'expansion': {'mode': 'mech_practice'}})['mode'], 'mech_practice')
        with self.assertRaises(ValueError):
            expansion_settings({'expansion': {'mode': 'invalid'}})
        with self.assertRaises(ValueError):
            expansion_settings({'expansion': {'unknown_key': 1}})
        with self.assertRaises(ValueError):
            expansion_settings({'expansion': {'allow_same_file': 'yes'}})

    def test_apply_edit_rejects_empty_noop_forbidden_and_reports_exact_errors(self):
        import base64
        import re
        import subprocess
        import sys
        from rsi.expansion.pipeline import _execute_apply_edit

        called = []
        def fail_if_called(cmd):
            called.append(cmd)
            return 0, ''

        # Missing/empty old_text must NEVER silently succeed ('' in text bug)
        r1 = _execute_apply_edit({'path': 'src/pkg/a.py'}, set(), fail_if_called)
        self.assertEqual(r1['rc'], 1)
        self.assertIn('old_text', r1['error'])
        r2 = _execute_apply_edit({'path': 'src/pkg/a.py', 'old_text': '', 'new_text': 'x'}, set(), fail_if_called)
        self.assertEqual(r2['rc'], 1)
        self.assertIn('old_text', r2['error'])
        # Missing new_text
        r3 = _execute_apply_edit({'path': 'src/pkg/a.py', 'old_text': 'x'}, set(), fail_if_called)
        self.assertEqual(r3['rc'], 1)
        self.assertIn('new_text', r3['error'])
        # Identical old_text & new_text (no-op)
        r4 = _execute_apply_edit({'path': 'src/pkg/a.py', 'old_text': 'x', 'new_text': 'x'}, set(), fail_if_called)
        self.assertEqual(r4['rc'], 1)
        self.assertIn('no-op', r4['error'])
        # Forbidden test path and excluded path
        r5 = _execute_apply_edit({'path': 'tests/test_a.py', 'old_text': 'a', 'new_text': 'b'}, set(), fail_if_called)
        self.assertEqual(r5['rc'], 1)
        self.assertIn('forbidden', r5['error'])
        r6 = _execute_apply_edit({'path': 'src/pkg/a.py', 'old_text': 'a', 'new_text': 'b'}, {'src/pkg/a.py'}, fail_if_called)
        self.assertEqual(r6['rc'], 1)
        self.assertIn('forbidden', r6['error'])
        self.assertEqual(called, [])

        # Execute the real generated python payload against a temp repo file
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'src' / 'mod.py'
            target.parent.mkdir(parents=True)
            target.write_text('x = 1\ny = 2\ny = 2\n', encoding='utf-8')

            def run_local(cmd):
                m = re.search(r"b64decode\('([^']+)'\)", cmd)
                self.assertIsNotNone(m)
                script = base64.b64decode(m.group(1)).decode('utf-8')
                res = subprocess.run([sys.executable, '-c', script], cwd=root, capture_output=True, text=True)
                out = (res.stdout or '') + (res.stderr or '')
                if res.returncode == 0:
                    out += 'diff --git a/src/mod.py b/src/mod.py\n-x = 1\n+x = 99\n'
                return res.returncode, out

            # Not found -> rc=2 with clear error message
            r_miss = _execute_apply_edit({'path': 'src/mod.py', 'old_text': 'z = 3', 'new_text': 'z = 4'}, set(), run_local)
            self.assertEqual(r_miss['rc'], 2)
            self.assertIn('old_text not found', r_miss['error'])

            # Ambiguous (>1 occurrence) -> rc=2 with clear count error
            r_dup = _execute_apply_edit({'path': 'src/mod.py', 'old_text': 'y = 2', 'new_text': 'y = 3'}, set(), run_local)
            self.assertEqual(r_dup['rc'], 2)
            self.assertIn('matched 2 occurrences', r_dup['error'])

            # Valid edit using aliases ('search'/'replace') -> rc=0 and returns diff
            r_ok = _execute_apply_edit({'file_path': './src/mod.py', 'search': 'x = 1', 'replace': 'x = 99'}, set(), run_local)
            self.assertEqual(r_ok['rc'], 0)
            self.assertIn('+x = 99', r_ok['output'])
            self.assertIn('x = 99', target.read_text(encoding='utf-8'))

            # Explicit deletion (new_text == '') works cleanly
            r_del = _execute_apply_edit({'path': 'src/mod.py', 'old_text': 'x = 99\n', 'new_text': ''}, set(), run_local)
            self.assertEqual(r_del['rc'], 0)
            self.assertNotIn('x = 99', target.read_text(encoding='utf-8'))

    def test_search_code_list_files_ledger_and_recent_memory(self):
        from rsi.expansion.pipeline import (
            _compact_recent_history,
            _execute_list_files,
            _execute_search_code,
            _format_diverge_ledger,
        )

        called = []
        r_empty = _execute_search_code({'path': 'src'}, set(), lambda cmd: (called.append(cmd) or (0, '')))
        self.assertEqual(r_empty['rc'], 1)
        self.assertIn("non-empty 'pattern'", r_empty['error'])
        self.assertEqual(called, [])

        r_zero = _execute_search_code({'query': 'nope', 'dir': 'src'}, set(), lambda cmd: (1, ''))
        self.assertEqual(r_zero['matches'], 0)
        self.assertIn('No matches found', r_zero['output'])

        r_hit = _execute_search_code({'pattern': 'foo', 'path': 'src'}, {'src/ex.py'}, lambda cmd: (0, 'src/ex.py:1:foo\nsrc/ok.py:2:foo\n'))
        self.assertEqual(r_hit['matches'], 1)
        self.assertIn('src/ok.py:2:foo', r_hit['output'])
        self.assertNotIn('src/ex.py', r_hit['output'])

        r_files = _execute_list_files({'path': 'tests', 'glob': '*opt*.py'}, {'tests/skip.py'}, lambda cmd: (0, 'tests/skip.py\ntests/test_options.py\n'))
        self.assertEqual(r_files['count'], 1)
        self.assertEqual(r_files['output'], 'tests/test_options.py')

        history = [
            {'turn': i, 'action': 'read_source', 'path': f'src/f{i}.py', 'line_range': '1-50', 'rc': 0, 'output': 'x' * 1000, 'thought': 'check'}
            for i in range(1, 15)
        ]
        ledger = _format_diverge_ledger(history)
        self.assertIn('src/f1.py:1-50', ledger[0])
        compact = _compact_recent_history(history, full_last=8, summary_prev=10)
        self.assertEqual(len(compact), 14)
        self.assertIn('earlier turn truncated', compact[0]['output'])
        self.assertEqual(len(compact[-1]['output']), 1000)

    def test_validate_variant_patch_blocks_hint_comments_and_ast_excluded_methods(self):
        from rsi.expansion.pipeline import (
            _changed_lines_by_file,
            _enclosing_symbols_in_source,
            validate_variant_patch,
        )

        # 1. Hint comment leakage gate
        patch_with_hint = (
            'diff --git a/src/mod.py b/src/mod.py\n'
            '--- a/src/mod.py\n+++ b/src/mod.py\n'
            '@@ -1,3 +1,4 @@\n'
            ' def foo():\n'
            '+    # BUG: intentionally broken combinator\n'
            '-    return 1\n'
            '+    return 2\n'
        )
        gates = validate_variant_patch(patch_with_hint, [])
        self.assertIn('bug_hint_comment_in_patch', gates)

        # 2. AST enclosing method detection catches excluded method even when git hunk header shows outer class
        src = (
            'class Option:\n'
            '    def get_help_extra(self):\n'
            '        a = 1\n'
            '        b = 2\n'
            '        return f"[{a}]"\n'
            '    def other_method(self):\n'
            '        return 0\n'
        )
        patch_class_header = (
            'diff --git a/src/click/core.py b/src/click/core.py\n'
            '--- a/src/click/core.py\n+++ b/src/click/core.py\n'
            '@@ -3,3 +3,3 @@ class Option:\n'
            '         a = 1\n'
            '         b = 2\n'
            '-        return f"({a})"\n'
            '+        return f"[{a}]"\n'
        )
        by_file = _changed_lines_by_file(patch_class_header)
        self.assertEqual(by_file, {'src/click/core.py': {5}})
        syms = _enclosing_symbols_in_source(src, by_file['src/click/core.py'], path='src/click/core.py')
        self.assertEqual(syms, {'get_help_extra'})
        gates2 = validate_variant_patch(
            patch_class_header,
            ['src/click/core.py'],
            excluded_symbols=['Option.get_help_extra'],
            allow_same_file=True,
            touched_symbols_by_file={'src/click/core.py': sorted(syms)},
        )
        self.assertIn('overlaps_excluded_symbols:get_help_extra', gates2)

    def test_variant_problem_statement_strips_boilerplate_from_task_query(self):
        from rsi.expansion.pipeline import _build_variant_texts
        from rsi.skills.repository_skill import task_query

        bug_out = (
            'F                                                                        [100%]\n'
            '=================================== FAILURES ===================================\n'
            '_________________________ test_undefined_magic_methods _________________________\n'
            'test/core/templaters/jinja_test.py:1817: in test_undefined_magic_methods\n'
            '    assert ud != ud\n'
            'E   assert Undefined != Undefined\n'
            '=========================== short test summary info ============================\n'
            'FAILED test/core/templaters/jinja_test.py::test_undefined_magic_methods\n'
            '1 failed in 0.06s\n'
            'BUG_RC=1\n'
        )
        ps, prompt = _build_variant_texts(
            'sqlfluff/sqlfluff',
            'Undefined placeholder objects fail inequality checks when compared in Jinja templates.',
            ['test/core/templaters/jinja_test.py::test_undefined_magic_methods'],
            bug_out,
        )
        variant = {'prompt': prompt, 'instance': {'repo': 'sqlfluff/sqlfluff', 'problem_statement': ps}}
        q = task_query(variant)
        self.assertIn('Undefined placeholder objects fail inequality checks', q)
        self.assertIn('test_undefined_magic_methods', q)
        for noise in ('testbed', 'evaluator', 'grading', 'restores', 'BUG_RC', 'FAILURES'):
            self.assertNotIn(noise, q)
        # Solver prompt still keeps the /testbed production-code reminder
        self.assertIn('/testbed', prompt)
        self.assertIn('without modifying test files', prompt)

    def test_bullet_validation_blocks_analyzer_tools_and_test_names(self):
        self.assertEqual(validate_skill_bullet('- **Rule:** when fixing parsers, preserve boundaries.'), [])
        self.assertTrue(any('analyzer_tool_leakage' in i for i in validate_skill_bullet('- **Bad:** call run_probe first.')))
        self.assertTrue(any('hidden_test_name_leakage' in i for i in validate_skill_bullet('- **Bad:** satisfy test_hidden_case.')))

    def test_three_way_non_injection_diagnosis(self):
        # Multiple blocks share source_path='SKILL.md'; diagnosis MUST isolate by exact block unit_id!
        r_cur = {
            'candidates': [
                {'unit_id': 'u-other', 'source_path': 'SKILL.md', 'bm25_score': 15.0, 'status': 'selected'},
                {'unit_id': 'u1', 'source_path': 'SKILL.md', 'bm25_score': 9.1, 'status': 'skipped:irrelevant'},
            ],
            'curator_excluded_ids': ['u1'], 'budget_skipped_ids': [], 'skipped': [],
        }
        self.assertEqual(diagnose_non_injection('SKILL.md', r_cur, unit_id='u1')['reason'], 'curator_excluded')

        r_bud = {
            'candidates': [
                {'unit_id': 'u-other', 'source_path': 'SKILL.md', 'bm25_score': 15.0, 'status': 'selected'},
                {'unit_id': 'u1', 'source_path': 'SKILL.md', 'bm25_score': 8.2, 'status': 'skipped:block_over_budget'},
            ],
            'curator_excluded_ids': [], 'budget_skipped_ids': ['u1'], 'skipped': [],
        }
        self.assertEqual(diagnose_non_injection('SKILL.md', r_bud, unit_id='u1')['reason'], 'budget_skipped')

        r_miss = {
            'candidates': [{'unit_id': 'u1', 'source_path': 'SKILL.md', 'bm25_score': 1.2, 'status': 'below_score_floor'}],
            'curator_excluded_ids': [], 'budget_skipped_ids': [], 'skipped': [],
            'retrieval': {'min_score_floor': 5.0},
        }
        diag = diagnose_non_injection('SKILL.md', r_miss, unit_id='u1')
        self.assertEqual(diag['reason'], 'recall_miss')
        self.assertEqual(diag['bm25_scores'], [1.2])


class RepositoryRunnerExpansionTests(unittest.TestCase):
    def _run(self, tmp, tasks, cfg, *, evolve_changes=None, hooks=None, resume=False, output=None):
        out_dir = output or (Path(tmp) / 'run')
        fake_evolve = lambda *a, **kw: {
            'changes': dict(evolve_changes or {}), 'reason': 'base evolve',
            'completion': 'complete' if evolve_changes else 'no_changes',
            'evidence_rollouts': [0] if evolve_changes else [], 'changelog': [], 'model_changelog': [],
        }
        with patch('rsi.agent.repository_runner.route_task', side_effect=_fake_route), \
             patch('rsi.agent.repository_runner.run_group', side_effect=_fake_group_with_failure), \
             patch('rsi.agent.repository_runner.evolve_skill', side_effect=fake_evolve):
            reports = run_repository_experiment(
                tasks, cfg, out_dir, resume=resume,
                model_factory=lambda _: None, backend_factory=lambda *a: None,
                expansion_hooks=hooks,
            )
        return out_dir, reports

    def test_default_off_keeps_behavior_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, reports = self._run(tmp, [_task('pallets/click', 't1')], _exp_config(mode=None))
            self.assertFalse(reports[0]['success'])
            self.assertFalse((out / 't1' / 'expansion').exists())
            upd = read_json(out / 't1' / 'update.json')
            self.assertNotIn('expansion', upd)

    def test_mech_direct_commits_card_without_altering_task_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            hooks = {'model_call': lambda s, u: _m0_json()}
            out, reports = self._run(tmp, [_task('pallets/click', 't1')], _exp_config(mode='mech_direct'), hooks=hooks)
            # Formal task grade remains False (practice never rewrites real task score).
            self.assertFalse(reports[0]['success'])
            upd = read_json(out / 't1' / 'update.json')
            self.assertTrue(upd['accepted'])
            self.assertEqual(upd['decision'], 'mech_direct_proposed')
            self.assertEqual(upd['expansion']['decision'], 'mech_direct_proposed')
            ver = upd['after_skill_version']
            repo_store_dir = next((out / 'repository-skills').glob('*/store/versions/' + ver))
            files = read_skill_directory(repo_store_dir, directory_schema=1)
            # Block-level mode writes a single bullet block into SKILL.md (no references/mech-*.md bloat)
            self.assertEqual(upd['expansion']['block_source_path'], 'SKILL.md')
            self.assertIn(upd['expansion']['bullet'], files['SKILL.md'])
            self.assertFalse(any(p.startswith('references/mech-') for p in files))

    def test_mech_practice_trigger_revision_and_resume_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = {'induce_or_revise': 0, 'solve': 0}

            def fake_model(sys_p, user_p):
                calls['induce_or_revise'] += 1
                return _m0_json() if calls['induce_or_revise'] == 1 else _m1_json('trigger')

            m1_bullet = json.loads(_m1_json('trigger'))['candidate_skill_bullet']

            def fake_solve(variant, tpool, cskill, sdir):
                calls['solve'] += 1
                # Verify real pool was NOT mutated before commit: temp pool is under expansion/
                self.assertIn('expansion', str(tpool.root))
                if calls['solve'] == 1:
                    return {
                        'resolved': True, 'status': 'Submitted', 'artifact': '',
                        'context_text': '# Core\n(M0 missed by BM25)\n',
                        'receipt': {'candidates': [], 'curator_excluded_ids': [], 'budget_skipped_ids': []},
                        'route_id': 'practice-route-1', 'test_output': '',
                    }
                return {
                    'resolved': True, 'status': 'Submitted', 'artifact': '',
                    'context_text': f'# Core\n{m1_bullet}\n',
                    'receipt': {'candidates': [], 'curator_excluded_ids': [], 'budget_skipped_ids': []},
                    'route_id': 'practice-route-2', 'test_output': '',
                }

            hooks = {'model_call': fake_model, 'diverge_fn': _fake_diverge, 'solve_variant_fn': fake_solve}
            cfg = _exp_config(mode='mech_practice')
            tasks = [_task('pallets/click', 't1'), _task('pallets/click', 't2')]

            # Run t1 only first, then simulate resume with [t1, t2] — t1 MUST NOT re-expand!
            out_dir = Path(tmp) / 'run'
            # Fail t2's route on first pass so t1 commits and t2 is interrupted
            route_calls = {'n': 0}
            def flaky_route(task_arg, pool, seed_files, skill, config_arg, folder, **kwargs):
                route_calls['n'] += 1
                if task_arg['id'] == 't2' and route_calls['n'] == 2:
                    raise RuntimeError('simulated crash on t2')
                return _fake_route(task_arg, pool, seed_files, skill, config_arg, folder, **kwargs)

            fake_evolve = lambda *a, **kw: {
                'changes': {}, 'reason': 'none', 'completion': 'no_changes',
                'evidence_rollouts': [], 'changelog': [], 'model_changelog': [],
            }
            with patch('rsi.agent.repository_runner.route_task', side_effect=flaky_route), \
                 patch('rsi.agent.repository_runner.run_group', side_effect=_fake_group_with_failure), \
                 patch('rsi.agent.repository_runner.evolve_skill', side_effect=fake_evolve), \
                 self.assertRaisesRegex(RuntimeError, 'simulated crash on t2'):
                run_repository_experiment(tasks, cfg, out_dir, model_factory=lambda _: None,
                                          backend_factory=lambda *a: None, expansion_hooks=hooks)

            upd1 = read_json(out_dir / 't1' / 'update.json')
            self.assertEqual(upd1['decision'], 'trigger_revised_accepted')
            self.assertEqual(upd1['expansion']['route_id'], 'practice-route-1')
            self.assertEqual(upd1['expansion']['retest_route_id'], 'practice-route-2')
            calls_after_t1 = dict(calls)

            # Remove uncommitted t2 folder and resume cleanly
            shutil.rmtree(out_dir / 't2')
            calls_t2 = {'induce_or_revise': 0}
            def fake_model_t2(sys_p, user_p):
                calls_t2['induce_or_revise'] += 1
                return _m0_json()

            m0_bullet = json.loads(_m0_json())['candidate_skill_bullet']
            def fake_solve_t2(variant, tpool, cskill, sdir):
                return {
                    'resolved': True, 'status': 'Submitted', 'artifact': '',
                    'context_text': f'# Core\n{m0_bullet}\n',
                    'receipt': {'candidates': []}, 'route_id': 'practice-route-t2', 'test_output': '',
                }

            hooks2 = {'model_call': fake_model_t2, 'diverge_fn': _fake_diverge, 'solve_variant_fn': fake_solve_t2}
            with patch('rsi.agent.repository_runner.route_task', side_effect=_fake_route), \
                 patch('rsi.agent.repository_runner.run_group', side_effect=_fake_group_with_failure), \
                 patch('rsi.agent.repository_runner.evolve_skill', side_effect=fake_evolve):
                reports = run_repository_experiment(tasks, cfg, out_dir, resume=True,
                                                    model_factory=lambda _: None, backend_factory=lambda *a: None,
                                                    expansion_hooks=hooks2)
            self.assertEqual([r['task_id'] for r in reports], ['t1', 't2'])
            # t1 was NOT re-expanded; t2 expanded once and kept M0 compatible
            self.assertEqual(calls, calls_after_t1)
            self.assertEqual(calls_t2['induce_or_revise'], 1)
            upd2 = read_json(out_dir / 't2' / 'update.json')
            self.assertEqual(upd2['decision'], 'kept_compatible')

    def test_mech_practice_rejection_preserves_validated_base_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            m0_bullet = json.loads(_m0_json())['candidate_skill_bullet']
            base_card = '# Existing rule\n\nApplies when: parsing options\n\n- **Keep base rule:** preserve defaults.\n'
            hooks = {
                'model_call': lambda s, u: _m0_json() if 'residual' not in s.lower() else _m1_json('residual'),
                'diverge_fn': _fake_diverge,
                'solve_variant_fn': lambda v, tp, cs, sd: {
                    'resolved': False, 'status': 'Submitted', 'artifact': 'bad',
                    'context_text': f'# Core\n{m0_bullet}\n',
                    'receipt': {'candidates': []}, 'route_id': 'r-fail', 'test_output': 'AssertionError: mismatch',
                },
            }
            out, _ = self._run(
                tmp, [_task('pallets/click', 't1')], _exp_config(mode='mech_practice'),
                evolve_changes={'references/existing-rule.md': base_card}, hooks=hooks,
            )
            upd = read_json(out / 't1' / 'update.json')
            # Expansion was rejected, YET the validated base evolve_skill update is preserved!
            self.assertEqual(upd['expansion']['decision'], 'rejected_after_residual_revision')
            self.assertTrue(upd['accepted'])
            ver = upd['after_skill_version']
            repo_store_dir = next((out / 'repository-skills').glob('*/store/versions/' + ver))
            files = read_skill_directory(repo_store_dir, directory_schema=1)
            self.assertIn('references/existing-rule.md', files)
            self.assertNotIn(m0_bullet, files['SKILL.md'])

    def test_mech_practice_curator_excluded_and_harness_infra_skip(self):
        from rsi.expansion.mechanism import find_block_unit_id
        with tempfile.TemporaryDirectory() as tmp:
            m0_bullet = json.loads(_m0_json())['candidate_skill_bullet']
            # Case 1: curator_excluded by exact block unit_id does NOT revise trigger
            def solve_cur(v, tp, cs, sd):
                uid = find_block_unit_id(tp, 'pallets/click', m0_bullet)
                self.assertIsNotNone(uid)
                return {
                    'resolved': False, 'status': 'Submitted', 'artifact': '',
                    'context_text': '# Core only\n',
                    'receipt': {
                        'candidates': [{'unit_id': uid, 'source_path': 'SKILL.md', 'bm25_score': 9.0, 'status': 'skipped:irrelevant'}],
                        'curator_excluded_ids': [uid], 'budget_skipped_ids': [], 'skipped': [],
                        'retrieval': {'min_score_floor': 6.0},
                    },
                    'route_id': 'r-cur', 'test_output': '',
                }
            hooks_cur = {'model_call': lambda s, u: _m0_json(), 'diverge_fn': _fake_diverge, 'solve_variant_fn': solve_cur}
            out1, _ = self._run(tmp, [_task('pallets/click', 't-cur')], _exp_config(mode='mech_practice'),
                                hooks=hooks_cur, output=Path(tmp) / 'run1')
            exp1 = read_json(out1 / 't-cur' / 'update.json')['expansion']
            self.assertEqual(exp1['decision'], 'curator_excluded')
            self.assertEqual(exp1['block_routing']['bm25_score'], 9.0)

            # Case 2: harness ERROR: not found -> infra_skip (does NOT revise rule)
            hooks_inf = {
                'model_call': lambda s, u: _m0_json(),
                'diverge_fn': _fake_diverge,
                'solve_variant_fn': lambda v, tp, cs, sd: {
                    'resolved': False, 'status': 'Submitted', 'artifact': '',
                    'context_text': m0_bullet,
                    'receipt': {'candidates': []}, 'route_id': 'r-inf',
                    'test_output': 'no tests ran in 0.04s\nERROR: not found: tests/test_fake.py::test_x\n',
                },
            }
            out2, _ = self._run(tmp, [_task('pallets/click', 't-inf')], _exp_config(mode='mech_practice'),
                                hooks=hooks_inf, output=Path(tmp) / 'run2')
            self.assertEqual(read_json(out2 / 't-inf' / 'update.json')['expansion']['decision'], 'infra_skip')


if __name__ == '__main__':
    unittest.main()
