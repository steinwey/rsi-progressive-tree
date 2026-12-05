"""Tests for progressive_tree.failure_pipeline: trace2skill_first (Trace2Skill PASS -> M0 -> verify -> M0/M1)."""
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.core.common import read_json, write_json
from rsi.core.config import load_config
from rsi.expansion.tree_learning import (
    _select_failure_rollouts,
    run_progressive_asymmetric,
)
from rsi.skills.progressive_tree import load_tree, settings as progressive_settings
from rsi.skills.trace2skill.pipeline import evolve_skill
from test_core_baseline import test_config


M0_ACTION = 'preserve_explicit_priority'
M1_ACTION = 'merge_defaults_under_explicit_priority'
M0_BULLET = '- **Preserve explicit config priority:** when merging layered config, apply explicit file values after environment defaults.'
M1_BULLET = '- **Preserve explicit config priority with defaults:** when merging layered config, keep base defaults and overlay explicit file values on top.'


def _general_seed(path: Path):
    document = {
        'schema': 1,
        'id': 'general-python-swe-test',
        'root': 'l0-root',
        'nodes': {
            'l0-root': {
                'level': 0, 'kind': 'contract', 'title': 'General Python SWE workflow',
                'summary': 'Inspect repository layout and tests before editing.',
                'body': 'NODE_BODY l0-root\nRun rsi-tree show before editing.',
                'children': ['l1-repo-layout'],
            },
            'l1-repo-layout': {
                'level': 1, 'kind': 'check', 'node_role': 'infra_probe',
                'title': 'Inspect repository layout',
                'summary': 'Check source root layout.',
                'body': 'NODE_BODY l1-repo-layout',
                'check_command': 'check-layout',
                'outcomes': [
                    {'observation': 'src', 'child': 'l2-layout', 'match': r'(?m)^layout=src\s*$'},
                    {'observation': 'flat', 'child': 'l2-flat', 'match': r'(?m)^layout=flat\s*$'},
                ],
                'children': ['l2-layout', 'l2-flat'],
            },
            'l2-layout': {
                'level': 2, 'kind': 'skill', 'title': 'Layout note',
                'summary': 'Standard layout note.',
                'premise': 'Repository uses src layout.',
                'operation': 'NODE_BODY l2-layout\nInspect src/ before editing.',
                'verification': 'Run pytest.',
            },
            'l2-flat': {
                'level': 2, 'kind': 'skill', 'title': 'Flat layout note',
                'summary': 'Flat package layout note.',
                'premise': 'Repository uses flat package layout.',
                'operation': 'NODE_BODY l2-flat\nInspect root package before editing.',
                'verification': 'Run pytest.',
            },
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')


def _summary_module():
    path = ROOT / 'scripts' / 'summarize_progressive_runs.py'
    spec = importlib.util.spec_from_file_location('summarize_progressive_t2s_first', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_config(tree_path: Path, *, failure_pipeline='trace2skill_first', max_failure_rollouts=None):
    cfg = test_config()
    cfg['expansion'] = {'mode': 'off', 'asymmetric': 'B', 'max_diverge_turns': 8,
                        'allow_same_file': True, 'max_retests': 1, 'max_variants_per_task': 1}
    cfg['progressive_tree'] = {
        'enabled': True,
        'tree': str(tree_path),
        'open_root_expansion': True,
        'success_to_tree': True,
        'failure_pipeline': failure_pipeline,
        'max_failure_rollouts': max_failure_rollouts,
        'routes': {'enabled': True, 'min_group': 2, 'max_root_leaves': 8, 'max_route_leaves': 12},
    }
    return cfg


def _make_task():
    return {
        'id': 'task-config-001',
        'benchmark': 'debug',
        'repo': 'demo/repo',
        'prompt': 'Fix config priority regression when explicit file overrides env defaults.',
    }


def _make_rollouts_and_scores():
    results = [
        {'rollout': 0, 'artifact': '', 'status': 'Submitted', 'commands': [], 'messages': []},
        {'rollout': 1, 'artifact': 'diff --git a/pkg/cfg.py b/pkg/cfg.py\n--- a/pkg/cfg.py\n+++ b/pkg/cfg.py\n@@ -1 +1 @@\n-x=1\n+x=2\n',
         'status': 'Submitted', 'commands': [], 'messages': []},
        {'rollout': 2, 'artifact': 'diff --git a/pkg/env.py b/pkg/env.py\n--- a/pkg/env.py\n+++ b/pkg/env.py\n@@ -1 +1 @@\n-y=1\n+y=2\n',
         'status': 'Submitted', 'commands': [], 'messages': []},
    ]
    scores = {
        0: {'rollout': 0, 'graded': True, 'success': False},
        1: {'rollout': 1, 'graded': True, 'success': False},
        2: {'rollout': 2, 'graded': True, 'success': False},
    }
    supervision = {
        'schema': 2,
        'task_id': 'task-config-001',
        'routes': [
            {'rollout': r['rollout'], 'graded': True, 'success': False}
            for r in results
        ],
    }
    return results, scores, supervision


def _make_skill(skill_dir: Path):
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / 'SKILL.md').write_text('---\nname: demo\ndescription: demo\n---\n\n# Demo\n', encoding='utf-8')
    return skill_dir


def _fake_model_factory(captured_induce_evidence, *, m1_bullet=M1_BULLET):
    """Deterministic Model mock for induce_mechanism, local generate_variant, and revise_mechanism_rule."""
    class _FakeModel:
        def __init__(self, cfg):
            self.cfg = cfg

        def query(self, messages):
            sys_msg = messages[0].get('content', '') if messages else ''
            user_msg = messages[-1].get('content', '') if messages else ''
            if 'PROGRESSIVE_VARIANT_REQUEST' in sys_msg:
                content = json.dumps({
                    'action': M0_ACTION,
                    'prompt': 'Fix layered config merge in another module.',
                    'issue_description': 'Layered config drops explicit priority.',
                })
            elif 'residual refinement (M0 -> M1)' in sys_msg:
                content = json.dumps({
                    'trigger_conditions': 'When merging explicit file settings with environment defaults.',
                    'applicability_boundary': 'Applies to layered configuration loaders with override precedence.',
                    'candidate_skill_bullet': m1_bullet,
                    'revision_reason': 'Clarified merging base defaults while preserving explicit priority.',
                })
            else:
                captured_induce_evidence.append(json.loads(user_msg))
                content = json.dumps({
                    'category': 'config-precedence',
                    'facet': 'config',
                    'secondary_facet': 'state',
                    'trigger_conditions': 'When loading layered configuration from files and environment variables.',
                    'anti_pattern': 'Overwriting explicit file values with environment defaults.',
                    'invariant_behavior': 'Keep explicit file values ahead of environment defaults.',
                    'check': 'Verify file-over-env precedence with a targeted test.',
                    'applicability_boundary': 'Applies whenever configuration sources are merged by precedence.',
                    'candidate_skill_bullet': M0_BULLET,
                    'search_hints': ['config', 'priority', 'override'],
                    'excluded_symbols': ['load_cfg'],
                })
            return {'content': content, 'usage': {'input_tokens': 10, 'output_tokens': 10}}

    return _FakeModel


def _make_solve_result(*, opened: bool, action_matched: bool, tests_status: str,
                       tests_reason: str = None, mechanism=None, cheat: bool = False):
    leaf_id = f'l2-{mechanism.mechanism_id}' if mechanism else 'l2-mech-dummy'
    action_cmd = M1_ACTION if (mechanism and M1_ACTION in mechanism.candidate_skill_bullet) else M0_ACTION
    nav_events = []
    disclosures = []
    if opened:
        nav_events.append({'sequence': 1, 'kind': 'show', 'command': 'rsi-tree show', 'output': 'children: ...', 'returncode': 0})
        nav_events.append({'sequence': 2, 'kind': 'expand', 'command': f'rsi-tree expand {leaf_id}', 'output': 'NODE_BODY',
                           'returncode': 0, 'workspace_baseline_status': 'captured', 'workspace_baseline': ''})
        disclosures.append({'leaf_id': leaf_id, 'version': 'v1', 'sequence': 2, 'status': 'supported', 'natural': True})
        if action_matched:
            nav_events.append({'sequence': 3, 'kind': 'command', 'command': action_cmd, 'output': 'ok', 'returncode': 0})
    else:
        nav_events.append({'sequence': 1, 'kind': 'command', 'command': 'pytest', 'output': 'ok', 'returncode': 0})
    support = {'status': 'supported', 'reason': 'opened_naturally'} if opened else {
        'status': 'unsupported',
        'reason': 'body_visible_before_expand' if cheat else 'leaf_not_opened',
    }
    if tests_status == 'supported':
        grade = {'resolved': True, 'success': True, 'checked_behavior': True,
                 'reason': tests_reason or 'distinguishing_tests_passed'}
    elif tests_status == 'unsupported':
        grade = {'resolved': False, 'success': False, 'checked_behavior': True,
                 'reason': tests_reason or 'target_assertion_persists'}
    else:
        grade = {'resolved': False, 'success': False, 'checked_behavior': False,
                 'reason': tests_reason or 'grade_timeout'}
    return {
        'resolved': grade['resolved'],
        'status': 'Submitted',
        'skipped_solver': False,
        'artifact': (
            'diff --git a/other.py b/other.py\n--- a/other.py\n+++ b/other.py\n'
            '@@ -1 +1 @@\n-priority = env_default()\n+priority = merge_explicit_file_over_env()\n'
            if action_matched else ''
        ),
        'trajectory': {'tree_navigation': nav_events},
        'test_output': 'FAILED test_other_cfg - AssertionError: priority mismatch',
        'context_text': '',
        'receipt': None,
        'route_id': None,
        'usage': {'calls': 1, 'input_tokens': 20, 'output_tokens': 20},
        'verification': {
            'opened_naturally': opened and not cheat,
            'leaf_read': opened,
            'support': support,
            'target_leaf_id': leaf_id,
            'target_version': 'v1',
            'opened_leaf_id': leaf_id if opened else None,
            'opened_version': 'v1' if opened else None,
            'disclosures': disclosures,
        },
        'grade': grade,
    }


def _make_fake_evolve(*, pass_rollouts, calls_log, write_diag_patch=True):
    def fake_evolve(task, results, skill, config, model_factory=None, *, folder, supervision,
                    prepared_evidence, analyze_rollouts=None, skip_editor=False):
        calls_log.append({
            'folder': str(folder),
            'analyze_rollouts': list(analyze_rollouts or []),
            'skip_editor': skip_editor,
        })
        t2s = Path(folder) / 'trace2skill'
        t2s.mkdir(parents=True, exist_ok=True)
        editor_records = []
        for rid in pass_rollouts:
            rdir = t2s / f'rollout-{rid}'
            rdir.mkdir(parents=True, exist_ok=True)
            report_path = rdir / 'analysis_report.md'
            report_path.write_text(
                f'# Root Cause (rollout-{rid})\nExplicit file config priority was overwritten by env defaults.\n',
                encoding='utf-8',
            )
            if write_diag_patch:
                (rdir / 'diagnostic-final.patch').write_text(
                    'diff --git a/pkg/loader.py b/pkg/loader.py\n--- a/pkg/loader.py\n+++ b/pkg/loader.py\n@@ -1 +1 @@\n-env_first()\n+file_first()\n',
                    encoding='utf-8',
                )
            editor_records.append({
                'record_source': 'error',
                'instance_id': f"{task['id']}:rollout-{rid}",
                'source_file': str(report_path),
                'items': [{
                    'type': 'failure_memory',
                    'title': 'Preserve explicit file priority',
                    'description': 'When merging file and env configuration.',
                    'content': 'Keep explicit file config keys ahead of environment defaults.',
                }],
            })
        write_json(t2s / 'editor-records.json', editor_records)
        write_json(t2s / 'failure-filter-summary.json', {
            'reports_passed_to_skill_editor': len(editor_records),
            'accepted_reports': len(editor_records),
            'statuses': {'PASS': len(editor_records), 'FAIL': max(0, len(analyze_rollouts or []) - len(editor_records))},
        })
        return {
            'changes': {},
            'reason': f'Analysis-only: {len(editor_records)} actionable record(s)',
            'evidence_rollouts': list(analyze_rollouts or []),
            'editor_records': editor_records,
            'changelog': [],
            'model_changelog': [],
            'completion': 'analysis_only' if skip_editor else 'complete',
            'method': 'trace2skill',
        }
    return fake_evolve


class Trace2SkillFirstConfigTests(unittest.TestCase):
    def test_settings_validation_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree_path = Path(tmp) / 'seed.yaml'
            _general_seed(tree_path)

            cfg = {'progressive_tree': {'enabled': True, 'tree': str(tree_path)}}
            parsed = progressive_settings(cfg)
            self.assertEqual(parsed['failure_pipeline'], 'diverge_first')
            self.assertIsNone(parsed['max_failure_rollouts'])

            cfg_t2s = {'progressive_tree': {'enabled': True, 'tree': str(tree_path),
                                            'failure_pipeline': 'trace2skill_first',
                                            'max_failure_rollouts': 2}}
            parsed_t2s = progressive_settings(cfg_t2s)
            self.assertEqual(parsed_t2s['failure_pipeline'], 'trace2skill_first')
            self.assertEqual(parsed_t2s['max_failure_rollouts'], 2)

            with self.assertRaises(ValueError):
                progressive_settings({'progressive_tree': {'enabled': True, 'tree': str(tree_path),
                                                           'failure_pipeline': 'bogus'}})
            with self.assertRaises(ValueError):
                progressive_settings({'progressive_tree': {'enabled': True, 'tree': str(tree_path),
                                                           'max_failure_rollouts': 0}})
            with self.assertRaises(ValueError):
                progressive_settings({'progressive_tree': {'enabled': True, 'tree': str(tree_path),
                                                           'max_failure_rollouts': True}})
            with self.assertRaises(ValueError):
                progressive_settings({'progressive_tree': {'enabled': False,
                                                           'failure_pipeline': 'trace2skill_first'}})

    def test_general_config_enables_trace2skill_first_full_rollouts(self):
        loaded = load_config(ROOT / 'configs' / 'agent' / 'progressive-g4-general-fallback-b.yaml')
        pt = loaded['progressive_tree']
        self.assertEqual(pt['failure_pipeline'], 'trace2skill_first')
        self.assertIsNone(pt['max_failure_rollouts'])

    def test_select_failure_rollouts_full_by_default_and_patch_first_when_capped(self):
        results, _, _ = _make_rollouts_and_scores()
        self.assertEqual(_select_failure_rollouts([2, 0, 1], results, max_rollouts=None), [0, 1, 2])
        self.assertEqual(_select_failure_rollouts([0, 1, 2], results, max_rollouts=2), [1, 2])
        self.assertEqual(_select_failure_rollouts([0, 1, 2], results, max_rollouts=1), [1])


class Trace2SkillSkipEditorTests(unittest.TestCase):
    def test_evolve_skill_skip_editor_never_invokes_skill_editor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill = _make_skill(root / 'skill')
            folder = root / 'run'
            folder.mkdir()
            cfg = test_config()
            task = {'id': 't-skip', 'benchmark': 'math', 'prompt': 'Solve 1+1.'}
            results = [{'rollout': 0, 'artifact': '2', 'status': 'Submitted', 'messages': []}]
            supervision = {
                'schema': 2, 'task_id': 't-skip',
                'routes': [{'rollout': 0, 'graded': True, 'success': True,
                            'artifact_sha256': __import__('hashlib').sha256(b'2').hexdigest()}],
            }

            class _StubClient:
                def __init__(self, role_cfg, path, mf, dl, abort_event=None):
                    self.role_cfg = role_cfg
                    self.path = path

                def chat(self, messages):
                    return '## Success Memory Items\n- **Check arithmetic:** verify addition.\n'

                def stats(self):
                    return {'calls': 1, 'input_tokens': 5, 'output_tokens': 5, 'reasoning_tokens': 0, 'cost_usd': 0.0}

            combined_called = []

            class _ForbiddenCombined:
                def __init__(self, *args, **kwargs):
                    combined_called.append(True)

            from rsi.skills.trace2skill.upstream import load as real_load
            real_loaded = list(real_load())
            real_loaded[5] = _ForbiddenCombined

            with patch('rsi.skills.trace2skill.pipeline.RecordedClient', _StubClient), \
                 patch('rsi.skills.trace2skill.pipeline.load', return_value=tuple(real_loaded)), \
                 patch('rsi.skills.trace2skill.pipeline.filter_for_editor', side_effect=lambda recs, ctx, out: recs):
                proposal = evolve_skill(
                    task, results, skill, cfg, folder=folder, supervision=supervision,
                    prepared_evidence=([], []), analyze_rollouts=[0], skip_editor=True,
                )
            self.assertEqual(combined_called, [])
            self.assertEqual(proposal['completion'], 'analysis_only')
            self.assertEqual(proposal['changes'], {})
            self.assertTrue((folder / 'trace2skill' / 'editor-records.json').is_file())


class Trace2SkillFirstPipelineTests(unittest.TestCase):
    def test_branch_a_three_evidence_pass_writes_cross_path_verified_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _general_seed(tree_path)
            skill = _make_skill(root / 'skill')
            output = root / 'out'
            folder = output / 'task-config-001'
            folder.mkdir(parents=True)
            cfg = _make_config(tree_path)
            task = _make_task()
            results, scores, supervision = _make_rollouts_and_scores()

            evolve_calls = []
            induce_evidences = []
            fake_evolve = _make_fake_evolve(pass_rollouts=[1], calls_log=evolve_calls)
            fake_mf = _fake_model_factory(induce_evidences)

            def fake_solve(config, skill_dir, mechanism, variant, solve_dir, mf, bf, tp):
                return _make_solve_result(opened=True, action_matched=True, tests_status='supported', mechanism=mechanism)

            with patch('rsi.expansion.tree_learning._solve_open_root', side_effect=fake_solve):
                proposal, tree_result = run_progressive_asymmetric(
                    task, results, scores, skill, cfg, folder, output,
                    model_factory=fake_mf, backend_factory=None, supervision=supervision,
                    prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                    accepted_leaves={},
                )

            self.assertEqual(len(evolve_calls), 1)
            self.assertEqual(evolve_calls[0]['analyze_rollouts'], [0, 1, 2])
            self.assertTrue(evolve_calls[0]['skip_editor'])
            self.assertEqual(len(induce_evidences), 1)
            self.assertIn('Root Cause (rollout-1)', induce_evidences[0]['analysis_report'])
            self.assertIn('file_first()', induce_evidences[0]['passing_patch'])
            self.assertIn('pkg/loader.py', induce_evidences[0]['changed_files'])

            self.assertTrue(tree_result['accepted'])
            self.assertEqual(tree_result['decision'], 'open_leaf_accepted')
            self.assertEqual(proposal['changes'], {})
            loaded = load_tree(output / 'trees' / 'versions' / f"{tree_result['version']}.yaml")
            leaf = loaded.nodes[tree_result['leaf']['leaf_id']]
            self.assertFalse(leaf.calibration['provisional'])
            self.assertTrue(leaf.calibration['cross_path_verified'])
            self.assertTrue(leaf.provenance['origin_pass'])
            self.assertEqual(leaf.provenance['facet'], 'config')

    def test_branch_a_incomplete_variant_falls_back_to_m0_without_second_trace2skill(self):
        for case in ('no_valid_variant', 'grade_unknown', 'variant_solved_without_leaf', 'variant_leaf_unopened'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tree_path = root / 'seed.yaml'
                _general_seed(tree_path)
                skill = _make_skill(root / 'skill')
                output = root / 'out'
                folder = output / 'task-config-001'
                folder.mkdir(parents=True)
                cfg = _make_config(tree_path)
                task = _make_task()
                results, scores, supervision = _make_rollouts_and_scores()

                evolve_calls = []
                induce_evidences = []
                fake_evolve = _make_fake_evolve(pass_rollouts=[1], calls_log=evolve_calls)
                fake_mf = _fake_model_factory(induce_evidences)

                if case == 'no_valid_variant':
                    patcher = patch('rsi.expansion.tree_learning.generate_variant',
                                    return_value={'accepted': False, 'reason': 'turn_budget_exhausted'})
                elif case == 'grade_unknown':
                    patcher = patch('rsi.expansion.tree_learning._solve_open_root',
                                    side_effect=lambda c, s, m, v, d, mf, bf, tp: _make_solve_result(
                                        opened=True, action_matched=True, tests_status='unknown', mechanism=m))
                elif case == 'variant_solved_without_leaf':
                    patcher = patch('rsi.expansion.tree_learning._solve_open_root',
                                    side_effect=lambda c, s, m, v, d, mf, bf, tp: _make_solve_result(
                                        opened=False, action_matched=False, tests_status='supported', mechanism=m))
                else:
                    patcher = patch('rsi.expansion.tree_learning._solve_open_root',
                                    side_effect=lambda c, s, m, v, d, mf, bf, tp: _make_solve_result(
                                        opened=False, action_matched=False, tests_status='unsupported', mechanism=m))

                with patcher:
                    _, tree_result = run_progressive_asymmetric(
                        task, results, scores, skill, cfg, folder, output,
                        model_factory=fake_mf, backend_factory=None, supervision=supervision,
                        prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                        accepted_leaves={},
                    )

                self.assertEqual(len(evolve_calls), 1)
                self.assertTrue(tree_result['accepted'])
                self.assertEqual(tree_result['decision'], 'trace2skill_m0_leaf_accepted')
                self.assertEqual(tree_result['fallback_trigger'], case)
                loaded = load_tree(output / 'trees' / 'versions' / f"{tree_result['version']}.yaml")
                leaf = loaded.nodes[tree_result['leaf']['leaf_id']]
                self.assertTrue(leaf.calibration['provisional'])
                self.assertFalse(leaf.calibration['cross_path_verified'])
                self.assertEqual(leaf.provenance['source'], 'trace2skill_pass')
                self.assertEqual(leaf.provenance['fallback_trigger'], case)
                self.assertIn('apply explicit file values', leaf.operation)

    def test_branch_a_variant_failed_after_opening_m0_refines_to_m1_and_writes_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _general_seed(tree_path)
            skill = _make_skill(root / 'skill')
            output = root / 'out'
            folder = output / 'task-config-001'
            folder.mkdir(parents=True)
            cfg = _make_config(tree_path)
            task = _make_task()
            results, scores, supervision = _make_rollouts_and_scores()

            evolve_calls = []
            induce_evidences = []
            solve_calls = []
            fake_evolve = _make_fake_evolve(pass_rollouts=[1], calls_log=evolve_calls)
            fake_mf = _fake_model_factory(induce_evidences)

            def fake_solve(config, skill_dir, mechanism, variant, solve_dir, mf, bf, tp):
                solve_calls.append(mechanism.candidate_skill_bullet)
                return _make_solve_result(opened=True, action_matched=True, tests_status='unsupported',
                                          tests_reason='target_assertion_persists', mechanism=mechanism)

            with patch('rsi.expansion.tree_learning._solve_open_root', side_effect=fake_solve):
                _, tree_result = run_progressive_asymmetric(
                    task, results, scores, skill, cfg, folder, output,
                    model_factory=fake_mf, backend_factory=None, supervision=supervision,
                    prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                    accepted_leaves={},
                )

            self.assertEqual(len(evolve_calls), 1)
            self.assertEqual(len(solve_calls), 1)  # Direct write: no second Docker retest!
            self.assertTrue(tree_result['accepted'])
            self.assertEqual(tree_result['decision'], 'm1_direct_leaf_accepted')
            self.assertEqual(tree_result['revision_mode'], 'direct_write')
            loaded = load_tree(output / 'trees' / 'versions' / f"{tree_result['version']}.yaml")
            leaf = loaded.nodes[tree_result['leaf']['leaf_id']]
            self.assertTrue(leaf.calibration['provisional'])
            self.assertFalse(leaf.calibration['cross_path_verified'])
            self.assertEqual(leaf.provenance['source'], 'trace2skill_m1_direct')
            self.assertIn('keep base defaults and overlay explicit file values', leaf.operation)
            rev = read_json(folder / 'expansion' / 'revision.json')
            self.assertEqual(rev['mode'], 'direct_write')

    def test_branch_b_zero_pass_1a_allows_strict_three_evidence_pass_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _general_seed(tree_path)
            skill = _make_skill(root / 'skill')
            output = root / 'out'
            folder = output / 'task-config-001'
            folder.mkdir(parents=True)
            cfg = _make_config(tree_path)
            task = _make_task()
            results, scores, supervision = _make_rollouts_and_scores()

            evolve_calls = []
            induce_evidences = []
            fake_evolve = _make_fake_evolve(pass_rollouts=[], calls_log=evolve_calls)
            fake_mf = _fake_model_factory(induce_evidences)

            def fake_solve(config, skill_dir, mechanism, variant, solve_dir, mf, bf, tp):
                return _make_solve_result(opened=True, action_matched=True, tests_status='supported', mechanism=mechanism)

            with patch('rsi.expansion.tree_learning._solve_open_root', side_effect=fake_solve):
                _, tree_result = run_progressive_asymmetric(
                    task, results, scores, skill, cfg, folder, output,
                    model_factory=fake_mf, backend_factory=None, supervision=supervision,
                    prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                    accepted_leaves={},
                )

            self.assertEqual(len(evolve_calls), 1)
            self.assertEqual(induce_evidences[0]['analysis_report'], '')
            self.assertTrue(tree_result['accepted'])
            self.assertEqual(tree_result['decision'], 'open_leaf_accepted')
            loaded = load_tree(output / 'trees' / 'versions' / f"{tree_result['version']}.yaml")
            leaf = loaded.nodes[tree_result['leaf']['leaf_id']]
            self.assertFalse(leaf.calibration['provisional'])
            self.assertTrue(leaf.calibration['cross_path_verified'])

    def test_branch_b_zero_pass_1a_forbids_provisional_fallback(self):
        for case in ('no_valid_variant', 'variant_solved_without_leaf'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tree_path = root / 'seed.yaml'
                _general_seed(tree_path)
                skill = _make_skill(root / 'skill')
                output = root / 'out'
                folder = output / 'task-config-001'
                folder.mkdir(parents=True)
                cfg = _make_config(tree_path)
                task = _make_task()
                results, scores, supervision = _make_rollouts_and_scores()

                evolve_calls = []
                induce_evidences = []
                fake_evolve = _make_fake_evolve(pass_rollouts=[], calls_log=evolve_calls)
                fake_mf = _fake_model_factory(induce_evidences)

                if case == 'no_valid_variant':
                    patcher = patch('rsi.expansion.tree_learning.generate_variant',
                                    return_value={'accepted': False, 'reason': 'turn_budget_exhausted'})
                else:
                    patcher = patch('rsi.expansion.tree_learning._solve_open_root',
                                    side_effect=lambda c, s, m, v, d, mf, bf, tp: _make_solve_result(
                                        opened=False, action_matched=False, tests_status='supported', mechanism=m))

                with patcher:
                    _, tree_result = run_progressive_asymmetric(
                        task, results, scores, skill, cfg, folder, output,
                        model_factory=fake_mf, backend_factory=None, supervision=supervision,
                        prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                        accepted_leaves={},
                    )

                self.assertEqual(len(evolve_calls), 1)  # Never calls Trace2Skill a second time
                self.assertFalse(tree_result['accepted'])
                self.assertFalse((output / 'trees' / 'versions').exists())

    def test_branch_b_zero_pass_1a_m1_requires_retest(self):
        for retest_passes in (True, False):
            with self.subTest(retest_passes=retest_passes), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tree_path = root / 'seed.yaml'
                _general_seed(tree_path)
                skill = _make_skill(root / 'skill')
                output = root / 'out'
                folder = output / 'task-config-001'
                folder.mkdir(parents=True)
                cfg = _make_config(tree_path)
                task = _make_task()
                results, scores, supervision = _make_rollouts_and_scores()

                evolve_calls = []
                induce_evidences = []
                solve_calls = []
                fake_evolve = _make_fake_evolve(pass_rollouts=[], calls_log=evolve_calls)
                fake_mf = _fake_model_factory(induce_evidences)

                def fake_solve(config, skill_dir, mechanism, variant, solve_dir, mf, bf, tp):
                    solve_calls.append(Path(solve_dir).name)
                    if len(solve_calls) == 1:
                        return _make_solve_result(opened=True, action_matched=True, tests_status='unsupported',
                                                  tests_reason='target_assertion_persists', mechanism=mechanism)
                    return _make_solve_result(opened=True, action_matched=True,
                                              tests_status='supported' if retest_passes else 'unsupported',
                                              mechanism=mechanism)

                with patch('rsi.expansion.tree_learning._solve_open_root', side_effect=fake_solve):
                    _, tree_result = run_progressive_asymmetric(
                        task, results, scores, skill, cfg, folder, output,
                        model_factory=fake_mf, backend_factory=None, supervision=supervision,
                        prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                        accepted_leaves={},
                    )

                self.assertEqual(solve_calls, ['solve-open', 'retest-m1'])
                if retest_passes:
                    self.assertTrue(tree_result['accepted'])
                    self.assertEqual(tree_result['decision'], 'm1_leaf_accepted')
                    loaded = load_tree(output / 'trees' / 'versions' / f"{tree_result['version']}.yaml")
                    leaf = loaded.nodes[tree_result['leaf']['leaf_id']]
                    self.assertFalse(leaf.calibration['provisional'])
                    self.assertTrue(leaf.calibration['cross_path_verified'])
                    self.assertIn('keep base defaults and overlay explicit file values', leaf.operation)
                else:
                    self.assertFalse(tree_result['accepted'])
                    self.assertEqual(tree_result['decision'], 'verification_rejected')
                    self.assertFalse((output / 'trees' / 'versions').exists())

    def test_summarize_counts_new_trace2skill_first_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'run-t2s'
            (run_dir / 't1').mkdir(parents=True)
            (run_dir / 't2').mkdir(parents=True)
            write_json(run_dir / 'config.json', {'progressive_tree': {'enabled': True, 'allocation': 'complementary'}})
            write_json(run_dir / 'summary.json', [{'task_id': 't1'}, {'task_id': 't2'}])
            write_json(run_dir / 't1' / 'update.json', {'tree_decision': 'trace2skill_m0_leaf_accepted'})
            write_json(run_dir / 't2' / 'update.json', {'tree_decision': 'm1_direct_leaf_accepted'})
            mod = _summary_module()
            summary = mod.summarize_run(run_dir)
            funnel = summary['leaf_funnel']
            self.assertEqual(funnel['trace2skill_m0_leaf_accepted'], 1)
            self.assertEqual(funnel['m1_direct_leaf_accepted'], 1)
            self.assertEqual(funnel['rejected'], 0)
            md = mod.format_markdown([summary])
            self.assertIn('M1 direct', md)
            self.assertIn('T2S M0', md)


if __name__ == '__main__':
    unittest.main()
