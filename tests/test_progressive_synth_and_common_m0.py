"""Tests for 4+1 complementary_synth exploration and cross-rollout common-failure M0 induction."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_group
from rsi.core.common import read_json, write_json
from rsi.core.config import load_config
from rsi.expansion.mechanism import summarize_cross_rollout_failures
from rsi.expansion.tree_learning import run_progressive_asymmetric
from rsi.skills.progressive_tree import (
    assigned_role,
    build_peer_digest,
    exploration_diversity,
    rollout_guide,
    settings as progressive_settings,
    synth_h0_options,
    synthesize_peer_h0,
)
from test_core_baseline import test_config


def _seed_tree(path: Path):
    document = {
        'schema': 1,
        'id': 'synth-test-tree',
        'root': 'l0-root',
        'nodes': {
            'l0-root': {
                'level': 0, 'kind': 'contract', 'title': 'Root workflow',
                'summary': 'Inspect repository before editing.',
                'body': 'NODE_BODY l0-root\nRun rsi-tree show first.',
                'children': ['l1-probe'],
            },
            'l1-probe': {
                'level': 1, 'kind': 'check', 'node_role': 'infra_probe',
                'title': 'Probe layout', 'summary': 'Check layout.',
                'body': 'NODE_BODY l1-probe',
                'check_command': 'check-layout',
                'outcomes': [
                    {'observation': 'src', 'child': 'l2-src', 'match': r'(?m)^layout=src\s*$'},
                    {'observation': 'flat', 'child': 'l2-flat', 'match': r'(?m)^layout=flat\s*$'},
                ],
                'children': ['l2-src', 'l2-flat'],
            },
            'l2-src': {
                'level': 2, 'kind': 'skill', 'title': 'Src layout', 'summary': 'Src layout.',
                'premise': 'Src.', 'operation': 'NODE_BODY l2-src\nInspect src/.', 'verification': 'Run pytest.',
            },
            'l2-flat': {
                'level': 2, 'kind': 'skill', 'title': 'Flat layout', 'summary': 'Flat layout.',
                'premise': 'Flat.', 'operation': 'NODE_BODY l2-flat\nInspect root.', 'verification': 'Run pytest.',
            },
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')


class CrossRolloutCommonFailureTests(unittest.TestCase):
    def test_summarize_cross_rollout_failures_ranks_shared_files_and_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rep0 = root / 'r0' / 'report.json'
            rep1 = root / 'r1' / 'report.json'
            rep2 = root / 'r2' / 'report.json'
            for path, f2p_fail, p2p_fail in [
                (rep0, ['test_a::test_shared'], ['test_reg::test_common', 'test_reg::test_r0_only']),
                (rep1, ['test_a::test_shared'], ['test_reg::test_common']),
                (rep2, ['test_a::test_shared', 'test_a::test_r2_only'], ['test_reg::test_common']),
            ]:
                write_json(path, {'inst-1': {'tests_status': {
                    'FAIL_TO_PASS': {'success': [], 'failure': f2p_fail},
                    'PASS_TO_PASS': {'success': [], 'failure': p2p_fail},
                }}})
                (path.with_name('test_output.txt')).write_text(f'FAILED {f2p_fail[0]}', encoding='utf-8')

            results = [
                {'rollout': 0, 'status': 'Submitted', 'progressive_tree': {'role': 'primary_input'},
                 'artifact': 'diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-a\n+b\n'},
                {'rollout': 1, 'status': 'Submitted', 'progressive_tree': {'role': 'primary_output'},
                 'artifact': 'diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-a\n+c\ndiff --git a/pkg/extra.py b/pkg/extra.py\n--- a/pkg/extra.py\n+++ b/pkg/extra.py\n@@ -1 +1 @@\n-x\n+y\n'},
                {'rollout': 2, 'status': 'LimitsExceeded', 'progressive_tree': {'role': 'competing_sibling'},
                 'artifact': 'diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-a\n+d\n'},
            ]
            scores = {
                0: {'rollout': 0, 'graded': True, 'success': False, 'report': str(rep0)},
                1: {'rollout': 1, 'graded': True, 'success': False, 'report': str(rep1)},
                2: {'rollout': 2, 'graded': True, 'success': False, 'report': str(rep2)},
            }
            pass_records = [
                {'instance_id': 'inst-1:rollout-0', 'items': [{'type': 'failure_cause', 'title': 'Shared root', 'content': 'Always validate inputs.'}]},
                {'instance_id': 'inst-1:rollout-1', 'items': [{'type': 'failure_memory', 'title': 'Shared fix', 'content': 'Check edge case before indexing.'}]},
            ]
            diag_patches = {
                0: 'diff --git a/pkg/fix.py b/pkg/fix.py\n--- a/pkg/fix.py\n+++ b/pkg/fix.py\n@@ -1 +1 @@\n-old\n+new\n',
                1: 'diff --git a/pkg/fix.py b/pkg/fix.py\n--- a/pkg/fix.py\n+++ b/pkg/fix.py\n@@ -1 +1 @@\n-old\n+new2\n',
            }

            summary = summarize_cross_rollout_failures(
                results, scores, root, pass_records=pass_records, diagnostic_patches=diag_patches,
            )
            self.assertEqual(summary['failed_rollout_count'], 3)
            self.assertEqual(summary['nonempty_patch_count'], 3)
            self.assertEqual(summary['shared_changed_files'][0], {'path': 'pkg/core.py', 'rollout_count': 3})
            top_tests = {(item['test'], item['failed_in_rollouts']) for item in summary['recurring_failed_tests'][:2]}
            self.assertEqual(top_tests, {('test_a::test_shared', 3), ('test_reg::test_common', 3)})
            self.assertEqual(len(summary['per_rollout_attempts']), 3)
            self.assertEqual(summary['verified_fix_files'], [{'path': 'pkg/fix.py', 'pass_rollout_count': 2}])
            self.assertEqual(len(summary['verified_pass_lessons']), 2)

    def test_induce_mechanism_receives_cross_rollout_summary_in_both_branches(self):
        for pass_rollouts in ([1, 2], []):
            with self.subTest(pass_rollouts=pass_rollouts), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tree_path = root / 'seed.yaml'
                _seed_tree(tree_path)
                skill = root / 'skill'
                skill.mkdir()
                (skill / 'SKILL.md').write_text('---\nname: d\ndescription: d\n---\n# D\n', encoding='utf-8')
                output = root / 'out'
                folder = output / 't1'
                folder.mkdir(parents=True)
                cfg = test_config()
                cfg['expansion'] = {'mode': 'off', 'asymmetric': 'B', 'max_diverge_turns': 4,
                                    'allow_same_file': True, 'max_retests': 1, 'max_variants_per_task': 1}
                cfg['progressive_tree'] = {
                    'enabled': True, 'tree': str(tree_path), 'open_root_expansion': True,
                    'failure_pipeline': 'trace2skill_first', 'allocation': 'complementary_synth',
                }
                task = {'id': 't1', 'benchmark': 'debug', 'repo': 'demo/r', 'prompt': 'Fix shared bug.'}
                results = [
                    {'rollout': r, 'status': 'Submitted', 'progressive_tree': {'role': 'primary_input'},
                     'artifact': f'diff --git a/pkg/shared.py b/pkg/shared.py\n--- a/pkg/shared.py\n+++ b/pkg/shared.py\n@@ -1 +1 @@\n-a\n+b{r}\n',
                     'commands': [], 'messages': []}
                    for r in (0, 1, 2)
                ]
                scores = {r: {'rollout': r, 'graded': True, 'success': False} for r in (0, 1, 2)}
                supervision = {'schema': 2, 'task_id': 't1',
                               'routes': [{'rollout': r, 'graded': True, 'success': False} for r in (0, 1, 2)]}

                captured = []

                class _Model:
                    def __init__(self, _cfg):
                        pass

                    def query(self, messages):
                        captured.append(json.loads(messages[-1]['content']))
                        return {'content': json.dumps({
                            'category': 'validate', 'facet': 'validate', 'secondary_facet': '',
                            'trigger_conditions': 'When validating shared parsed payloads across call sites.',
                            'anti_pattern': 'Skipping validation before indexing.',
                            'invariant_behavior': 'Validate non-empty structure before indexing.',
                            'check': 'Add unit test for empty structure.',
                            'applicability_boundary': 'Applies to structured parsers.',
                            'candidate_skill_bullet': '- **Validate parsed structure:** when consuming parsed payloads, check non-empty shape before indexing.',
                            'search_hints': ['parse'], 'excluded_symbols': ['parse_fn'],
                        }), 'usage': {'input_tokens': 5, 'output_tokens': 5}}

                def fake_evolve(t, res, sk, c, mf=None, *, folder, supervision, prepared_evidence,
                                analyze_rollouts=None, skip_editor=False):
                    t2s = Path(folder) / 'trace2skill'
                    t2s.mkdir(parents=True, exist_ok=True)
                    recs = []
                    for rid in pass_rollouts:
                        rd = t2s / f'rollout-{rid}'
                        rd.mkdir(parents=True, exist_ok=True)
                        rp = rd / 'analysis_report.md'
                        rp.write_text(f'# Root cause r{rid}\nShared validation gap.\n', encoding='utf-8')
                        (rd / 'diagnostic-final.patch').write_text(
                            f'diff --git a/pkg/fix_{rid}.py b/pkg/fix_{rid}.py\n--- a/pkg/fix_{rid}.py\n+++ b/pkg/fix_{rid}.py\n@@ -1 +1 @@\n-x\n+y\n',
                            encoding='utf-8',
                        )
                        recs.append({
                            'record_source': 'error', 'instance_id': f't1:rollout-{rid}', 'source_file': str(rp),
                            'items': [{'type': 'failure_cause', 'title': f'Cause {rid}', 'content': 'Shared validation bug.'}],
                        })
                    write_json(t2s / 'editor-records.json', recs)
                    write_json(t2s / 'failure-filter-summary.json', {'reports_passed_to_skill_editor': len(recs)})
                    return {'changes': {}, 'editor_records': recs, 'evidence_rollouts': list(analyze_rollouts or []),
                            'completion': 'analysis_only'}

                with patch('rsi.expansion.tree_learning.generate_variant',
                           return_value={'accepted': False, 'reason': 'turn_budget_exhausted'}):
                    run_progressive_asymmetric(
                        task, results, scores, skill, cfg, folder, output,
                        model_factory=_Model, backend_factory=None, supervision=supervision,
                        prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                        accepted_leaves={},
                    )

                self.assertEqual(len(captured), 1)
                ev = captured[0]
                self.assertIn('cross_rollout_summary', ev)
                crs = ev['cross_rollout_summary']
                self.assertEqual(crs['failed_rollout_count'], 3)
                self.assertEqual(crs['shared_changed_files'][0], {'path': 'pkg/shared.py', 'rollout_count': 3})
                if pass_rollouts:
                    self.assertIn('pkg/fix_1.py', ev['changed_files'])
                    self.assertIn('pkg/fix_2.py', ev['changed_files'])
                    self.assertEqual(len(crs['verified_pass_lessons']), 2)

    def test_mixed_task_supplies_same_task_passing_patch_without_polluting_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _seed_tree(tree_path)
            skill = root / 'skill'
            skill.mkdir()
            (skill / 'SKILL.md').write_text('---\nname: d\ndescription: d\n---\n# D\n', encoding='utf-8')
            output = root / 'out'
            folder = output / 't-mixed'
            folder.mkdir(parents=True)
            cfg = test_config()
            cfg['expansion'] = {'mode': 'off', 'asymmetric': 'B', 'max_diverge_turns': 4,
                                'allow_same_file': True, 'max_retests': 1, 'max_variants_per_task': 1}
            cfg['progressive_tree'] = {
                'enabled': True, 'tree': str(tree_path), 'open_root_expansion': True,
                'success_to_tree': True, 'failure_pipeline': 'trace2skill_first',
            }
            task = {'id': 't-mixed', 'benchmark': 'debug', 'repo': 'demo/r', 'prompt': 'Mixed pass/fail task.'}
            results = [
                {'rollout': 0, 'status': 'Submitted', 'progressive_tree': {'role': 'primary_input'},
                 'artifact': 'diff --git a/pkg/good.py b/pkg/good.py\n--- a/pkg/good.py\n+++ b/pkg/good.py\n@@ -1 +1 @@\n-bad\n+good_fix()\n',
                 'commands': [], 'messages': []},
                {'rollout': 1, 'status': 'Submitted', 'progressive_tree': {'role': 'primary_output'},
                 'artifact': 'diff --git a/pkg/bad.py b/pkg/bad.py\n--- a/pkg/bad.py\n+++ b/pkg/bad.py\n@@ -1 +1 @@\n-bad\n+wrong_fix()\n',
                 'commands': [], 'messages': []},
                {'rollout': 2, 'status': 'Submitted', 'progressive_tree': {'role': 'competing_sibling'},
                 'artifact': 'diff --git a/pkg/bad.py b/pkg/bad.py\n--- a/pkg/bad.py\n+++ b/pkg/bad.py\n@@ -1 +1 @@\n-bad\n+wrong_fix2()\n',
                 'commands': [], 'messages': []},
            ]
            scores = {
                0: {'rollout': 0, 'graded': True, 'success': True},
                1: {'rollout': 1, 'graded': True, 'success': False},
                2: {'rollout': 2, 'graded': True, 'success': False},
            }
            supervision = {'schema': 2, 'task_id': 't-mixed',
                           'routes': [{'rollout': r, 'graded': True, 'success': r == 0} for r in (0, 1, 2)]}

            captured_induce = []

            class _Model:
                def __init__(self, _cfg):
                    pass

                def query(self, messages):
                    sys_msg = messages[0]['content']
                    payload = json.loads(messages[-1]['content'])
                    if 'passing_rollout_lessons' in payload:
                        return {'content': json.dumps({
                            'title': 'Check good workflow', 'description': 'When fixing.',
                            'content': 'Verify edge cases before editing.', 'facet': 'workflow', 'secondary_facet': '',
                        }), 'usage': {'input_tokens': 5, 'output_tokens': 5}}
                    captured_induce.append(payload)
                    return {'content': json.dumps({
                        'category': 'validate', 'facet': 'validate', 'secondary_facet': '',
                        'trigger_conditions': 'When contrasting wrong and passing fixes.',
                        'anti_pattern': 'Applying incomplete fix.',
                        'invariant_behavior': 'Use the complete guard condition.',
                        'check': 'Run unit tests.',
                        'applicability_boundary': 'Applies to guarded checks.',
                        'candidate_skill_bullet': '- **Complete guard condition:** when fixing conditional guards, cover both branches before returning.',
                        'search_hints': ['guard'], 'excluded_symbols': ['good_fix'],
                    }), 'usage': {'input_tokens': 5, 'output_tokens': 5}}

            def fake_evolve(t, res, sk, c, mf=None, *, folder, supervision, prepared_evidence,
                            analyze_rollouts=None, skip_editor=False):
                t2s = Path(folder) / 'trace2skill'
                t2s.mkdir(parents=True, exist_ok=True)
                if Path(folder).name == 'trace2skill-failure':
                    write_json(t2s / 'editor-records.json', [])
                    write_json(t2s / 'failure-filter-summary.json', {'reports_passed_to_skill_editor': 0})
                    return {'changes': {}, 'editor_records': [], 'evidence_rollouts': list(analyze_rollouts or []),
                            'completion': 'analysis_only'}
                recs = [{'record_source': 'success', 'instance_id': 't-mixed:rollout-0', 'items': [
                    {'type': 'success_memory', 'title': 'Verify guards', 'description': 'When fixing guards.',
                     'content': 'Verify both branches of guard checks before editing.'},
                ]}]
                write_json(t2s / 'editor-records.json', recs)
                return {'changes': {}, 'editor_records': recs, 'evidence_rollouts': list(analyze_rollouts or []),
                        'completion': 'analysis_only'}

            with patch('rsi.expansion.tree_learning.generate_variant',
                       return_value={'accepted': False, 'reason': 'turn_budget_exhausted'}):
                _, tree_result = run_progressive_asymmetric(
                    task, results, scores, skill, cfg, folder, output,
                    model_factory=_Model, backend_factory=None, supervision=supervision,
                    prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                    accepted_leaves={},
                )

            self.assertEqual(len(captured_induce), 1)
            ev = captured_induce[0]
            self.assertEqual(ev['passed_rollout'], 0)
            self.assertIn('good_fix()', ev['passing_patch'])
            self.assertIn('pkg/good.py', ev['changed_files'])
            self.assertEqual(ev['failed_rollout'], 1)
            self.assertEqual(ev['cross_rollout_summary']['failed_rollout_count'], 2)
            # Mount selection stayed strictly on failure rollouts (never rollout 0).
            self.assertEqual(tree_result['source_mount']['rollout'], 1)


class ComplementarySynthFourPlusOneTests(unittest.TestCase):
    def test_config_and_role_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree_path = Path(tmp) / 'seed.yaml'
            _seed_tree(tree_path)
            cfg = {'rollouts': 5, 'progressive_tree': {
                'enabled': True, 'tree': str(tree_path), 'allocation': 'complementary_synth',
            }}
            parsed = progressive_settings(cfg)
            self.assertEqual(parsed['allocation'], 'complementary_synth')
            roles = [assigned_role(cfg, i) for i in range(5)]
            self.assertEqual(roles, [
                'primary_input', 'primary_output', 'competing_sibling',
                'adjacent_entry', 'cross_route_synthesizer',
            ])
            loaded = load_config(ROOT / 'configs' / 'agent' / 'progressive-g4-general-fallback-b.yaml')
            self.assertEqual(loaded['progressive_tree']['allocation'], 'complementary_synth')
            from rsi.skills.progressive_tree import ProgressiveTreeSession, load_tree
            sess = ProgressiveTreeSession(
                load_tree(tree_path), Path(tmp) / 'r4',
                allocation='complementary_synth', role='cross_route_synthesizer',
            )
            snap = sess.snapshot()
            self.assertEqual(snap['allocation'], 'complementary_synth')
            self.assertEqual(snap['role'], 'cross_route_synthesizer')

    def test_build_peer_digest_contains_public_info_only_and_is_bounded(self):
        peers = [
            {
                'rollout': 0, 'status': 'Submitted',
                'progressive_tree': {'role': 'primary_input'},
                'artifact': 'diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-old\n+new\n',
                'tree_navigation': [
                    {'command': 'rsi-tree expand l1-probe', 'output': 'ok'},
                    {'command': 'pytest test/a_test.py', 'output': '1 failed: AssertionError'},
                ],
            },
            {
                'rollout': 1, 'status': 'LimitsExceeded',
                'progressive_tree': {'role': 'primary_output'},
                'artifact': '',
                'tree_navigation': [{'command': 'pytest test/b_test.py', 'output': 'collected 2 items'}],
            },
        ]
        digest = build_peer_digest(peers, max_chars=2400)
        self.assertLessEqual(len(digest), 2400)
        self.assertIn('Peer routes observed: 2 (non-empty patches: 1/2)', digest)
        self.assertIn('src/a.py (1/2)', digest)
        self.assertIn('role=primary_input', digest)
        self.assertIn('pytest test/a_test.py', digest)
        self.assertIn('NOT been graded by hidden tests', digest)

    def test_run_group_executes_4_plus_1_before_any_formal_grading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _seed_tree(tree_path)
            skill = root / 'skill'
            skill.mkdir()
            (skill / 'SKILL.md').write_text('---\nname: d\ndescription: d\n---\n# D\n', encoding='utf-8')
            cfg = test_config()
            cfg['rollouts'] = 5
            cfg['rollout_workers'] = 4
            cfg['evolve'] = True
            cfg['progressive_tree'] = {
                'enabled': True, 'tree': str(tree_path), 'allocation': 'complementary_synth',
            }
            task = {'id': 'task-4plus1', 'benchmark': 'debug', 'prompt': 'Fix issue.'}

            timeline = []
            lock = threading.Lock()
            received_digests = {}

            class _Backend:
                def __init__(self, idx):
                    self.idx = idx

                def close(self):
                    pass

                def score(self, patch):
                    with lock:
                        timeline.append(('grade', self.idx))
                    return {'success': self.idx == 4}

            def fake_execute_one(t, index, folder, sk, c, bf=None, mf=None, *,
                                 skill_context=None, counter_factory=None, runtime_skill=None, peer_digest=None):
                folder = Path(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with lock:
                    timeline.append(('start', index))
                    received_digests[index] = peer_digest
                if peer_digest:
                    (folder / 'peer-digest.md').write_text(peer_digest, encoding='utf-8')
                role = assigned_role(c, index)
                res = {
                    'rollout': index, 'status': 'Submitted', 'messages': [], 'error': None,
                    'artifact': f'diff --git a/pkg/m.py b/pkg/m.py\n--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -1 +1 @@\n-x\n+y{index}\n',
                    'skill_version': sk.name, 'skill_injected': True, 'tools_hash': 'h',
                    'usage': {'calls': 1, 'input_tokens': 10, 'output_tokens': 5},
                    'action_repair_usage': {'input_tokens': 0, 'output_tokens': 0},
                    'progressive_tree': {'role': role, 'allocation': 'complementary_synth'},
                    'tree_navigation': [{'kind': 'command', 'command': f'pytest -k r{index}', 'output': 'ok'}],
                }
                with lock:
                    timeline.append(('finish', index))
                return res, _Backend(index)

            folder = root / 'run' / 'task-4plus1'
            with patch('rsi.agent.runner.execute_one', side_effect=fake_execute_one):
                report, results, _ = run_group(task, folder, skill, cfg)

            # All 4 peers (0..3) MUST finish before synthesizer (4) starts!
            r4_start = timeline.index(('start', 4))
            for peer_idx in range(4):
                self.assertLess(timeline.index(('finish', peer_idx)), r4_start)
            # Zero oracle leakage: NO grading occurs before synthesizer (4) finishes!
            r4_finish = timeline.index(('finish', 4))
            first_grade = next(i for i, item in enumerate(timeline) if item[0] == 'grade')
            self.assertGreater(first_grade, r4_finish)

            # Only rollout-4 gets peer_digest, and it is archived on disk.
            for peer_idx in range(4):
                self.assertIsNone(received_digests[peer_idx])
            self.assertIsInstance(received_digests[4], str)
            self.assertIn('Peer routes observed: 4', received_digests[4])
            self.assertIn('pkg/m.py (4/4)', received_digests[4])
            self.assertTrue((folder / 'peer-digest.md').is_file())
            self.assertTrue((folder / 'rollout-4' / 'peer-digest.md').is_file())

            # Diversity audit records complementary_synth and synthesizer_rollout=4.
            div = read_json(folder / 'exploration-diversity.json')
            self.assertEqual(div['allocation'], 'complementary_synth')
            self.assertEqual(div['synthesizer_rollout'], 4)
            self.assertEqual(div['rollout_count'], 5)
            self.assertEqual(len(results), 5)


class SynthH0DualTrackTests(unittest.TestCase):
    def test_synth_h0_config_and_phase15_synthesis_zero_oracle_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _seed_tree(tree_path)
            skill = root / 'skill'
            skill.mkdir()
            (skill / 'SKILL.md').write_text('---\nname: d\ndescription: d\n---\n# D\n', encoding='utf-8')
            cfg = test_config()
            cfg['rollouts'] = 5
            cfg['rollout_workers'] = 4
            cfg['evolve'] = True
            cfg['progressive_tree'] = {
                'enabled': True, 'tree': str(tree_path), 'allocation': 'complementary_synth',
                'synth_h0': {'enabled': True, 'model': 'solver', 'max_chars': 2600},
            }
            parsed = progressive_settings(cfg)
            self.assertEqual(parsed['synth_h0'], {'enabled': True, 'model': 'solver', 'max_chars': 2600})
            self.assertEqual(synth_h0_options(cfg)['model'], 'solver')
            loaded = load_config(ROOT / 'configs' / 'agent' / 'progressive-g4-general-fallback-b.yaml')
            self.assertTrue(loaded['progressive_tree']['synth_h0']['enabled'])
            self.assertEqual(loaded['progressive_tree']['synth_h0']['model'], 'solver')

            task = {'id': 'task-h0', 'benchmark': 'debug', 'prompt': 'Fix parser crash on empty key.'}
            timeline = []
            lock = threading.Lock()
            received_h0 = {}

            class _Backend:
                def __init__(self, idx):
                    self.idx = idx

                def close(self):
                    pass

                def score(self, patch):
                    with lock:
                        timeline.append(('grade', self.idx))
                    return {'success': self.idx == 4}

            class _H0Model:
                def __init__(self, model_cfg):
                    self.model_cfg = model_cfg
                    self.stream_log = None
                    self._calls = 0

                def query(self, messages):
                    with lock:
                        timeline.append(('h0_synth', self.model_cfg.get('name')))
                    self._calls += 1
                    return {
                        'content': json.dumps({
                            'hypothesis_title': 'Guard empty parsed key before indexing',
                            'shared_findings': ['Peers all edit pkg/parser.py'],
                            'peer_pitfalls': ['Peers forgot to emit warning before returning'],
                            'suspected_root_cause': 'Unchecked empty tuple indexing crashes parser.',
                            'working_mechanism_h0': {
                                'trigger_conditions': 'When parsing delimiter-separated config lines.',
                                'invariant_behavior': 'Check non-empty key before indexing and log warning.',
                                'check': 'Run parser unit tests on malformed directives.',
                                'action_plan': 'Add guard in parser and verify existing tests.',
                                'guardrails': 'Do not alter valid colon-separated parsing.',
                            },
                            'recommended_verify_cmd': 'pytest test/parser_test.py',
                            'target_files': ['pkg/parser.py'],
                        }),
                        'usage': {'input_tokens': 120, 'output_tokens': 80},
                    }

                def stats(self):
                    return {'calls': self._calls, 'input_tokens': 120, 'output_tokens': 80, 'cost_usd': 0}

            def fake_execute_one(t, index, folder, sk, c, bf=None, mf=None, *,
                                 skill_context=None, counter_factory=None, runtime_skill=None,
                                 peer_digest=None, synth_h0=None):
                folder = Path(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with lock:
                    timeline.append(('start', index))
                    received_h0[index] = synth_h0
                role = assigned_role(c, index)
                res = {
                    'rollout': index, 'status': 'Submitted', 'messages': [], 'error': None,
                    'artifact': f'diff --git a/pkg/parser.py b/pkg/parser.py\n--- a/pkg/parser.py\n+++ b/pkg/parser.py\n@@ -1 +1 @@\n-x\n+y{index}\n',
                    'skill_version': sk.name, 'skill_injected': True, 'tools_hash': 'h',
                    'usage': {'calls': 1, 'input_tokens': 10, 'output_tokens': 5},
                    'action_repair_usage': {'input_tokens': 0, 'output_tokens': 0},
                    'progressive_tree': {'role': role, 'allocation': 'complementary_synth'},
                    'tree_navigation': [{'kind': 'command', 'command': f'pytest -k r{index}', 'output': 'failed'}],
                }
                with lock:
                    timeline.append(('finish', index))
                return res, _Backend(index)

            folder = root / 'run' / 'task-h0'
            with patch('rsi.agent.runner.execute_one', side_effect=fake_execute_one):
                report, results, _ = run_group(task, folder, skill, cfg, model_factory=_H0Model)

            # Order: peers 0..3 finish -> H0 synthesis -> r4 starts -> r4 finishes -> grading!
            h0_pos = next(i for i, item in enumerate(timeline) if item[0] == 'h0_synth')
            r4_start = timeline.index(('start', 4))
            r4_finish = timeline.index(('finish', 4))
            first_grade = next(i for i, item in enumerate(timeline) if item[0] == 'grade')
            for peer_idx in range(4):
                self.assertLess(timeline.index(('finish', peer_idx)), h0_pos)
            self.assertLess(h0_pos, r4_start)
            self.assertLess(r4_finish, first_grade)

            # Only rollout-4 receives H0 markdown, and artifacts + token usage are recorded.
            for peer_idx in range(4):
                self.assertIsNone(received_h0[peer_idx])
            self.assertIn('Guard empty parsed key before indexing', received_h0[4])
            self.assertTrue((folder / 'synth-h0.json').is_file())
            self.assertTrue((folder / 'synth-h0.md').is_file())
            self.assertEqual(read_json(folder / 'synth-h0.json')['supervision_used'], False)
            self.assertEqual(report['progressive_tree']['synth_h0']['status'], 'ok')
            self.assertEqual(report['input_tokens'], 5 * 10 + 120)
            self.assertEqual(report['output_tokens'], 5 * 5 + 80)

    def test_dual_track_merges_peer_failures_and_r4_h0_pass_into_one_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _seed_tree(tree_path)
            skill = root / 'skill'
            skill.mkdir()
            (skill / 'SKILL.md').write_text('---\nname: d\ndescription: d\n---\n# D\n', encoding='utf-8')
            output = root / 'out'
            folder = output / 't-dual-pass'
            folder.mkdir(parents=True)
            write_json(folder / 'synth-h0.json', {
                'schema': 1, 'status': 'ok', 'supervision_used': False,
                'peer_rollouts': [0, 1, 2, 3],
                'h0': {
                    'hypothesis_title': 'Check empty key before indexing',
                    'shared_findings': ['All peers touch pkg/cfg.py'],
                    'peer_pitfalls': ['Peers skipped warning emission'],
                    'suspected_root_cause': 'Missing length check before tuple indexing.',
                    'working_mechanism_h0': {
                        'trigger_conditions': 'When parsing inline directives.',
                        'invariant_behavior': 'Guard empty parsed key and log warning before returning.',
                        'check': 'Verify malformed inline directives do not crash.',
                        'action_plan': 'Add length check and warning.',
                        'guardrails': 'Keep valid colon directives unchanged.',
                    },
                    'recommended_verify_cmd': 'pytest test/cfg_test.py',
                    'target_files': ['pkg/cfg.py'],
                },
            })
            cfg = test_config()
            cfg['expansion'] = {'mode': 'off', 'asymmetric': 'B', 'max_diverge_turns': 4,
                                'allow_same_file': True, 'max_retests': 1, 'max_variants_per_task': 1}
            cfg['progressive_tree'] = {
                'enabled': True, 'tree': str(tree_path), 'open_root_expansion': True,
                'success_to_tree': True, 'failure_pipeline': 'trace2skill_first',
                'allocation': 'complementary_synth', 'synth_h0': {'enabled': True, 'model': 'solver'},
            }
            task = {'id': 't-dual-pass', 'benchmark': 'debug', 'repo': 'demo/r', 'prompt': 'Fix inline config.'}
            roles = ['primary_input', 'primary_output', 'competing_sibling', 'adjacent_entry', 'cross_route_synthesizer']
            results = [
                {'rollout': r, 'status': 'Submitted', 'progressive_tree': {'role': roles[r]},
                 'artifact': (
                     'diff --git a/pkg/cfg.py b/pkg/cfg.py\n--- a/pkg/cfg.py\n+++ b/pkg/cfg.py\n@@ -1 +1 @@\n-bad\n+good_h0_fix()\n'
                     if r == 4 else
                     f'diff --git a/pkg/cfg.py b/pkg/cfg.py\n--- a/pkg/cfg.py\n+++ b/pkg/cfg.py\n@@ -1 +1 @@\n-bad\n+wrong_{r}()\n'
                 ),
                 'commands': [], 'messages': []}
                for r in range(5)
            ]
            scores = {r: {'rollout': r, 'graded': True, 'success': r == 4} for r in range(5)}
            supervision = {'schema': 2, 'task_id': 't-dual-pass',
                           'routes': [{'rollout': r, 'graded': True, 'success': r == 4} for r in range(5)]}

            evolve_calls = []
            induce_inputs = []

            class _Model:
                def __init__(self, _cfg):
                    pass

                def query(self, messages):
                    sys_msg = messages[0]['content']
                    payload = json.loads(messages[-1]['content'])
                    if 'independent 5th-route' in sys_msg:
                        return {'content': json.dumps({
                            'h0_accuracy': 'confirmed',
                            'what_worked_or_failed': 'Rollout-4 confirmed H0 by guarding empty keys and logging a warning.',
                            'key_mechanism_lesson': 'Always guard empty parsed directive keys and emit a clear warning.',
                            'invariant_to_keep': 'Validate parsed key non-emptiness before indexing.',
                            'anti_pattern_to_avoid': 'Assuming delimiter split always yields a non-empty key.',
                            'missing_boundary': '',
                        }), 'usage': {'input_tokens': 10, 'output_tokens': 10}}
                    induce_inputs.append(payload)
                    return {'content': json.dumps({
                        'category': 'validate', 'facet': 'validate', 'secondary_facet': '',
                        'trigger_conditions': 'When parsing user directives with delimiter splitting.',
                        'anti_pattern': 'Indexing split results without checking emptiness.',
                        'invariant_behavior': 'Guard empty parsed keys and emit a warning before returning.',
                        'check': 'Test malformed delimiter directives without crashing.',
                        'applicability_boundary': 'Applies to inline config and directive parsers.',
                        'candidate_skill_bullet': '- **Guard empty parsed directives:** when splitting user directives, reject empty keys with a warning before indexing.',
                        'search_hints': ['directive', 'split'], 'excluded_symbols': ['good_h0_fix'],
                    }), 'usage': {'input_tokens': 10, 'output_tokens': 10}}

            def fake_evolve(t, res, sk, c, mf=None, *, folder, supervision, prepared_evidence,
                            analyze_rollouts=None, skip_editor=False):
                evolve_calls.append((Path(folder).name, list(analyze_rollouts or [])))
                t2s = Path(folder) / 'trace2skill'
                t2s.mkdir(parents=True, exist_ok=True)
                write_json(t2s / 'editor-records.json', [])
                write_json(t2s / 'failure-filter-summary.json', {'reports_passed_to_skill_editor': 0})
                return {'changes': {}, 'editor_records': [], 'evidence_rollouts': list(analyze_rollouts or []),
                        'completion': 'analysis_only'}

            with patch('rsi.expansion.tree_learning.generate_variant',
                       return_value={'accepted': False, 'reason': 'turn_budget_exhausted'}):
                proposal, tree_result = run_progressive_asymmetric(
                    task, results, scores, skill, cfg, folder, output,
                    model_factory=_Model, backend_factory=None, supervision=supervision,
                    prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                    accepted_leaves={},
                )

            # Track 1 ran Trace2Skill ONLY on peer failures [0, 1, 2, 3], NEVER on rollout-4 or a duplicate success call!
            self.assertEqual(evolve_calls, [('trace2skill-failure', [0, 1, 2, 3])])
            # Single merged induce_mechanism call received Track 2 synth_track + r4 passing patch!
            self.assertEqual(len(induce_inputs), 1)
            ev = induce_inputs[0]
            self.assertEqual(ev['synth_track']['outcome'], 'h0_verified')
            self.assertEqual(ev['synth_track']['mode'], 'llm')
            self.assertIn('good_h0_fix()', ev['passing_patch'])
            self.assertEqual(ev['passed_rollout'], 4)
            # Accepted as ONE unified leaf (no duplicate success_leaf written).
            self.assertTrue(tree_result['accepted'])
            self.assertEqual(tree_result['decision'], 'trace2skill_m0_leaf_accepted')
            self.assertEqual(tree_result['dual_track']['synth_track_outcome'], 'h0_verified')
            self.assertEqual(tree_result['merged_success_rollouts'], [4])
            self.assertNotIn('success_leaf', tree_result)
            self.assertEqual(proposal['changes'], {})
            self.assertTrue((folder / 'expansion' / 'synth-track.json').is_file())

    def test_dual_track_all_fail_records_h0_refuted_and_keeps_strict_branch_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree_path = root / 'seed.yaml'
            _seed_tree(tree_path)
            skill = root / 'skill'
            skill.mkdir()
            (skill / 'SKILL.md').write_text('---\nname: d\ndescription: d\n---\n# D\n', encoding='utf-8')
            output = root / 'out'
            folder = output / 't-dual-fail'
            folder.mkdir(parents=True)
            write_json(folder / 'synth-h0.json', {
                'schema': 1, 'status': 'ok', 'supervision_used': False,
                'peer_rollouts': [0, 1, 2, 3],
                'h0': {
                    'hypothesis_title': 'Wrong initial guess',
                    'shared_findings': ['Peers edit pkg/a.py'],
                    'peer_pitfalls': ['Missed edge case'],
                    'suspected_root_cause': 'Assumed bug was in pkg/a.py.',
                    'working_mechanism_h0': {
                        'trigger_conditions': 'When parsing.', 'invariant_behavior': 'Check a.',
                        'check': 'Run pytest.', 'action_plan': 'Edit a.', 'guardrails': 'Preserve b.',
                    },
                    'recommended_verify_cmd': 'pytest', 'target_files': ['pkg/a.py'],
                },
            })
            cfg = test_config()
            cfg['expansion'] = {'mode': 'off', 'asymmetric': 'B', 'max_diverge_turns': 4,
                                'allow_same_file': True, 'max_retests': 1, 'max_variants_per_task': 1}
            cfg['progressive_tree'] = {
                'enabled': True, 'tree': str(tree_path), 'open_root_expansion': True,
                'success_to_tree': True, 'failure_pipeline': 'trace2skill_first',
                'allocation': 'complementary_synth', 'synth_h0': {'enabled': True, 'model': 'solver'},
            }
            task = {'id': 't-dual-fail', 'benchmark': 'debug', 'repo': 'demo/r', 'prompt': 'All fail.'}
            roles = ['primary_input', 'primary_output', 'competing_sibling', 'adjacent_entry', 'cross_route_synthesizer']
            results = [
                {'rollout': r, 'status': 'Submitted', 'progressive_tree': {'role': roles[r]},
                 'artifact': f'diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-x\n+y{r}\n',
                 'commands': [], 'messages': []}
                for r in range(5)
            ]
            scores = {r: {'rollout': r, 'graded': True, 'success': False} for r in range(5)}
            supervision = {'schema': 2, 'task_id': 't-dual-fail',
                           'routes': [{'rollout': r, 'graded': True, 'success': False} for r in range(5)]}

            evolve_calls = []
            induce_inputs = []

            class _Model:
                def __init__(self, _cfg):
                    pass

                def query(self, messages):
                    sys_msg = messages[0]['content']
                    payload = json.loads(messages[-1]['content'])
                    if 'independent 5th-route' in sys_msg:
                        return {'content': json.dumps({
                            'h0_accuracy': 'refuted',
                            'what_worked_or_failed': 'H0 targeted pkg/a.py but failed formal assertions.',
                            'key_mechanism_lesson': 'Verify downstream callers rather than only local parsing.',
                            'invariant_to_keep': 'Check full propagation boundary.',
                            'anti_pattern_to_avoid': 'Assuming local edit fixes downstream state.',
                            'missing_boundary': 'Downstream state synchronization.',
                        }), 'usage': {'input_tokens': 10, 'output_tokens': 10}}
                    induce_inputs.append(payload)
                    return {'content': json.dumps({
                        'category': 'state', 'facet': 'state', 'secondary_facet': '',
                        'trigger_conditions': 'When updating shared parser state.',
                        'anti_pattern': 'Editing only local parser without checking callers.',
                        'invariant_behavior': 'Synchronize downstream callers with state changes.',
                        'check': 'Run downstream integration tests.',
                        'applicability_boundary': 'Applies to stateful pipelines.',
                        'candidate_skill_bullet': '- **Check downstream state callers:** when modifying parser state, verify downstream consumers stay consistent.',
                        'search_hints': ['state'], 'excluded_symbols': ['parse'],
                    }), 'usage': {'input_tokens': 10, 'output_tokens': 10}}

            def fake_evolve(t, res, sk, c, mf=None, *, folder, supervision, prepared_evidence,
                            analyze_rollouts=None, skip_editor=False):
                evolve_calls.append(list(analyze_rollouts or []))
                t2s = Path(folder) / 'trace2skill'
                t2s.mkdir(parents=True, exist_ok=True)
                write_json(t2s / 'editor-records.json', [])
                write_json(t2s / 'failure-filter-summary.json', {'reports_passed_to_skill_editor': 0})
                return {'changes': {}, 'editor_records': [], 'evidence_rollouts': list(analyze_rollouts or []),
                        'completion': 'analysis_only'}

            with patch('rsi.expansion.tree_learning.generate_variant',
                       return_value={'accepted': False, 'reason': 'turn_budget_exhausted'}):
                _, tree_result = run_progressive_asymmetric(
                    task, results, scores, skill, cfg, folder, output,
                    model_factory=_Model, backend_factory=None, supervision=supervision,
                    prepared_evidence=([], []), evolve=fake_evolve, tree_path=tree_path,
                    accepted_leaves={},
                )

            # Track 1 ran strictly on peer failures [0, 1, 2, 3], NOT rollout-4.
            self.assertEqual(evolve_calls, [[0, 1, 2, 3]])
            self.assertEqual(induce_inputs[0]['synth_track']['outcome'], 'h0_refuted')
            # Strict Branch B (0 PASS anywhere): MUST NOT write provisional leaf when variant failed!
            self.assertFalse(tree_result['accepted'])
            self.assertEqual(tree_result['decision'], 'no_valid_variant')
            self.assertEqual(tree_result['dual_track']['synth_track_outcome'], 'h0_refuted')


if __name__ == '__main__':
    unittest.main()
