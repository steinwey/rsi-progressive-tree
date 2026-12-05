"""Unit and integration tests for Zero-GT online self-evolution (Update-Before-Score)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json
from rsi.core.config import load_config
from rsi.experiment.checkpoints import resume_request
from rsi.skills.proxy_judge import build_proxy_supervision, online_zero_gt_settings


SAMPLE_DIFF = """diff --git a/src/pkg/mod.py b/src/pkg/mod.py
index 1111111..2222222 100644
--- a/src/pkg/mod.py
+++ b/src/pkg/mod.py
@@ -1,3 +1,5 @@
 def handle(x):
-    return x
+    if x is None:
+        return ''
+    return x
"""


class ZeroGtStubBackend:
    """Deterministic multi-rollout backend verifying Update-Before-Score timing."""

    events: list[tuple[str, str]] = []
    score_calls: list[tuple[str, int, str]] = []
    score_fn = None
    empty_rollouts: set[int] = set()

    def __init__(self, task, folder, config):
        self.task = task
        self.folder = Path(folder)
        self.config = config
        self.closed = False
        self.env = self
        self.rollout = int(self.folder.name.split('-')[-1]) if self.folder.name.startswith('rollout-') else 0

    def execute(self, action, cwd=''):
        cmd = action.get('command', '') if isinstance(action, dict) else str(action)
        if 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in cmd:
            return {'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n', 'returncode': 0}
        if 'pytest' in cmd:
            if self.rollout == 0:
                return {'output': '1 failed in 0.04s\nAssertionError: None case failed\n', 'returncode': 1}
            return {'output': '3 passed in 0.05s\n', 'returncode': 0}
        return {'output': 'ok\n', 'returncode': 0}

    def get_template_vars(self):
        return {'system': 'Linux', 'release': '6', 'version': '1', 'machine': 'x86_64'}

    def artifact(self):
        if self.rollout in self.empty_rollouts:
            return ''
        return SAMPLE_DIFF

    def score(self, artifact):
        task_dir = self.folder.parent
        ZeroGtStubBackend.events.append(('formal_score', self.task['id']))
        ZeroGtStubBackend.score_calls.append((self.task['id'], self.rollout, artifact))
        if ZeroGtStubBackend.score_fn is not None:
            return ZeroGtStubBackend.score_fn(self.task, self.rollout, task_dir, artifact)
        return {'success': True, 'hidden_marker': 'SECRET_FORMAL_GRADER_TOKEN'}

    def close(self):
        self.closed = True


class ZeroGtModelFactory:
    """Mock LLM factory covering solver, H0, proxy judge, contrast extractor, and ReasoningBank."""

    def __init__(self, *, judge_reply=None, contrast_reply=None, rb_reply=None, selector_rollout=4):
        self.judge_reply = judge_reply
        self.contrast_reply = contrast_reply
        self.rb_reply = rb_reply
        self.selector_rollout = selector_rollout
        self.all_prompts: list[str] = []

    def __call__(self, cfg):
        owner = self
        is_json = (cfg.get('response_format') or {}).get('type') == 'json_object'

        class Client:
            def __init__(self):
                self.n_calls = 0
                self.cost = 0.0
                self.deadline = None
                self.stream_log = None
                self._step = 0
                self.last_finish_reason = 'stop'
                self.config = type('Cfg', (), {'model_name': cfg.get('name', 'mock')})()

            def get_template_vars(self):
                return {'model_name': cfg.get('name', 'mock')}

            def query(self, messages):
                self.n_calls += 1
                joined = '\n'.join(str(m.get('content') or '') for m in messages)
                owner.all_prompts.append(joined)
                sys_msg = str(messages[0].get('content') or '') if messages else ''
                if is_json and 'zero-ground-truth software engineering verifier' in sys_msg:
                    ZeroGtStubBackend.events.append(('proxy_judge', 'call'))
                    return {'content': json.dumps(owner.judge_reply)}
                if is_json and 'software engineering skill leaf' in sys_msg and 'contrasting' in sys_msg:
                    ZeroGtStubBackend.events.append(('zero_gt_contrast', 'call'))
                    return {'content': json.dumps(owner.contrast_reply)}
                if is_json and 'Update ONE unified reusable Skill' in sys_msg:
                    ZeroGtStubBackend.events.append(('reasoningbank_update', 'call'))
                    return {'content': json.dumps(owner.rb_reply)}
                if is_json and 'Select the best solution from all five supplied trajectories' in sys_msg:
                    return {'content': json.dumps({'rollout': owner.selector_rollout, 'reason': 'Best verified patch'})}
                if 'H0' in sys_msg or 'hypothesis' in sys_msg.lower():
                    return {'content': '## H0\nValidate None inputs before returning.'}
                # Solver rollout turns: run pytest then submit.
                self._step += 1
                if self._step == 1:
                    return {'content': 'Running targeted test.\n```bash\npytest tests/test_mod.py\n```'}
                return {'content': 'Done.\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```'}

            def stats(self):
                return {'calls': self.n_calls, 'input_tokens': 100 * self.n_calls,
                        'output_tokens': 25 * self.n_calls, 'cost_usd': 0.0}

        return Client()


def _base_task(task_id='evo-zero-000', index=0, length=1):
    return {
        'id': task_id,
        'benchmark': 'swe-evo',
        'prompt': 'Handle None gracefully in handle(x) without breaking existing callers.',
        'instance_id': f'repo__pkg_{task_id}',
        'chain': {'id': f'repo__pkg_L{length}_s0', 'index': index, 'length': length, 'source_instance_id': f'src_{task_id}'},
    }


def _default_judge_reply(r0_ok=False, r4_ok=True, conf='high', verified=True, best_rollout=4):
    return {
        'best_rollout': best_rollout,
        'best_reason': f'Route {best_rollout} is the most complete verified patch.',
        'routes': [
            {'rollout': 0, 'proxy_success': r0_ok, 'local_test_verified': verified and r0_ok,
             'confidence': conf, 'reason': 'Route 0 local pytest failed on None case' if not r0_ok else 'Passed pytest'},
            {'rollout': 1, 'proxy_success': True, 'local_test_verified': verified, 'confidence': conf, 'reason': 'Passed pytest'},
            {'rollout': 2, 'proxy_success': True, 'local_test_verified': verified, 'confidence': conf, 'reason': 'Passed pytest'},
            {'rollout': 3, 'proxy_success': True, 'local_test_verified': verified, 'confidence': conf, 'reason': 'Passed pytest'},
            {'rollout': 4, 'proxy_success': r4_ok, 'local_test_verified': verified and r4_ok,
             'confidence': conf, 'reason': 'Route 4 handles None and passes local pytest' if r4_ok else 'Route 4 missed formatter'},
        ],
        'summary': 'Cross-route comparison summary.',
    }


class TestZeroGtConfigAndGuardrails(unittest.TestCase):
    def test_stage1_configs_load_cleanly(self):
        names = [
            'zero-gt-pt-online-h0.yaml',
            'zero-gt-pt-online-noh0.yaml',
            'zero-gt-pt-frozen-h0.yaml',
            'zero-gt-pt-frozen-noh0.yaml',
            'zero-gt-reasoningbank-matts.yaml',
        ]
        for name in names:
            cfg = load_config(ROOT / 'configs/agent' / name)
            self.assertTrue(cfg['online_zero_gt']['enabled'], msg=name)
            self.assertEqual(cfg['model']['name'], 'qwen3.8-flash')
            self.assertEqual(cfg['judge_model']['name'], 'qwen3.8-max')

    def test_forbids_hidden_grader_extensions_under_zero_gt(self):
        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-online-h0.yaml')
        bad_open = copy.deepcopy(cfg)
        bad_open['progressive_tree']['open_root_expansion'] = True
        with self.assertRaisesRegex(ValueError, 'open_root_expansion'):
            online_zero_gt_settings(bad_open)

        bad_stress = copy.deepcopy(cfg)
        bad_stress['progressive_tree']['prediction'] = {'enabled': True, 'stress_test_all_pass': True}
        with self.assertRaisesRegex(ValueError, 'stress_test_all_pass'):
            online_zero_gt_settings(bad_stress)

    def test_proxy_judge_programmatic_safeguards(self):
        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-online-h0.yaml')
        task = _base_task()
        results = [
            {'rollout': 0, 'status': 'Submitted', 'artifact': '', 'messages': []},
            {'rollout': 1, 'status': 'Submitted', 'artifact': SAMPLE_DIFF, 'messages': []},
        ]
        reply = {
            'routes': [
                {'rollout': 0, 'proxy_success': True, 'local_test_verified': True, 'confidence': 'high', 'reason': 'Hallucinated pass'},
                {'rollout': 1, 'proxy_success': True, 'local_test_verified': False, 'confidence': 'high', 'reason': 'Looks fine without tests'},
            ],
            'summary': 'test',
        }
        factory = ZeroGtModelFactory(judge_reply=reply)
        with tempfile.TemporaryDirectory() as tmp:
            sup = build_proxy_supervision(task, results, 1, cfg, factory, folder=Path(tmp))
            r0 = sup['routes'][0]
            r1 = sup['routes'][1]
            # Empty patch MUST be overridden to failure.
            self.assertFalse(r0['success'])
            self.assertEqual(r0['grade']['override'], 'empty_patch')
            # Unverified high-confidence pass MUST be downgraded to medium.
            self.assertTrue(r1['success'])
            self.assertEqual(r1['confidence'], 'medium')
            self.assertEqual(r1['grade']['override'], 'unverified_downgrade')
            self.assertFalse(sup['ground_truth_used'])
            self.assertEqual(sup['source'], 'llm_proxy_judge')


class TestZeroGtUpdateBeforeScore(unittest.TestCase):
    def setUp(self):
        ZeroGtStubBackend.events = []
        ZeroGtStubBackend.score_calls = []
        ZeroGtStubBackend.score_fn = None
        ZeroGtStubBackend.empty_rollouts = set()

    def test_pt_online_updates_tree_strictly_before_formal_scoring(self):
        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-online-noh0.yaml')
        task = _base_task('evo-zero-000', index=0)
        contrast_reply = {
            'applicable': True,
            'title': 'Guard None inputs before returning normalized values',
            'description': 'When public handlers accept optional inputs, guard None explicitly and verify with targeted pytest.',
            'content': 'Check None at function entry before formatting or forwarding, then run the module pytest suite to verify both None and normal inputs.',
            'facet': 'validate',
            'secondary_facet': 'workflow',
        }
        # Simulate the 009 scenario: R0 passes while R4 misses a file -> proxy_best selects R0!
        factory = ZeroGtModelFactory(
            judge_reply=_default_judge_reply(r0_ok=True, r4_ok=False, conf='high', verified=True, best_rollout=0),
            contrast_reply=contrast_reply,
        )

        # Assert inside formal score() that proxy supervision & tree update already happened BEFORE any route is scored!
        def verify_timing(t, rollout, task_dir, artifact):
            self.assertTrue((task_dir / 'proxy-supervision.json').is_file())
            self.assertTrue((task_dir / 'zero-gt-learning' / 'contrast.response.json').is_file())
            # R0 and R2 pass, R1/R3/R4 fail -> selected R0 passes, Pass@5=True, Avg@5=2/5=0.4!
            return {'success': rollout in (0, 2), 'hidden_marker': 'SECRET_FORMAL_GRADER_TOKEN'}

        ZeroGtStubBackend.score_fn = verify_timing

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run-pt-online'
            with (
                patch('rsi.agent.runner.functional_gate', return_value={'passed': True}),
                patch('rsi.agent.execution.install_skill', return_value=None),
            ):
                reports = run_experiment(
                    [task], cfg, output=out,
                    backend_factory=ZeroGtStubBackend, model_factory=factory,
                )
            self.assertEqual(len(reports), 1)
            report = reports[0]
            self.assertEqual(report['phase'], 'online_eval')
            self.assertEqual(report['selected'], 0)
            self.assertEqual(report['graded_rollouts'], [0, 1, 2, 3, 4])
            self.assertTrue(report['success'])
            self.assertTrue(report['pass_at_k'])
            self.assertEqual(report['route_pass_count'], 2)
            self.assertAlmostEqual(report['route_pass_rate'], 0.4)
            # Formal grader scored all 5 routes STRICTLY AFTER proxy judge & contrast learning.
            self.assertEqual(len(ZeroGtStubBackend.score_calls), 5)
            event_names = [e[0] for e in ZeroGtStubBackend.events]
            self.assertEqual(
                event_names,
                ['proxy_judge', 'zero_gt_contrast', 'formal_score', 'formal_score', 'formal_score', 'formal_score', 'formal_score'],
            )
            # No LLM prompt ever saw the secret formal grader marker.
            for prompt in factory.all_prompts:
                self.assertNotIn('SECRET_FORMAL_GRADER_TOKEN', prompt)
            # Tree was updated with zero-GT provenance and passes resume verification.
            update = read_json(out / 'evo-zero-000' / 'update.json')
            self.assertTrue(update['tree_accepted'])
            self.assertTrue(update['update_completed_before_scoring'])
            self.assertFalse(update['ground_truth_used'])
            self.assertEqual(update['tree_decision'], 'zero_gt_contrast_leaf_accepted')
            self.assertEqual(update['supervision']['mode'], 'zero_gt_proxy_judge')
            audit = read_json(out / 'evo-zero-000' / 'proxy-supervision-audit.json')
            self.assertTrue(audit['matched'])
            self.assertTrue(audit['pass_at_k'])
            self.assertEqual(audit['route_pass_count'], 2)
            self.assertEqual(len(audit['all_routes']), 5)
            metrics = read_json(out / 'metrics.json')
            self.assertEqual(metrics['accuracy'], 1.0)
            self.assertEqual(metrics['pass_at_k_accuracy'], 1.0)
            self.assertAlmostEqual(metrics['avg_route_accuracy'], 0.4)
            # Checkpoint resume integrity check must pass.
            state, saved_cfg, _ = resume_request(out)
            self.assertEqual(len(state['completed']), 1)
            self.assertNotEqual(state['initial_tree_version'], state['current_tree_version'])

    def test_pt_online_skips_tree_write_when_confidence_below_threshold(self):
        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-online-noh0.yaml')
        task = _base_task('evo-zero-low', index=0)
        factory = ZeroGtModelFactory(
            judge_reply=_default_judge_reply(r0_ok=False, r4_ok=True, conf='medium', verified=False),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run-pt-lowconf'
            with (
                patch('rsi.agent.runner.functional_gate', return_value={'passed': True}),
                patch('rsi.agent.execution.install_skill', return_value=None),
            ):
                reports = run_experiment(
                    [task], cfg, output=out,
                    backend_factory=ZeroGtStubBackend, model_factory=factory,
                )
            self.assertTrue(reports[0]['success'])
            update = read_json(out / 'evo-zero-low' / 'update.json')
            self.assertFalse(update['tree_accepted'])
            self.assertEqual(update['tree_decision'], 'zero_gt_no_confident_signal')
            state, _, _ = resume_request(out)
            self.assertEqual(state['initial_tree_version'], state['current_tree_version'])

    def test_pt_frozen_uses_proxy_best_and_grades_all_routes_without_tree_change(self):
        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-frozen-noh0.yaml')
        task = _base_task('evo-zero-frozen', index=0)
        factory = ZeroGtModelFactory(
            judge_reply=_default_judge_reply(r0_ok=True, r4_ok=False, conf='high', verified=True, best_rollout=0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run-pt-frozen'
            with (
                patch('rsi.agent.runner.functional_gate', return_value={'passed': True}),
                patch('rsi.agent.execution.install_skill', return_value=None),
            ):
                reports = run_experiment(
                    [task], cfg, output=out,
                    backend_factory=ZeroGtStubBackend, model_factory=factory,
                )
            report = reports[0]
            self.assertEqual(report['phase'], 'test')
            self.assertEqual(report['selected'], 0)
            self.assertEqual(report['graded_rollouts'], [0, 1, 2, 3, 4])
            self.assertTrue(report['success'])
            self.assertTrue(report['pass_at_k'])
            self.assertEqual(
                [e[0] for e in ZeroGtStubBackend.events],
                ['proxy_judge', 'formal_score', 'formal_score', 'formal_score', 'formal_score', 'formal_score'],
            )
            state, _, _ = resume_request(out)
            self.assertEqual(state['initial_tree_version'], state['current_tree_version'])

    def test_reasoningbank_matts_runs_zero_gt_update_before_score(self):
        cfg = load_config(ROOT / 'configs/agent/zero-gt-reasoningbank-matts.yaml')
        task = _base_task('evo-zero-rb', index=0)
        # Preserve the default initial SKILL.md frontmatter while adding a lesson.
        from rsi.skills.store import load_initial_skill
        seed_files, _ = load_initial_skill(None, directory_schema=0)
        updated_skill = seed_files['SKILL.md'].rstrip() + '\n\n## Zero-GT Lesson\nAlways guard None inputs before formatting.\n'
        factory = ZeroGtModelFactory(
            judge_reply=_default_judge_reply(r0_ok=False, r4_ok=True, conf='high', verified=True, best_rollout=4),
            rb_reply={'reason': 'Contrasted R0 failure against R4 pass.', 'skill': updated_skill, 'source_rollouts': [0, 4]},
            selector_rollout=4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run-rb-zero-gt'
            with patch('rsi.agent.runner.functional_gate', return_value={'passed': True}):
                reports = run_experiment(
                    [task], cfg, output=out,
                    backend_factory=ZeroGtStubBackend, model_factory=factory,
                )
            report = reports[0]
            self.assertEqual(report['phase'], 'online_eval')
            self.assertEqual(report['selected'], 4)
            self.assertEqual(report['graded_rollouts'], [0, 1, 2, 3, 4])
            self.assertTrue(report['success'])
            self.assertTrue(report['pass_at_k'])
            self.assertEqual(
                [e[0] for e in ZeroGtStubBackend.events],
                ['proxy_judge', 'reasoningbank_update', 'formal_score', 'formal_score', 'formal_score', 'formal_score', 'formal_score'],
            )
            update = read_json(out / 'evo-zero-rb' / 'update.json')
            self.assertTrue(update['accepted'])
            self.assertTrue(update['update_completed_before_scoring'])
            self.assertFalse(update['ground_truth_used'])
            state, _, _ = resume_request(out)
            self.assertNotEqual(state['initial_skill_version'], state['current_skill_version'])

    def test_proxy_judge_retries_on_missing_rollout_and_recovers(self):
        from rsi.skills.proxy_judge import build_proxy_supervision
        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-online-h0.yaml')
        task = _base_task('evo-retry-ok', index=0)
        results = [
            {'rollout': i, 'status': 'Submitted', 'artifact': f'diff --git a/f{i}.py b/f{i}.py\n+x={i}\n', 'messages': []}
            for i in range(5)
        ]
        partial = _default_judge_reply(r0_ok=True, r4_ok=True, best_rollout=4)
        partial['routes'] = [r for r in partial['routes'] if r['rollout'] != 4]
        full = _default_judge_reply(r0_ok=True, r4_ok=True, best_rollout=4)

        class _SequencedClient:
            def __init__(self, replies):
                self._replies = list(replies)
                self.calls = 0

            def query(self, messages):
                idx = min(self.calls, len(self._replies) - 1)
                self.calls += 1
                return {'content': json.dumps(self._replies[idx])}

            def stats(self):
                return {'calls': self.calls, 'input_tokens': 10, 'output_tokens': 10}

        client = _SequencedClient([partial, full])
        with tempfile.TemporaryDirectory() as tmp:
            sup = build_proxy_supervision(
                task, results, None, cfg, lambda _m: client, folder=Path(tmp),
            )
            self.assertEqual(client.calls, 2)
            self.assertEqual(sup['validation_retries'], 1)
            self.assertNotIn('validation_fallback', sup)
            self.assertEqual(len(sup['routes']), 5)
            self.assertEqual(sup['best_rollout'], 4)

    def test_proxy_judge_fallback_when_all_retries_omit_rollout(self):
        from rsi.skills.proxy_judge import build_proxy_supervision
        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-online-h0.yaml')
        task = _base_task('evo-retry-fallback', index=0)
        results = [
            {'rollout': i, 'status': 'Submitted', 'artifact': f'diff --git a/f{i}.py b/f{i}.py\n+x={i}\n', 'messages': []}
            for i in range(5)
        ]
        partial = _default_judge_reply(r0_ok=True, r4_ok=True, best_rollout=0)
        partial['routes'] = [r for r in partial['routes'] if r['rollout'] != 4]

        class _AlwaysPartialClient:
            def __init__(self):
                self.calls = 0

            def query(self, messages):
                self.calls += 1
                return {'content': json.dumps(partial)}

            def stats(self):
                return {'calls': self.calls, 'input_tokens': 10, 'output_tokens': 10}

        client = _AlwaysPartialClient()
        with tempfile.TemporaryDirectory() as tmp:
            sup = build_proxy_supervision(
                task, results, None, cfg, lambda _m: client, folder=Path(tmp),
            )
            self.assertEqual(client.calls, 3)
            self.assertEqual(sup['validation_retries'], 2)
            self.assertTrue(sup['validation_fallback'])
            self.assertEqual(len(sup['routes']), 5)
            r4 = next(r for r in sup['routes'] if r['rollout'] == 4)
            self.assertFalse(r4['success'])
            self.assertEqual(r4['confidence'], 'low')
            self.assertEqual(sup['best_rollout'], 0)

    def test_online_skill_leaf_allows_detailed_repo_guidance_and_test_module_paths(self):
        from rsi.expansion.mechanism import validate_skill_bullet
        from rsi.expansion.tree_learning import _mechanism_from_success_lesson

        detailed_content = (
            'In `src/click/core.py`, default resolution spans `Context.lookup_default()`, '
            '`Parameter.get_default()`, `Option.get_default()`, and `Parameter.consume_value()`.\n'
            '- Distinguish `Sentinel.UNSET` (absent) from explicit `None` in `ctx.default_map` so an explicit '
            '`None` override sets `ParameterSource.DEFAULT_MAP` instead of falling back to `self.default`.\n'
            '- For multi-option feature-switch groups sharing one parameter name, preserve priority order '
            '`COMMANDLINE > ENVIRONMENT > DEFAULT_MAP > DEFAULT`, and never let an inferred default overwrite '
            'an explicitly declared `default=...`.\n'
            '- Keep `Option.is_bool_flag` distinct from non-boolean `flag_value` options when evaluating '
            '`default=True` during both parsing and interactive prompt rendering.'
            + ' Always trace downstream `Parameter.handle_parse_result()` callers and verify edge cases.' * 4
        )
        self.assertGreater(len(detailed_content), 900)
        item = {
            'title': 'Click src/click/core.py Parameter default and Sentinel.UNSET invariants',
            'description': 'When modifying default_map, Sentinel.UNSET, or flag_value resolution in src/click/core.py',
            'content': detailed_content,
            'anti_pattern': 'Converting Sentinel.UNSET to None too early inside consume_value() collapses missing keys with explicit None overrides.',
            'verification': 'Run `pytest tests/test_options.py -k test_flag_value_and_default` and confirm existing flag/default_map suites pass.',
            'applicability_boundary': 'Applies to Parameter, Option, and Context default resolution in pallets/click.',
        }
        mech = _mechanism_from_success_lesson(
            {'id': 'evo-detail-1', 'repo': 'pallets/click'}, item, allow_visible_test_names=True,
        )
        self.assertIsNotNone(mech)
        self.assertGreater(len(mech.invariant_behavior), 900)
        self.assertIn('src/click/core.py', mech.invariant_behavior)
        self.assertIn('Pitfall to avoid:', mech.invariant_behavior)
        self.assertIn('tests/test_options.py -k test_flag_value_and_default', mech.check)
        self.assertEqual(validate_skill_bullet(mech.candidate_skill_bullet, allow_visible_test_names=True), [])
        # Legacy/Oracle default still blocks hidden test function names; Zero-GT allows visible test names.
        self.assertTrue(any('hidden_test_name_leakage' in x for x in validate_skill_bullet('- **Bad:** pass test_hidden_case.')))
        self.assertEqual(validate_skill_bullet('- **Good:** run `pytest tests/test_options.py -k test_flag_value`.', allow_visible_test_names=True), [])
        # Analyzer-only tools remain strictly blocked even in Zero-GT online mode.
        self.assertTrue(any('analyzer_tool_leakage' in x for x in validate_skill_bullet('- **Bad:** call run_probe first.', allow_visible_test_names=True)))

    def test_phase15_per_route_judge_critique_feeds_r4_with_peer_digest(self):
        from rsi.skills.progressive_tree import load_tree, rollout_guide, synthesize_peer_h0

        cfg = load_config(ROOT / 'configs/agent/zero-gt-pt-online-h0.yaml')
        self.assertEqual(cfg['progressive_tree']['synth_h0']['mode'], 'judge_critique')
        self.assertEqual(cfg['progressive_tree']['synth_h0']['model'], 'judge')

        task = _base_task('evo-critique-000', index=0)
        peers = [
            {
                'rollout': i,
                'status': 'Submitted',
                'artifact': '' if i == 3 else f'diff --git a/src/pkg/mod{i}.py b/src/pkg/mod{i}.py\n+fix_{i} = True\n',
                'messages': [],
                'progressive_tree': {'role': ['primary_input', 'primary_output', 'competing_sibling', 'adjacent_entry'][i]},
                'tree_navigation': [],
            }
            for i in range(4)
        ]

        seen_model_names = []
        seen_rollouts = []
        outer = self

        def fake_factory(model_cfg):
            seen_model_names.append(model_cfg['name'])

            class _CritiqueClient:
                def __init__(self):
                    self.calls = 0

                def query(self, messages):
                    self.calls += 1
                    payload = json.loads(messages[1]['content'])
                    rid = payload['rollout']
                    seen_rollouts.append(rid)
                    # Verify each critique call sees ONLY its own rollout (no cross-route bleed).
                    outer.assertEqual(payload['route_evidence']['rollout'], rid)
                    if rid == 2:
                        return {'content': 'not valid json'}  # exercise per-route fallback
                    return {
                        'content': json.dumps({
                            'verdict': 'likely_pass' if rid != 0 else 'partial_or_risky',
                            'confidence': 'medium',
                            'local_test_verified': rid == 1,
                            'summary': f'Audited rollout-{rid} against task spec.',
                            'strengths': [f'Modified mod{rid}.py cleanly.'],
                            'defects': [f'Missed Sentinel.UNSET edge case in mod{rid}.py'] if rid == 0 else [],
                            'untested_edge_cases': ['default_map={"x": Sentinel.UNSET}'],
                            'unexplored_call_sites': ['Editor.edit_files()'],
                            'recommended_check': 'pytest tests/test_context.py',
                        })
                    }

                def stats(self):
                    return {'calls': self.calls, 'input_tokens': 100, 'output_tokens': 40, 'cost_usd': 0.0}

            return _CritiqueClient()

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            res = synthesize_peer_h0(task, peers, cfg, model_factory=fake_factory, folder=folder, peer_digest='### Peer Digest\nR0..R3 summary')
            self.assertEqual(res['status'], 'ok')
            self.assertEqual(res['mode'], 'judge_critique')
            self.assertEqual(sorted(seen_rollouts), [0, 1, 2, 3])
            self.assertTrue(all(name == 'qwen3.8-max' for name in seen_model_names))
            self.assertEqual(res['usage']['calls'], 4)
            self.assertEqual(res['usage']['input_tokens'], 400)
            self.assertEqual(res['usage']['output_tokens'], 160)
            cards = {c['rollout']: c for c in res['per_route_critiques']}
            # Empty patch on R3 must be forced to likely_fail / local_test_verified=False.
            self.assertEqual(cards[3]['verdict'], 'likely_fail')
            self.assertFalse(cards[3]['local_test_verified'])
            # Invalid JSON on R2 fell back cleanly without crashing.
            self.assertEqual(cards[2]['verdict'], 'partial_or_risky')
            # R4 guide receives BOTH independent per-route Judge critiques AND objective peer digest.
            tree = load_tree(ROOT / 'skills/progressive/general-python-swe.yaml')
            guide, _, role = rollout_guide(tree, 4, cfg, peer_digest='### Peer Digest\nR0..R3 summary', synth_h0=res['markdown'])
            self.assertEqual(role, 'cross_route_synthesizer')
            self.assertIn('## Independent Per-Route Judge Critiques', guide)
            self.assertIn('Editor.edit_files()', guide)
            self.assertIn('default_map={"x": Sentinel.UNSET}', guide)
            self.assertIn('## Peer Exploration Digest', guide)


if __name__ == '__main__':
    unittest.main()
