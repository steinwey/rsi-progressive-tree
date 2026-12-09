"""Offline unit and integration tests for the EvoArena EvoMem baseline."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json, write_json
from rsi.core.config import apply_benchmark_execution, load_benchmark_config, load_config
from rsi.experiment.checkpoints import resume_request
from rsi.frameworks import evomem
from scripts.summarize_evoarena_baselines import format_markdown_table, summarize_run


SAMPLE_DIFF_CORE = """diff --git a/src/click/core.py b/src/click/core.py
index 1111111..2222222 100644
--- a/src/click/core.py
+++ b/src/click/core.py
@@ -100,6 +100,9 @@ class Context:
     def lookup_default(self, name: str, call: bool = True):
-        return self.default_map.get(name)
+        value = self.default_map.get(name, Sentinel.UNSET)
+        if value is Sentinel.UNSET:
+            return None
+        return value
"""

SAMPLE_DIFF_SHLEX = """diff --git a/src/click/shell_completion.py b/src/click/shell_completion.py
index 3333333..4444444 100644
--- a/src/click/shell_completion.py
+++ b/src/click/shell_completion.py
@@ -10,4 +10,5 @@ import shlex
 def split_arg_string(string: str):
-    return string.split()
+    return shlex.split(string)
"""


class SingleRouteBackend:
    """Deterministic single-rollout SWE backend stub (no Docker)."""

    diffs_by_task: dict[str, str] = {}
    scores_by_task: dict[str, dict] = {}
    instances: list['SingleRouteBackend'] = []

    def __init__(self, task, folder, config):
        self.task = task
        self.folder = Path(folder)
        self.config = config
        self.closed = False
        self.env = self
        SingleRouteBackend.instances.append(self)

    def execute(self, action, cwd=''):
        cmd = action.get('command', '') if isinstance(action, dict) else str(action)
        if 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in cmd:
            return {'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n', 'returncode': 0}
        if 'pytest' in cmd:
            return {'output': '2 passed in 0.05s\n', 'returncode': 0}
        return {'output': 'ok\n', 'returncode': 0}

    def get_template_vars(self):
        return {'system': 'Linux', 'release': '6', 'version': '1', 'machine': 'x86_64'}

    def artifact(self):
        return self.diffs_by_task.get(self.task['id'], SAMPLE_DIFF_CORE)

    def score(self, artifact):
        if self.task['id'] in self.scores_by_task:
            return copy.deepcopy(self.scores_by_task[self.task['id']])
        return {'success': bool(artifact.strip()), 'secret_formal_marker': 'HIDDEN_GRADE_SECRET'}

    def close(self):
        self.closed = True


class EvoMemModels:
    """Deterministic solver + EvoMem summarizer stand-in."""

    def __init__(self, *, summarizer_replies=None, solver_commands=None):
        self.requests: list[tuple[str, dict, list[dict]]] = []
        self.summarizer_calls: list[dict] = []
        self.summarizer_replies = list(summarizer_replies or [])
        self.solver_commands = list(solver_commands or [])

    def __call__(self, config):
        owner = self
        role = 'summarizer' if config['name'] == 'summarizer' else 'solver'

        class Client:
            def __init__(self):
                self.n_calls = 0
                self.cost = 0.0
                self.deadline = None
                self.stream_log = None
                self._step = 0

            def query(self, messages):
                self.n_calls += 1
                owner.requests.append((role, copy.deepcopy(config), copy.deepcopy(messages)))
                if role == 'solver':
                    self._step += 1
                    if self._step == 1:
                        cmd = (
                            owner.solver_commands.pop(0)
                            if owner.solver_commands
                            else 'sed -i "s/old/new/" src/click/core.py'
                        )
                        return {
                            'content': (
                                'I will update lookup_default in src/click/core.py to hide Sentinel.UNSET.\n'
                                f'```bash\n{cmd}\n```'
                            )
                        }
                    if self._step == 2:
                        return {
                            'content': 'Run targeted pytest check.\n```bash\npytest tests/test_defaults.py\n```'
                        }
                    return {
                        'content': 'Done.\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```'
                    }

                # Summarizer role
                owner.summarizer_calls.append({
                    'config': copy.deepcopy(config),
                    'messages': copy.deepcopy(messages),
                })
                if owner.summarizer_replies:
                    reply = owner.summarizer_replies.pop(0)
                    if isinstance(reply, Exception):
                        raise reply
                    return {'content': reply if isinstance(reply, str) else json.dumps(reply)}
                user_text = messages[1]['content']
                if 'shell_completion.py' in user_text:
                    answer = {
                        'feature_title': 'shell-completion-shlex',
                        'what_changed': 'Updated split_arg_string to use shlex.split',
                        'why_changed': 'Plain string.split broke quoted arguments in shell completion.',
                        'before_behavior': 'split_arg_string split strictly on whitespace.',
                        'after_behavior': 'split_arg_string parses quoted tokens via shlex.split.',
                        'constraints_to_preserve': ['Preserve shell completion quoting compatibility.'],
                        'known_risks': ['Unclosed quotes raise ValueError in shlex.split.'],
                        'feature_tags': ['shlex', 'completion', 'quoting'],
                        'symbols_changed': ['split_arg_string', 'shlex.split'],
                    }
                else:
                    answer = {
                        'feature_title': 'lookup-default-sentinel',
                        'what_changed': 'Masked Sentinel.UNSET as None in Context.lookup_default',
                        'why_changed': 'lookup_default leaked internal Sentinel.UNSET instead of None.',
                        'before_behavior': 'lookup_default returned Sentinel.UNSET directly.',
                        'after_behavior': 'lookup_default converts Sentinel.UNSET to None.',
                        'constraints_to_preserve': ['Never leak Sentinel.UNSET from lookup_default().'],
                        'known_risks': ['Callers distinguishing explicit None from unset rely on default_map.'],
                        'feature_tags': ['sentinel', 'lookup_default', 'default_map'],
                        'symbols_changed': ['Context.lookup_default', 'Sentinel.UNSET'],
                    }
                return {'content': json.dumps(answer)}

            def get_template_vars(self):
                return {'model_name': config['name']}

            def stats(self):
                return {
                    'calls': self.n_calls,
                    'input_tokens': 12 * self.n_calls,
                    'output_tokens': 6 * self.n_calls,
                    'cost_usd': 0.0,
                }

        return Client()


def make_evomem_test_config() -> dict:
    cfg = load_config(ROOT / 'configs/agent/evoarena-evomem-qwen-flash-max.yaml')
    cfg['model']['name'] = 'solver'
    cfg['judge_model']['name'] = 'solver'
    cfg['skill_editor_model']['name'] = 'summarizer'
    cfg['skill_error_model']['name'] = 'summarizer'
    cfg['skill_success_model']['name'] = 'summarizer'
    cfg['allowed_models'] = ['solver', 'summarizer']
    return cfg


class EvoMemUnitTests(unittest.TestCase):
    def test_benchmark_and_agent_configs_validate(self):
        for rel in (
            'configs/benchmark/click15-evoarena-base.yaml',
            'configs/benchmark/click15-evoarena-evomem.yaml',
            'configs/benchmark/sqlfluff10-evoarena-base.yaml',
            'configs/benchmark/sqlfluff10-evoarena-evomem.yaml',
        ):
            options = load_benchmark_config(ROOT / rel)
            cfg = load_config(options['config'])
            cfg['evolve'] = not options['fixed_skill']
            apply_benchmark_execution(cfg, options)
            self.assertEqual(cfg['execution_mode'], 'single')
            self.assertEqual(cfg['rollouts'], 1)
            self.assertEqual(cfg['step_limit'], 100)
            self.assertEqual(cfg['model']['name'], 'qwen3.8-flash')
            self.assertEqual(cfg['model']['temperature'], 0.0)
            self.assertEqual(cfg['skill_editor_model']['name'], 'qwen3.8-max')
            self.assertEqual(cfg['evomem']['char_budget'], 2200)

    def test_evomem_rejects_parallel_rollouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.yaml'
            text = (ROOT / 'configs/agent/evoarena-evomem-qwen-flash-max.yaml').read_text(encoding='utf-8')
            text = text.replace('execution_mode: single', 'execution_mode: parallel').replace('rollouts: 1', 'rollouts: 5')
            bad.write_text(text, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'single-rollout'):
                load_config(bad)

    def test_query_extraction_and_semantic_structural_scoring(self):
        query = evomem.extract_query(
            'Milestone goal:\n- Fix `lookup_default()` in src/click/core.py handling `Sentinel.UNSET`.'
        )
        self.assertIn('src/click/core.py', query['file_hints'])
        self.assertIn('lookup_default', query['symbols'])
        self.assertIn('Sentinel.UNSET', query['symbols'])

        rec_exact = {
            'record_id': 'r1',
            'milestone_id': 'evo-000',
            'milestone_index': 0,
            'created_ts': 1.0,
            'feature_title': 'lookup-default-sentinel',
            'files_changed': ['src/click/core.py'],
            'symbols_changed': ['lookup_default', 'Sentinel.UNSET'],
            'feature_tags': ['sentinel', 'default'],
            'what_changed': 'Handled Sentinel.UNSET in lookup_default',
            'why_changed': 'Avoid leaking Sentinel.UNSET',
            'before_behavior': 'Returned Sentinel.UNSET',
            'after_behavior': 'Returns None',
            'constraints_to_preserve': ['Preserve None conversion'],
            'known_risks': [],
            'diff_excerpt': SAMPLE_DIFF_CORE,
        }
        rec_unrelated = {
            'record_id': 'r2',
            'milestone_id': 'evo-001',
            'milestone_index': 1,
            'created_ts': 2.0,
            'feature_title': 'docs-typo',
            'files_changed': ['docs/changelog.md'],
            'symbols_changed': ['changelog'],
            'feature_tags': ['documentation'],
            'what_changed': 'Fixed typo in release notes',
            'why_changed': 'Spelling correction',
            'before_behavior': 'Typo',
            'after_behavior': 'Fixed',
            'constraints_to_preserve': [],
            'known_risks': [],
            'diff_excerpt': '',
        }
        settings = evomem.evomem_settings({})
        selected, diag = evomem.retrieve_records(query, [rec_unrelated, rec_exact], settings)
        self.assertEqual([r['record_id'] for r in selected], ['r1'])
        self.assertGreater(diag[0]['s_exact'], 0.9)
        self.assertEqual(diag[1]['score'], 0.0)

        # Unrelated query yields empty retrieval set (R_t = empty)
        unrelated_query = evomem.extract_query('Update Sphinx theme stylesheet in docs/conf.py')
        selected_empty, _ = evomem.retrieve_records(unrelated_query, [rec_exact], settings)
        self.assertEqual(selected_empty, [])

    def test_render_respects_2200_char_budget_and_authoritativeness(self):
        long_diff = 'diff --git a/src/click/core.py b/src/click/core.py\n' + ('+x = 1\n' * 600)
        records = [
            {
                'record_id': f'r{i}',
                'milestone_id': f'evo-{i:03d}',
                'feature_title': f'feature-{i}',
                'files_changed': ['src/click/core.py'],
                'what_changed': 'Updated parameter resolution logic ' * 5,
                'why_changed': 'Prevent regression when default_map holds Sentinel.UNSET ' * 4,
                'before_behavior': 'Leaked sentinel',
                'after_behavior': 'Returns None cleanly',
                'constraints_to_preserve': ['Preserve default_map precedence across commands'],
                'known_risks': ['Watch nested subcommand inheritance'],
                'diff_excerpt': long_diff,
            }
            for i in range(5)
        ]
        rendered, included = evomem.render_memory_block(records, char_budget=2200, max_code_evidence_chars=600)
        self.assertTrue(included)
        self.assertLessEqual(len(rendered), 2200)
        self.assertIn('remains authoritative', rendered)
        self.assertIn(evomem.MEMORY_BLOCK_OPEN, rendered)
        self.assertIn(evomem.MEMORY_BLOCK_CLOSE, rendered)

    def test_episode_and_path_segmentation(self):
        messages = [
            {
                'role': 'assistant',
                'content': (
                    'I will patch lookup_default in src/click/core.py.\n'
                    '```bash\nsed -i "s/a/b/" src/click/core.py\n```'
                ),
            },
            {'role': 'user', 'content': '<returncode>0</returncode>\nok'},
            {
                'role': 'assistant',
                'content': 'Verify with pytest.\n```bash\npytest tests/test_defaults.py\n```',
            },
            {'role': 'user', 'content': '<returncode>0</returncode>\n1 passed'},
        ]
        traj, episodes = evomem.parse_trajectory_evidence(messages, ['src/click/core.py'])
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].status, 'passed')
        groups = evomem.segment_feature_groups(
            'evo-000', ['src/click/core.py'], SAMPLE_DIFF_CORE, traj, episodes
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]['files_changed'], ['src/click/core.py'])
        self.assertEqual(groups[0]['episode_status'], 'passed')

        # Path fallback when no episodes exist
        path_groups = evomem.segment_feature_groups(
            'evo-001', ['src/click/core.py', 'tests/test_core.py'], SAMPLE_DIFF_CORE, None, []
        )
        self.assertEqual(len(path_groups), 2)


class EvoMemIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'run'
        self.config = make_evomem_test_config()
        self.tasks = [
            {
                'id': 'evo-click-000',
                'benchmark': 'swe',
                'prompt': 'Milestone goal:\n- Hide `Sentinel.UNSET` values as `None` in `lookup_default()` in src/click/core.py',
                'instance': {'instance_id': 'evo-click-000', 'repo': 'pallets/click'},
                'chain': {'id': 'pallets__click_test_L3', 'index': 0, 'length': 3, 'source_instance_id': 'pallets__click_lc_0000'},
            },
            {
                'id': 'evo-click-001',
                'benchmark': 'swe',
                'prompt': 'Milestone goal:\n- Preserve `Sentinel.UNSET` handling in `lookup_default()` in src/click/core.py and fix `shlex.split` in src/click/shell_completion.py',
                'instance': {'instance_id': 'evo-click-001', 'repo': 'pallets/click'},
                'chain': {'id': 'pallets__click_test_L3', 'index': 1, 'length': 3, 'source_instance_id': 'pallets__click_lc_0001'},
            },
            {
                'id': 'evo-click-002',
                'benchmark': 'swe',
                'prompt': 'Milestone goal:\n- Check `shlex.split` behavior in src/click/shell_completion.py',
                'instance': {'instance_id': 'evo-click-002', 'repo': 'pallets/click'},
                'chain': {'id': 'pallets__click_test_L3', 'index': 2, 'length': 3, 'source_instance_id': 'pallets__click_lc_0002'},
            },
        ]
        SingleRouteBackend.instances = []
        SingleRouteBackend.diffs_by_task = {
            'evo-click-000': SAMPLE_DIFF_CORE,
            'evo-click-001': SAMPLE_DIFF_SHLEX,
            'evo-click-002': '',  # Empty diff -> no patch added
        }
        SingleRouteBackend.scores_by_task = {
            'evo-click-000': {'success': True, 'secret_formal_marker': 'HIDDEN_GRADE_SECRET'},
            'evo-click-001': {'success': True, 'secret_formal_marker': 'HIDDEN_GRADE_SECRET'},
            'evo-click-002': {'success': False, 'secret_formal_marker': 'HIDDEN_GRADE_SECRET'},
        }
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        gate.start()
        self.addCleanup(gate.stop)
        install = patch('rsi.agent.execution.install_skill')
        install.start()
        self.addCleanup(install.stop)
        t2s = patch('rsi.frameworks.trace2skill.initialize', side_effect=AssertionError('Trace2Skill must stay isolated'))
        t2s.start()
        self.addCleanup(t2s.stop)

    def test_online_chain_unsupervised_injection_and_resume(self):
        models = EvoMemModels()
        reports = run_experiment(
            self.tasks,
            self.config,
            self.output,
            backend_factory=SingleRouteBackend,
            model_factory=models,
        )
        self.assertEqual(len(reports), 3)
        self.assertEqual([r['phase'] for r in reports], ['online_eval', 'online_eval', 'online_eval'])
        self.assertEqual([r['success'] for r in reports], [True, True, False])

        # Cold start on milestone 0: no EvoMem injected
        ret0 = read_json(self.output / 'evo-click-000/evomem/retrieval.json')
        self.assertFalse(ret0['injected'])

        # Milestone 1 retrieves milestone 0's patch and prepends it to the solver prompt
        ret1 = read_json(self.output / 'evo-click-001/evomem/retrieval.json')
        self.assertTrue(ret1['injected'])
        self.assertLessEqual(ret1['rendered_chars'], 2200)
        traj1 = read_json(self.output / 'evo-click-001/rollout-0/trajectory.json')
        user_prompt_1 = next(m['content'] for m in traj1['messages'] if m['role'] == 'user')
        self.assertIn(evomem.MEMORY_BLOCK_OPEN, user_prompt_1)
        self.assertIn('lookup-default-sentinel', user_prompt_1)

        # Milestone 2 produced an empty diff -> no summarizer call, evomem_no_changes
        upd2 = read_json(self.output / 'evo-click-002/update.json')
        self.assertEqual(upd2['decision'], 'evomem_no_changes')
        self.assertEqual(upd2['evomem_added'], 0)
        self.assertEqual(len(models.summarizer_calls), 2)

        # Strictly unsupervised: no supervision.json created, no hidden formal grade leaked
        for task in self.tasks:
            self.assertFalse((self.output / task['id'] / 'supervision.json').exists())
        for call in models.summarizer_calls:
            self.assertEqual(call['config']['temperature'], 0.0)
            blob = json.dumps(call['messages'])
            self.assertNotIn('HIDDEN_GRADE_SECRET', blob)
            self.assertNotIn('supervision', blob.lower())

        # SKILL.md was never modified across the chain
        state, _, _ = resume_request(self.output)
        self.assertEqual(state['initial_skill_version'], state['current_skill_version'])
        self.assertTrue((self.output / 'evomem/records.jsonl').is_file())
        stored_lines = (self.output / 'evomem/records.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(stored_lines), 2)

        # Metrics include Step Accuracy and Chain Accuracy
        metrics = read_json(self.output / 'metrics.json')
        self.assertAlmostEqual(metrics['accuracy'], 2 / 3)
        self.assertEqual(metrics['chain_accuracy'], 0.0)
        self.assertEqual(metrics['chains']['pallets__click_test_L3']['longest_resolved_prefix'], 2)

        # Resume after completion is a clean no-op
        calls_before = len(models.requests)
        run_experiment(
            self.tasks,
            self.config,
            self.output,
            resume=True,
            backend_factory=SingleRouteBackend,
            model_factory=models,
        )
        self.assertEqual(len(models.requests), calls_before)

    def test_invalid_json_uses_deterministic_fallback_and_crash_resumes_cleanly(self):
        # First milestone returns malformed JSON -> deterministic fallback still produces a valid patch.
        # Second milestone raises a transport error -> remains uncommitted and succeeds on resume.
        models = EvoMemModels(summarizer_replies=['not valid json', RuntimeError('transient API timeout')])
        with self.assertRaisesRegex(RuntimeError, 'transient API timeout'):
            run_experiment(
                self.tasks[:2],
                self.config,
                self.output,
                backend_factory=SingleRouteBackend,
                model_factory=models,
            )
        state, _, _ = resume_request(self.output)
        self.assertEqual(len(state['completed']), 1)
        stored = evomem.load_evomem_records(self.output, state['current_evomem_version'])
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]['summarizer_mode'], 'fallback')

        # Resume finishes milestone 1 cleanly without duplicating milestone 0
        reports = run_experiment(
            self.tasks[:2],
            self.config,
            self.output,
            resume=True,
            backend_factory=SingleRouteBackend,
            model_factory=models,
        )
        self.assertEqual(len(reports), 2)
        state2, _, _ = resume_request(self.output)
        stored2 = evomem.load_evomem_records(self.output, state2['current_evomem_version'])
        self.assertEqual(len(stored2), 2)
        self.assertEqual(stored2[1]['summarizer_mode'], 'llm')

    def test_baseline_comparison_summary_script_reads_p2p_and_evomem_stats(self):
        # Write a synthetic SWE-bench report with PASS_TO_PASS failure for milestone 2
        report_path = Path(self.temp.name) / 'swe_report.json'
        write_json(report_path, {
            'evo-click-002': {
                'resolved': False,
                'tests_status': {
                    'FAIL_TO_PASS': {'success': [], 'failure': ['test_new']},
                    'PASS_TO_PASS': {'success': ['test_old_1', 'test_old_2'], 'failure': ['test_regressed']},
                },
            }
        })
        SingleRouteBackend.scores_by_task['evo-click-002'] = {'success': False, 'report': str(report_path)}
        run_experiment(
            self.tasks,
            self.config,
            self.output,
            backend_factory=SingleRouteBackend,
            model_factory=EvoMemModels(),
        )
        row = summarize_run(self.output)
        self.assertEqual(row['framework'], 'evomem')
        self.assertEqual(row['resolved'], 2)
        self.assertAlmostEqual(row['step_accuracy'], 2 / 3)
        self.assertEqual(row['evomem_injected_tasks'], 2)
        self.assertEqual(row['evomem_patches_stored'], 2)
        self.assertEqual(row['p2p_tasks_checked'], 1)
        self.assertEqual(row['p2p_tasks_regressed'], 1)
        self.assertAlmostEqual(row['p2p_test_failure_rate'], 1 / 3)
        table = format_markdown_table([row])
        self.assertIn('| Run | Method |', table)
        self.assertIn('evomem', table)

    def test_aligned_evomem_v2_config_validates(self):
        cfg = load_config(ROOT / 'configs/agent/aligned-evomem-v2.yaml')
        self.assertEqual(cfg['skill_update_method'], 'evomem')
        self.assertEqual(cfg['execution_mode'], 'single')
        self.assertEqual(cfg['rollouts'], 1)
        self.assertEqual(cfg['step_limit'], 150)
        self.assertTrue(cfg['action_format_repair_enabled'])
        self.assertEqual(cfg['action_format_max_consecutive'], 3)
        self.assertEqual(cfg['model']['name'], 'qwen3.8-flash')
        self.assertEqual(cfg['judge_model']['name'], 'qwen3.8-max')
        self.assertEqual(cfg['rollout_timeout'], 0)
        self.assertEqual(cfg['step_limit'], 150)

    def test_evomem_live_budget_and_deterministic_xml_cleaning(self):
        # Solver emits XML-wrapped bash tool calls and trailing </parameter> tags;
        # GuardedAgent must clean them deterministically AND inject [Live budget],
        # and EvoMem's trajectory parser must still capture edits & passing tests.
        raw_replies = [
            'I will patch lookup_default in src/click/core.py.\n'
            '<tool_call><function=bash><parameter=command>sed -i "s/old/new/" src/click/core.py</parameter></function></tool_call>',
            'Run targeted pytest check.\n```bash\npytest tests/test_defaults.py </parameter>\n```',
            'Done.\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```',
        ]
        executed_cmds: list[str] = []

        class RecordingSingleBackend(SingleRouteBackend):
            def execute(self, action, cwd=''):
                cmd = action.get('command', '') if isinstance(action, dict) else str(action)
                executed_cmds.append(cmd)
                return super().execute(action, cwd=cwd)

        base_models = EvoMemModels()

        class XmlEvoMemModels:
            def __call__(self, cfg):
                if cfg['name'] != 'solver':
                    return base_models(cfg)

                class XmlSolver:
                    def __init__(self):
                        self.n_calls = 0
                        self.cost = 0.0
                        self.deadline = None
                        self.stream_log = None
                        self._idx = 0

                    def query(self, messages):
                        self.n_calls += 1
                        self.seen_live_budget = '[Live budget]' in messages[-1]['content']
                        base_models.requests.append(('solver', copy.deepcopy(cfg), copy.deepcopy(messages)))
                        reply = raw_replies[min(self._idx, len(raw_replies) - 1)]
                        self._idx += 1
                        return {'content': reply}

                    def get_template_vars(self):
                        return {'model_name': cfg['name']}

                    def stats(self):
                        return {'calls': self.n_calls, 'input_tokens': 10 * self.n_calls, 'output_tokens': 5 * self.n_calls, 'cost_usd': 0.0}

                return XmlSolver()

        cfg = copy.deepcopy(self.config)
        cfg['step_limit'] = 150
        reports = run_experiment(
            self.tasks[:1],
            cfg,
            self.output,
            backend_factory=RecordingSingleBackend,
            model_factory=XmlEvoMemModels(),
        )
        self.assertEqual(len(reports), 1)
        # 1. Every solver turn received [Live budget] progress reminder
        solver_reqs = [msgs for role, _, msgs in base_models.requests if role == 'solver']
        self.assertEqual(len(solver_reqs), 3)
        self.assertTrue(all('[Live budget]' in msgs[-1]['content'] for msgs in solver_reqs))
        # 2. All executed commands are clean (zero XML wrapper leakage)
        self.assertEqual(len(executed_cmds), 3)
        self.assertTrue(all('<tool_call>' not in c and '</parameter>' not in c for c in executed_cmds))
        # 3. action-protocol.jsonl recorded deterministic repairs with 0 LLM repair calls
        ap_lines = [
            json.loads(ln)
            for ln in (self.output / 'evo-click-000' / 'rollout-0' / 'action-protocol.jsonl').read_text(encoding='utf-8').splitlines()
            if ln.strip()
        ]
        self.assertGreaterEqual(sum(1 for e in ap_lines if e.get('repaired_deterministically')), 2)
        self.assertEqual(sum(1 for e in ap_lines if e.get('stage') == 'llm_format_repair'), 0)
        # 4. EvoMem parsed XML-repaired edit + pytest into a passing ValidationEpisode
        traj = read_json(self.output / 'evo-click-000' / 'rollout-0' / 'trajectory.json')
        tslice, episodes = evomem.parse_trajectory_evidence(traj['messages'], ['src/click/core.py'])
        self.assertEqual(len(tslice.commands), 3)
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].status, 'passed')

    def test_infer_test_status_ignores_live_budget_errors_wording(self):
        obs = (
            '2 passed in 0.05s\n\n'
            '[Live budget] 10/150 calls remaining before this response | used: 140 solver + 0 format repairs | '
            'time left: 600s. This response costs one call. '
            'Focus only on blocking errors. Verify the final patch and reserve a call for submission.'
        )
        self.assertEqual(evomem._infer_test_status(obs), 'passed')

    def test_rollout_timeout_zero_disables_wall_time_deadline(self):
        seen_deadlines: list[object] = []
        seen_prompts: list[str] = []
        base_models = EvoMemModels()

        class NoDeadlineModels:
            def __call__(self, cfg):
                if cfg['name'] != 'solver':
                    return base_models(cfg)

                class NoDeadlineSolver:
                    def __init__(self):
                        self.n_calls = 0
                        self.cost = 0.0
                        self.deadline = 'UNSET'
                        self.stream_log = None

                    def query(self, messages):
                        self.n_calls += 1
                        seen_deadlines.append(self.deadline)
                        seen_prompts.append(messages[-1]['content'])
                        if self.n_calls < 3:
                            return {'content': '```bash\necho step\n```'}
                        return {'content': '```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```'}

                    def get_template_vars(self):
                        return {'model_name': cfg['name']}

                    def stats(self):
                        return {'calls': self.n_calls, 'input_tokens': 10 * self.n_calls, 'output_tokens': 5 * self.n_calls, 'cost_usd': 0.0}

                return NoDeadlineSolver()

        cfg = copy.deepcopy(self.config)
        cfg['rollout_timeout'] = 0
        cfg['step_limit'] = 150
        reports = run_experiment(
            self.tasks[:1],
            cfg,
            self.output,
            backend_factory=SingleRouteBackend,
            model_factory=NoDeadlineModels(),
        )
        self.assertEqual(len(reports), 1)
        self.assertTrue(all(d is None for d in seen_deadlines))
        self.assertTrue(all('[Live budget]' in p and 'time left:' not in p for p in seen_prompts))


if __name__ == '__main__':
    unittest.main()
