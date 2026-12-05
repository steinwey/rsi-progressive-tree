"""Success-side Trace2Skill experience routes into the progressive tree without mutating SKILL.md."""
import importlib.util
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json, write_json
from rsi.core.config import load_config
from rsi.experiment import checkpoints
from rsi.skills.directory import directory_schema, read_skill_directory
from rsi.skills.progressive_tree import load_tree, settings as progressive_settings
from test_core_baseline import test_config


SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
SUCCESS_PHRASE = 'Verify raw parsed structure before downstream normalization mutates inputs.'
FAIL_PHRASE = 'ORIGIN_PASS_LESSON preserve explicit file priority over environment defaults.'


def _bash(command):
    return f'```bash\n{command}\n```'


def _commands(messages):
    blob = '\n'.join(message.get('content') or '' for message in messages)
    return re.findall(r'```bash\n(.*?)\n```', blob, re.S)


def _render(messages):
    for message in reversed(messages):
        content = message.get('content') or ''
        if re.search(r'^node: ', content, re.M):
            return content
    return ''


def _seed(path):
    leaf = lambda title, operation: {
        'level': 2, 'kind': 'skill', 'title': title, 'summary': title + '.',
        'premise': 'This slot has not been verified yet.',
        'operation': operation, 'verification': 'Re-run the recorded check.',
    }
    document = {
        'schema': 1, 'id': 'success-tree-seed', 'root': 'l0-root',
        'nodes': {
            'l0-root': {
                'level': 0, 'kind': 'contract', 'title': 'General workflow',
                'summary': 'Inspect before editing.',
                'body': 'NODE_BODY l0-root\nRun rsi-tree show before editing.',
                'children': ['l1-check'],
            },
            'l1-check': {
                'level': 1, 'kind': 'check', 'title': 'Check priority source',
                'summary': 'Run read-only priority probe.',
                'body': 'NODE_BODY l1-check\npriority=file -> file\npriority=env -> env',
                'check_command': 'check-priority',
                'outcomes': [
                    {'observation': 'file', 'child': 'l2-file', 'match': r'(?m)^priority=file\s*$'},
                    {'observation': 'env', 'child': 'l2-env', 'match': r'(?m)^priority=env\s*$'},
                ],
                'children': ['l2-file', 'l2-env'],
            },
            'l2-file': leaf('File slot', 'NODE_BODY l2-file\nDefault file action.'),
            'l2-env': leaf('Env slot', 'NODE_BODY l2-env\nDefault env action.'),
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')


def _summary_module():
    path = ROOT / 'scripts' / 'summarize_progressive_runs.py'
    spec = importlib.util.spec_from_file_location('summarize_progressive_success_tree', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Scenario:
    mode = 'all-pass'
    editor_style = 'bullet'


class SuccessTreeEnv:
    def __init__(self, owner):
        self.owner = owner

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        if command == SUBMIT:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        if command == 'check-priority':
            return {'returncode': 0, 'output': 'priority=file\n'}
        return {'returncode': 0, 'output': 'ok\n'}


class SuccessTreeBackend:
    barrier = None

    def __init__(self, task, folder, config):
        self.task = task
        self.folder = Path(folder)
        self.env = SuccessTreeEnv(self)
        self.base = 'base-commit'

    def artifact(self):
        return 'diff --git a/src/app.py b/src/app.py\n+fixed = True\n'

    def score(self, artifact):
        if Scenario.mode == 'all-pass':
            return {'success': True, 'checked_behavior': True}
        if Scenario.mode in ('mixed-fallback-pass', 'mixed-pending'):
            return {'success': self.folder.name != 'rollout-4', 'checked_behavior': True}
        return {'success': False, 'checked_behavior': True}

    def close(self):
        pass


class SuccessTreeModels:
    def __call__(self, model_config):
        name = model_config['name']

        class Client:
            def __init__(self):
                self.n_calls = 0
                self.cost = 0.0
                self.input_tokens = 0
                self.output_tokens = 0
                self.reasoning_tokens = 0

            def get_template_vars(self):
                return {}

            def query(self, messages):
                self.n_calls += 1
                self.input_tokens += 10
                self.output_tokens += 5
                if name == 'solver':
                    blob = '\n'.join(m.get('content') or '' for m in messages)
                    cmds = _commands(messages)
                    render = _render(messages)
                    if 'READ_SUCCESS_LEAF' in blob:
                        if re.search(r'^kind: skill\s*$', render, re.M):
                            return {'content': _bash(SUBMIT)}
                        if re.search(r'^kind: contract\s*$', render, re.M):
                            for line in render.splitlines():
                                match = re.match(r'child:\s+(\S+)\s+\|\s+', line.strip())
                                if match and match.group(1).startswith('l2-'):
                                    cmd = f'rsi-tree expand {match.group(1)}'
                                    if cmd not in cmds:
                                        return {'content': _bash(cmd)}
                            return {'content': _bash(SUBMIT)}
                        return {'content': _bash('rsi-tree show')}
                    if 'rsi-tree show' not in cmds:
                        return {'content': _bash('rsi-tree show')}
                    if 'check-priority' not in cmds and Scenario.mode != 'all-pass':
                        return {'content': _bash('rsi-tree expand l1-check') if 'rsi-tree expand l1-check' not in cmds
                                else _bash('check-priority')}
                    return {'content': _bash(SUBMIT)}
                if name == 'editor':
                    prompt = '\n'.join(m.get('content') or '' for m in messages)
                    if 'anti_pattern' in prompt or 'mechanism' in prompt.lower():
                        return {'content': json.dumps({
                            'category': 'configuration',
                            'trigger_conditions': 'Both config file and environment provide priority.',
                            'anti_pattern': 'Overwriting file priority with environment defaults.',
                            'invariant_behavior': 'Keep file priority ahead of environment defaults.',
                            'check': 'Confirm file priority remains selected.',
                            'applicability_boundary': 'Applies when file priority is explicitly configured.',
                            'candidate_skill_bullet': '- **File priority:** when file priority is configured, keep it ahead of environment defaults.',
                            'search_hints': ['priority'],
                            'excluded_symbols': ['load_config'],
                        })}
                    return {'content': json.dumps({'thought': 'no variant', 'action': 'give_up', 'reason': 'none'})}
                return {'content': '{}'}

            def stats(self):
                return {'calls': self.n_calls, 'input_tokens': self.n_calls * 10,
                        'output_tokens': self.n_calls * 5, 'cost_usd': 0}

        return Client()


def _fake_evolve(*args, **kwargs):
    skill, config = args[2], args[3]
    folder = Path(kwargs['folder'])
    analyze = list(kwargs.get('analyze_rollouts') or [])
    root = folder / 'trace2skill'
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'usage.json', {'total': {
        'calls': 1, 'input_tokens': 12, 'output_tokens': 5, 'reasoning_tokens': 0, 'cost_usd': 0,
    }, 'clients': []})
    files = read_skill_directory(skill, directory_schema=directory_schema(config))
    if folder.name == 'traditional-failure':
        if Scenario.mode == 'mixed-pending':
            write_json(root / 'failure-filter-summary.json', {
                'total_reports': 1, 'statuses': {'PASS': 0, 'FAIL': 1, 'UNVERIFIED': 0, 'ERROR': 0},
                'accepted_reports': 0, 'rejected_reports': 1, 'reports_passed_to_skill_editor': 0,
            })
            return {'changes': {}, 'reason': 'no pass evidence', 'evidence_rollouts': analyze,
                    'changelog': [], 'model_changelog': [], 'completion': 'no_changes'}
        write_json(root / 'failure-filter-summary.json', {
            'total_reports': 1, 'statuses': {'PASS': 1, 'FAIL': 0, 'UNVERIFIED': 0, 'ERROR': 0},
            'accepted_reports': 1, 'rejected_reports': 0, 'reports_passed_to_skill_editor': 1,
        })
        write_json(root / 'editor-records.json', [{
            'record_source': 'error',
            'instance_id': 'task-0:rollout-4',
            'items': [{
                'type': 'failure_memory',
                'title': 'File priority lesson',
                'description': 'Explicit file priority was replaced by environment defaults.',
                'content': FAIL_PHRASE,
            }],
        }])
        lesson = f'- **File priority lesson:** {FAIL_PHRASE}\n'
        return {'changes': {'SKILL.md': files['SKILL.md'].rstrip() + '\n\n' + lesson},
                'reason': 'failure pass lesson', 'evidence_rollouts': analyze,
                'changelog': ['Add failure lesson'], 'model_changelog': [], 'completion': 'complete'}
    write_json(root / 'editor-records.json', [{
        'record_source': 'success',
        'instance_id': 'task-0:rollout-0',
        'items': [{
            'type': 'success_memory',
            'title': 'Check raw parsed structure',
            'description': 'Inspect raw parsed nodes before downstream normalization.',
            'content': SUCCESS_PHRASE,
        }],
    }])
    if Scenario.editor_style == 'bullet':
        added_line = f'- **Check raw parsed structure:** {SUCCESS_PHRASE}\n'
    else:
        added_line = 'Check raw parsed nodes early.\n'
    return {'changes': {'SKILL.md': files['SKILL.md'].rstrip() + '\n\n' + added_line},
            'reason': 'success lesson', 'evidence_rollouts': analyze,
            'changelog': ['Add success lesson'], 'model_changelog': [], 'completion': 'complete'}


class ProgressiveSuccessTreeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        _seed(self.seed)
        Scenario.mode = 'all-pass'
        Scenario.editor_style = 'bullet'
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        gate.start()
        self.addCleanup(gate.stop)

    def _config(self, *, asymmetric='B', success_to_tree=True):
        config = test_config()
        config['progressive_tree'] = {
            'enabled': True,
            'tree': str(self.seed),
            'open_root_expansion': True,
            'success_to_tree': success_to_tree,
        }
        config['expansion'] = {'mode': 'off', 'asymmetric': asymmetric}
        for role, name in (('model', 'solver'), ('judge_model', 'editor'),
                           ('skill_editor_model', 'editor'), ('skill_error_model', 'error'),
                           ('skill_success_model', 'success')):
            config[role]['name'] = name
        return config

    def test_config_validation_for_success_to_tree(self):
        cfg = self._config(success_to_tree=True)
        parsed = progressive_settings(cfg)
        self.assertTrue(parsed['success_to_tree'])

        cfg_default = self._config(success_to_tree=True)
        cfg_default['progressive_tree'].pop('success_to_tree')
        self.assertFalse(progressive_settings(cfg_default)['success_to_tree'])

        bad_type = self._config(success_to_tree=True)
        bad_type['progressive_tree']['success_to_tree'] = 'yes'
        with self.assertRaises(ValueError):
            progressive_settings(bad_type)

        disabled = test_config()
        disabled['progressive_tree'] = {'enabled': False, 'success_to_tree': True}
        with self.assertRaises(ValueError):
            progressive_settings(disabled)

        general_cfg = load_config(ROOT / 'configs/agent/progressive-g4-general-fallback-b.yaml')
        self.assertTrue(progressive_settings(general_cfg)['success_to_tree'])

    def test_all_pass_writes_success_leaf_into_tree_and_deduplicates_without_touching_skill_md(self):
        for style in ('bullet', 'prose'):
            with self.subTest(editor_style=style):
                Scenario.mode = 'all-pass'
                Scenario.editor_style = style
                output = Path(self.tmp.name) / f'all-pass-{style}'
                tasks = [
                    {'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Solve task zero'},
                    {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'READ_SUCCESS_LEAF task one'},
                ]
                with patch('rsi.agent.runner.evolve_skill', side_effect=_fake_evolve):
                    run_experiment(tasks, self._config(), str(output),
                                   backend_factory=SuccessTreeBackend, model_factory=SuccessTreeModels())

                first = read_json(output / 'task-0' / 'update.json')
                second = read_json(output / 'task-1' / 'update.json')
                self.assertFalse(first['accepted'])
                self.assertEqual(first['before_skill_version'], first['after_skill_version'])
                self.assertTrue(first['tree_accepted'])
                self.assertEqual(first['tree_decision'], 'success_leaf_accepted')
                self.assertNotEqual(first['before_tree_version'], first['after_tree_version'])
                self.assertEqual(first['success_tree_leaf']['session'], 'success-trace')
                self.assertTrue(first['success_tree_leaf']['written'])

                tree = load_tree(output / 'trees' / 'versions' / f"{first['after_tree_version']}.yaml")
                leaf_id = first['success_tree_leaf']['leaf_id']
                leaf = tree.nodes[leaf_id]
                self.assertIn(leaf_id, tree.nodes[tree.root].children)
                self.assertEqual(leaf.provenance['source'], 'success_trace')
                self.assertEqual(leaf.provenance['verification_tier'], 'success_trace')
                self.assertEqual(leaf.provenance['source_task_id'], 'task-0')
                self.assertEqual(leaf.provenance['evidence_rollouts'], [0, 1, 2, 3, 4])
                self.assertIs(leaf.calibration['provisional'], True)
                self.assertIs(leaf.calibration['cross_path_verified'], False)
                self.assertIn(SUCCESS_PHRASE, leaf.operation)

                skill_md = (output / 'skills' / 'versions' / first['after_skill_version'] / 'SKILL.md').read_text(encoding='utf-8')
                self.assertNotIn(SUCCESS_PHRASE, skill_md)

                # Task 1 naturally discovers and expands the success leaf, and deduplicates the identical lesson.
                traj = read_json(output / 'task-1' / 'rollout-0' / 'trajectory.json')
                system = next(m['content'] for m in traj['messages'] if m['role'] == 'system')
                self.assertNotIn(SUCCESS_PHRASE, system)
                opens = [e for e in traj['tree_navigation'] if e['kind'] == 'expand' and e['node_after'] == leaf_id]
                self.assertTrue(opens)
                self.assertIn(SUCCESS_PHRASE, opens[0]['output'])

                self.assertFalse(second['tree_accepted'])
                self.assertEqual(second['before_tree_version'], second['after_tree_version'])
                self.assertEqual(second['before_skill_version'], second['after_skill_version'])
                receipt = read_json(output / 'task-1' / 'trace2skill' / 'success-tree.json')
                self.assertEqual(receipt['detail'], 'success_already_materialized')

                state, _cfg, _tasks = checkpoints.resume_request(output)
                self.assertEqual(state['current_tree_version'], first['after_tree_version'])

                mod = _summary_module()
                summary = mod.summarize_run(output)
                self.assertEqual(summary['leaf_funnel']['success_leaf_accepted'], 1)
                self.assertEqual(summary['leaf_funnel']['rejected'], 0)
                self.assertIn('Success leaf', mod.format_markdown([summary]))

    def test_mixed_task_commits_both_failure_and_success_leaves_atomically(self):
        Scenario.mode = 'mixed-fallback-pass'
        output = Path(self.tmp.name) / 'mixed-both'
        tasks = [{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Mixed pass and fail task'}]
        with patch('rsi.agent.runner.evolve_skill', side_effect=_fake_evolve):
            run_experiment(tasks, self._config(asymmetric='B'), str(output),
                           backend_factory=SuccessTreeBackend, model_factory=SuccessTreeModels())

        update = read_json(output / 'task-0' / 'update.json')
        self.assertFalse(update['accepted'])
        self.assertEqual(update['before_skill_version'], update['after_skill_version'])
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'fallback_pass_leaf_accepted')
        fail_leaf_id = update['tree_leaf']['leaf_id']
        succ_leaf_id = update['success_tree_leaf']['leaf_id']
        self.assertNotEqual(fail_leaf_id, succ_leaf_id)

        tree = load_tree(output / 'trees' / 'versions' / f"{update['after_tree_version']}.yaml")
        self.assertIn(fail_leaf_id, tree.nodes[tree.root].children)
        self.assertIn(succ_leaf_id, tree.nodes[tree.root].children)
        self.assertEqual(tree.nodes[fail_leaf_id].provenance['source'], 'origin_pass_fallback')
        self.assertEqual(tree.nodes[succ_leaf_id].provenance['source'], 'success_trace')

        state, _cfg, _tasks = checkpoints.resume_request(output)
        self.assertEqual(state['current_tree_version'], update['after_tree_version'])
        funnel = _summary_module().summarize_run(output)['leaf_funnel']
        self.assertEqual(funnel['fallback_pass_leaf_accepted'], 1)
        self.assertEqual(funnel['success_leaf_accepted'], 1)

    def test_mixed_task_with_pending_failure_writes_success_leaf_and_keeps_pending_entry(self):
        Scenario.mode = 'mixed-pending'
        output = Path(self.tmp.name) / 'mixed-pending'
        tasks = [{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Mixed pending failure task'}]
        with patch('rsi.agent.runner.evolve_skill', side_effect=_fake_evolve):
            run_experiment(tasks, self._config(asymmetric='B'), str(output),
                           backend_factory=SuccessTreeBackend, model_factory=SuccessTreeModels())

        update = read_json(output / 'task-0' / 'update.json')
        self.assertFalse(update['accepted'])
        self.assertEqual(update['before_skill_version'], update['after_skill_version'])
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'success_leaf_accepted')
        self.assertEqual(update['tree_failure_decision'], 'no_valid_variant')

        pending = read_json(output / 'trees' / 'pending.json')
        self.assertEqual([e['source_task_id'] for e in pending['entries']], ['task-0'])
        self.assertEqual(pending['entries'][0]['status'], 'pending_variant')

        state, _cfg, _tasks = checkpoints.resume_request(output)
        self.assertEqual(state['current_tree_version'], update['after_tree_version'])

    def test_success_to_tree_passes_skip_editor_and_consolidates_multi_rollout_records(self):
        from rsi.expansion.tree_learning import run_progressive_asymmetric

        root = Path(self.tmp.name) / 'skip-editor-success'
        skill = root / 'skill'
        skill.mkdir(parents=True)
        (skill / 'SKILL.md').write_text('---\nname: d\ndescription: d\n---\n# D\n', encoding='utf-8')
        output = root / 'out'
        folder = output / 'task-0'
        folder.mkdir(parents=True)
        cfg = self._config(asymmetric='B', success_to_tree=True)
        task = {'id': 'task-0', 'benchmark': 'swe', 'repo': 'demo/r', 'prompt': 'Solve task'}
        results = [{'rollout': r, 'artifact': 'diff', 'status': 'Submitted', 'messages': []} for r in range(3)]
        scores = {r: {'rollout': r, 'graded': True, 'success': True} for r in range(3)}
        supervision = {'schema': 2, 'task_id': 'task-0',
                       'routes': [{'rollout': r, 'graded': True, 'success': True} for r in range(3)]}

        evolve_calls = []

        def fake_evolve_skip(t, res, sk, c, mf=None, *, folder, supervision, prepared_evidence,
                             analyze_rollouts=None, skip_editor=False):
            evolve_calls.append({'analyze_rollouts': list(analyze_rollouts or []), 'skip_editor': skip_editor})
            t2s = Path(folder) / 'trace2skill'
            t2s.mkdir(parents=True, exist_ok=True)
            recs = [
                {'record_source': 'success', 'instance_id': f'task-0:rollout-{r}', 'items': [
                    {'type': 'success_memory', 'title': f'Trace gate r{r}',
                     'description': 'When behavior is gated by defaults.',
                     'content': 'Trace the decision gate before modifying production behavior.'},
                ]}
                for r in (0, 1, 2)
            ]
            write_json(t2s / 'editor-records.json', recs)
            return {'changes': {}, 'editor_records': recs, 'evidence_rollouts': list(analyze_rollouts or []),
                    'completion': 'analysis_only' if skip_editor else 'complete', 'reason': 'Analysis-only'}

        consolidate_prompts = []

        class _Consolidator:
            def __init__(self, _cfg):
                pass

            def query(self, messages):
                consolidate_prompts.append(json.loads(messages[-1]['content']))
                return {'content': json.dumps({
                    'title': 'Trace decision gates before editing',
                    'description': 'When a feature does not trigger as expected due to default guards.',
                    'content': 'Trace the exact conditional decision gate across layers before modifying behavior.',
                    'facet': 'validate',
                    'secondary_facet': 'workflow',
                }), 'usage': {'input_tokens': 12, 'output_tokens': 8}}

        proposal, tree_result = run_progressive_asymmetric(
            task, results, scores, skill, cfg, folder, output,
            model_factory=_Consolidator, backend_factory=None, supervision=supervision,
            prepared_evidence=([], []), evolve=fake_evolve_skip, tree_path=self.seed,
            accepted_leaves={},
        )
        self.assertEqual(evolve_calls, [{'analyze_rollouts': [0, 1, 2], 'skip_editor': True}])
        self.assertEqual(len(consolidate_prompts), 1)
        self.assertEqual(len(consolidate_prompts[0]['passing_rollout_lessons']), 3)
        self.assertEqual(proposal['changes'], {})
        self.assertTrue(tree_result['accepted'])
        self.assertEqual(tree_result['decision'], 'success_leaf_accepted')
        loaded = load_tree(output / 'trees' / 'versions' / f"{tree_result['version']}.yaml")
        leaf = loaded.nodes[tree_result['success_leaf']['leaf_id']]
        self.assertEqual(leaf.provenance['source'], 'success_trace')
        self.assertEqual(leaf.provenance['facet'], 'validate')
        self.assertEqual(leaf.provenance['secondary_facet'], 'workflow')
        self.assertIn('Trace the exact conditional decision gate', leaf.operation)
        receipt = read_json(folder / 'trace2skill' / 'success-tree.json')
        self.assertTrue(receipt['editor_skipped'])


if __name__ == '__main__':
    unittest.main()
