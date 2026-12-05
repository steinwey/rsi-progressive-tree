"""One solver opens different skill-tree leaves from different observations.

The two acceptance runs share the task, the tree and the initial prompt. A
controllable model reads the check node, runs one read-only query, and only
then expands a leaf. Assertions use the archived messages and command log.
"""
import copy
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi import ROOT
from rsi.agent.execution import execute_one, skill_prompt
from rsi.agent.runner import run_group
from rsi.core.common import read_json
from rsi.core.config import load_config
from rsi.skills.progressive_tree import (
    ProgressiveTreeSession, enabled, initial_context, load_tree, render_node, settings, validate_tree,
)
from test_core_baseline import Backend, Models, test_config


TREE = ROOT / 'skills' / 'progressive' / 'parameter-defaults.yaml'
PROBLEM = (
    'load_config 在省略参数时依赖一个会增加调用计数的默认值。'
    '仓库可以执行计数读取和一次只读查询。'
    '请用技能树判断这次只读查询会不会让调用计数增加，并据此决定默认值应在何处读取。'
    '先读取当前节点，再展开判别检查；检查会给出计数命令和两条叶子的打开条件。'
    '观察不确定时停在当前层或回退，不要在打开叶子之前假定叶子正文。'
    '确认叶子后提交：echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
)
EAGER_SENTENCE = '把这次提前执行的默认值读取移到省略该参数的调用上。'
STABLE_SENTENCE = '检查调用点是否显式传入了该参数，或在查询前用别的绑定替换了默认值。'
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'


def _bash(command):
    return f'```bash\n{command}\n```'


def _outputs(messages):
    found = []
    for message in messages:
        if message.get('role') != 'user':
            continue
        for match in re.finditer(r'<output>\n?(.*?)</output>', message.get('content') or '', re.DOTALL):
            found.append(match.group(1).strip('\n'))
    return found


def _commands(messages):
    found = []
    for message in messages:
        if message.get('role') != 'assistant':
            continue
        match = re.search(r'```bash\n(.*?)\n```', message.get('content') or '', re.DOTALL)
        if match:
            found.append(match.group(1).strip())
    return found


def decide(messages):
    """Follow the opened check node. Leaf ids come from that node, not from a fixed prompt."""
    outputs = _outputs(messages)
    commands = _commands(messages)
    visible = '\n'.join(outputs)
    if 'NODE_BODY l2-' in visible:
        return _bash(SUBMIT)
    if any(command == 'rsi-tree back' for command in commands):
        if not commands or commands[-1] != 'rsi-tree show':
            return _bash('rsi-tree show')
        return _bash(SUBMIT)
    root = next((text for text in outputs if 'NODE_BODY l0-' in text), None)
    if root is None:
        return _bash('rsi-tree show')
    check = next((text for text in outputs if 'NODE_BODY l1-' in text), None)
    if check is None:
        child = re.search(r'^child:\s+(\S+)\s+\|', root, re.M)
        if child is None:
            return _bash('rsi-tree show')
        return _bash(f'rsi-tree expand {child.group(1)}')
    counter = re.search(r'^counter_command:\s*(\S+)\s*$', check, re.M).group(1)
    query = re.search(r'^query_command:\s*(\S+)\s*$', check, re.M).group(1)
    probes = [command for command in commands if command in {counter, query}]
    if probes == []:
        return _bash(counter)
    if probes == [counter]:
        return _bash(query)
    if probes == [counter, query]:
        return _bash(counter)
    increased = re.search(r'^count_increased:\s*(\S+)\s*$', check, re.M).group(1)
    unchanged = re.search(r'^count_unchanged:\s*(\S+)\s*$', check, re.M).group(1)
    counts = [int(value) for value in re.findall(r'call_count=(\d+)', visible)]
    queries = re.findall(r'query=([^\s<]+)', visible)
    if len(counts) < 2 or not queries or 'unreadable' in queries[-1]:
        return _bash('rsi-tree back')
    before, after = counts[-2], counts[-1]
    if after > before:
        return _bash(f'rsi-tree expand {increased}')
    if after == before:
        return _bash(f'rsi-tree expand {unchanged}')
    if commands and commands[-1] == 'rsi-tree show':
        return _bash(SUBMIT)
    return _bash('rsi-tree show')


class EvidenceSolver:
    def __init__(self):
        self.queries = []
        self.decisions = []
        self.n_calls = 0
        self.cost = 0
        self.deadline = None
        self.last_finish_reason = 'stop'

    def get_template_vars(self):
        return {}

    def query(self, messages, **kwargs):
        self.n_calls += 1
        self.queries.append(copy.deepcopy(messages))
        decision = decide(messages)
        self.decisions.append(decision)
        return {'content': decision}

    def stats(self):
        return {'calls': self.n_calls, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}


class ProbeEnvironment:
    def __init__(self, mode):
        self.mode = mode
        self.count = 0

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        if command == 'probe-counter':
            return {'returncode': 0, 'output': f'call_count={self.count}\n'}
        if command == 'probe-query':
            if self.mode == 'eager':
                self.count += 1
            if self.mode == 'unknown':
                return {'returncode': 0, 'output': 'query=unreadable\n'}
            return {'returncode': 0, 'output': 'query=ok\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}


class ProbeBackend:
    def __init__(self, mode):
        self.env = ProbeEnvironment(mode)

    def artifact(self):
        return ''

    def score(self, artifact):
        return {'success': True}

    def close(self):
        return None


def command_log(folder):
    rows = []
    index = folder / 'commands' / 'index.jsonl'
    for line in index.read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        output = ''
        if record.get('output'):
            output = (folder / 'commands' / record['output']['path']).read_text(encoding='utf-8')
        rows.append({'command': record['command'], 'returncode': record['returncode'],
                     'assistant_message': record['assistant_message'], 'output': output})
    return rows


def _joined(messages):
    return '\n'.join(message.get('content') or '' for message in messages)


class TreeDefinitionTests(unittest.TestCase):
    def setUp(self):
        self.tree = load_tree(TREE)

    def test_hand_tree_has_stable_layers_and_hides_leaf_bodies_until_expand(self):
        self.assertEqual(self.tree.id, 'parameter-defaults')
        self.assertEqual(self.tree.nodes['l0-default-evaluation'].title, '参数默认值的读取与求值')
        check = self.tree.nodes['l1-call-count-probe']
        self.assertEqual(check.title, '记录调用计数，执行一次只读查询，再比较计数')
        self.assertEqual(check.counter_command, 'probe-counter')
        self.assertEqual(check.query_command, 'probe-query')
        self.assertEqual(self.tree.nodes[check.count_increased].title, '定位提前求值')
        self.assertEqual(self.tree.nodes[check.count_unchanged].title, '定位调用点显式绑定')
        guide = initial_context(self.tree)
        self.assertNotIn('NODE_BODY', guide)
        self.assertNotIn('定位提前求值', guide)
        self.assertNotIn('定位调用点显式绑定', guide)
        self.assertNotIn(EAGER_SENTENCE, guide)
        self.assertNotIn(STABLE_SENTENCE, guide)
        self.assertIn('rsi-tree expand', guide)
        opened = render_node(self.tree, 'l0-default-evaluation')
        self.assertIn('NODE_BODY l0-default-evaluation', opened)
        self.assertNotIn('NODE_BODY l1-', opened)
        self.assertNotIn('NODE_BODY l2-', opened)
        shown = render_node(self.tree, 'l1-call-count-probe')
        self.assertIn('count_increased: l2-eager-evaluation', shown)
        self.assertIn('child: l2-eager-evaluation | 定位提前求值', shown)
        self.assertNotIn(EAGER_SENTENCE, shown)
        self.assertNotIn('NODE_BODY l2-', shown)
        eager = render_node(self.tree, 'l2-eager-evaluation')
        other = render_node(self.tree, 'l2-call-site-binding')
        self.assertIn(EAGER_SENTENCE, eager)
        self.assertIn('premise: 只读查询之后的调用计数严格大于查询之前。', eager)
        self.assertNotIn(STABLE_SENTENCE, eager)
        self.assertIn(STABLE_SENTENCE, other)
        self.assertNotIn(EAGER_SENTENCE, other)

    def test_navigation_can_stay_back_and_switch_without_sharing_route_state(self):
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            first = ProgressiveTreeSession(self.tree, left)
            second = ProgressiveTreeSession(self.tree, right)
            denied = first.execute('rsi-tree expand l2-eager-evaluation')
            self.assertEqual(denied['returncode'], 2)
            self.assertNotIn('NODE_BODY l2-', denied['output'])
            self.assertEqual(first.current, self.tree.root)
            compound = first.execute('rsi-tree show && probe-query')
            self.assertEqual(compound['returncode'], 2)
            self.assertEqual(first.current, self.tree.root)
            first.execute('rsi-tree expand l1-call-count-probe')
            stayed = first.execute('rsi-tree show')
            self.assertEqual(first.current, 'l1-call-count-probe')
            self.assertNotIn('NODE_BODY l2-', stayed['output'])
            self.assertEqual(second.current, self.tree.root)
            self.assertEqual(second.snapshot()['stack'], [self.tree.root])
            opened = first.execute('rsi-tree expand l2-eager-evaluation')
            self.assertIn(EAGER_SENTENCE, opened['output'])
            backed = first.execute('rsi-tree back')
            self.assertIn('moved: yes', backed['output'])
            self.assertIn('NODE_BODY l1-call-count-probe', backed['output'])
            self.assertNotIn('NODE_BODY l2-', backed['output'])
            self.assertEqual(first.snapshot()['current'], 'l1-call-count-probe')
            switched = first.execute('rsi-tree expand l2-call-site-binding')
            self.assertIn(STABLE_SENTENCE, switched['output'])
            self.assertNotIn(EAGER_SENTENCE, switched['output'])
            self.assertEqual(read_json(Path(left) / 'tree-state.json')['current'], 'l2-call-site-binding')
            self.assertFalse((Path(right) / 'tree-state.json').exists())
            self.assertEqual(second.current, self.tree.root)

    def test_invalid_tree_and_config_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_tree({'schema': 1, 'id': 'x', 'root': 'a', 'nodes': {
                'a': {'level': 0, 'kind': 'contract', 'title': 't', 'summary': 's', 'body': 'b', 'children': ['a']}}})
        self.assertFalse(enabled({}))
        self.assertEqual(settings({}), {'enabled': False})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {'enabled': True, 'tree': 'skills/progressive/missing.yaml'}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {'enabled': True, 'tree': 'skills/progressive/parameter-defaults.yaml'},
                      'skill_routing': {'enabled': True}})
        bare = load_config(ROOT / 'configs/agent/qwen.yaml')
        self.assertNotIn('progressive_tree', bare)


class ProgressiveSolverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.skill = Path(self.tmp.name) / 'skill'
        self.skill.mkdir()
        (self.skill / 'SKILL.md').write_text('SKILL_MD_SHOULD_NOT_LEAK\n', encoding='utf-8', newline='\n')
        self.config = test_config()
        self.config.update(evolve=False, execution_mode='single', rollouts=1, rollout_workers=1)
        self.config['progressive_tree'] = {'enabled': True, 'tree': 'skills/progressive/parameter-defaults.yaml'}
        self.task = {'id': 'defaults-probe', 'benchmark': 'swe', 'prompt': PROBLEM}
        self.tree = load_tree(TREE)

    def run_case(self, mode):
        solvers = []

        def factory(_config):
            model = EvidenceSolver()
            solvers.append(model)
            return model

        def backend_factory(task, folder, config, mode=mode):
            return ProbeBackend(mode)

        folder = Path(self.tmp.name) / mode
        with patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25')), \
                patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25')), \
                patch('rsi.agent.runner.route_skill', side_effect=AssertionError('bm25 route')), \
                patch('rsi.agent.execution.skill_prompt', side_effect=AssertionError('full skill')):
            report, results, _ = run_group(copy.deepcopy(self.task), folder, self.skill, self.config,
                                           backend_factory=backend_factory, model_factory=factory)
        self.assertEqual(len(solvers), 1, [type(item).__name__ for item in solvers])
        trajectory = read_json(folder / 'rollout-0' / 'trajectory.json')
        self.assertEqual(trajectory['status'], 'Submitted', (trajectory.get('error'), solvers[0].decisions[-3:]))
        self.assertIsNone(trajectory['error'])
        self.assertEqual(results[0]['tree_navigation'], trajectory['tree_navigation'])
        self.assertFalse((folder / 'skill-route.json').exists())
        self.assertEqual(report['progressive_tree']['rollouts'][0]['tree_id'], 'parameter-defaults')
        return folder / 'rollout-0', solvers[0], trajectory

    def test_same_prompt_opens_different_leaves_after_different_observations(self):
        eager_dir, eager, eager_trajectory = self.run_case('eager')
        stable_dir, stable, stable_trajectory = self.run_case('stable')
        eager_system = next(message['content'] for message in eager_trajectory['messages'] if message['role'] == 'system')
        stable_system = next(message['content'] for message in stable_trajectory['messages'] if message['role'] == 'system')
        eager_user = next(message['content'] for message in eager_trajectory['messages'] if message['role'] == 'user')
        stable_user = next(message['content'] for message in stable_trajectory['messages'] if message['role'] == 'user')
        self.assertEqual(eager_system, stable_system)
        self.assertEqual(eager_user, stable_user)
        self.assertIn(PROBLEM, eager_user)
        self.assertEqual(eager.queries[0], stable.queries[0])
        self.assertEqual(eager.decisions[:5], stable.decisions[:5])
        for index in range(5):
            self.assertEqual(eager.queries[index], stable.queries[index])
        initial = _joined(eager.queries[0])
        self.assertNotIn('NODE_BODY', initial)
        self.assertNotIn('定位提前求值', initial)
        self.assertNotIn('定位调用点显式绑定', initial)
        self.assertNotIn(EAGER_SENTENCE, initial)
        self.assertNotIn(STABLE_SENTENCE, initial)
        self.assertNotIn('SKILL_MD_SHOULD_NOT_LEAK', initial)
        self.assertIn('参数默认值的读取与求值', initial)
        # The check node is visible before the first probe. Its leaf titles are navigation labels.
        before_probe = _joined(eager.queries[2])
        self.assertIn('NODE_BODY l1-call-count-probe', before_probe)
        self.assertNotIn('NODE_BODY l2-', before_probe)
        self.assertNotIn(EAGER_SENTENCE, before_probe)
        self.assertNotIn(STABLE_SENTENCE, before_probe)
        self.assertNotEqual(eager.queries[5], stable.queries[5])
        self.assertIn('call_count=1', _joined(eager.queries[5]))
        self.assertNotIn('call_count=1', _joined(stable.queries[5]))
        self.assertIn('call_count=0', _joined(stable.queries[5]))
        self.assertIn('query=ok', _joined(eager.queries[5]))
        self.assertNotIn('NODE_BODY l2-', _joined(eager.queries[5]))
        self.assertNotIn('NODE_BODY l2-', _joined(stable.queries[5]))
        eager_log = command_log(eager_dir)
        stable_log = command_log(stable_dir)
        eager_commands = [row['command'] for row in eager_log]
        stable_commands = [row['command'] for row in stable_log]
        prefix = ['rsi-tree show', 'rsi-tree expand l1-call-count-probe', 'probe-counter', 'probe-query', 'probe-counter']
        self.assertEqual(eager_commands[:5], prefix)
        self.assertEqual(stable_commands[:5], prefix)
        self.assertEqual(eager_commands[5], 'rsi-tree expand l2-eager-evaluation')
        self.assertEqual(stable_commands[5], 'rsi-tree expand l2-call-site-binding')
        self.assertEqual(eager_log[2]['output'].strip(), 'call_count=0')
        self.assertEqual(eager_log[3]['output'].strip(), 'query=ok')
        self.assertEqual(eager_log[4]['output'].strip(), 'call_count=1')
        self.assertEqual(stable_log[4]['output'].strip(), 'call_count=0')
        self.assertLess(eager_log[4]['assistant_message'], eager_log[5]['assistant_message'])
        self.assertIn('title: 定位提前求值', eager_log[5]['output'])
        self.assertIn(EAGER_SENTENCE, eager_log[5]['output'])
        self.assertNotIn(STABLE_SENTENCE, eager_log[5]['output'])
        self.assertIn('title: 定位调用点显式绑定', stable_log[5]['output'])
        self.assertIn(STABLE_SENTENCE, stable_log[5]['output'])
        self.assertNotIn(EAGER_SENTENCE, stable_log[5]['output'])
        self.assertIn(EAGER_SENTENCE, _joined(eager.queries[6]))
        self.assertNotIn(STABLE_SENTENCE, _joined(eager.queries[6]))
        self.assertIn(STABLE_SENTENCE, _joined(stable.queries[6]))
        self.assertNotIn(EAGER_SENTENCE, _joined(stable.queries[6]))
        self.assertIn(EAGER_SENTENCE, _joined(eager_trajectory['messages']))
        self.assertNotIn(STABLE_SENTENCE, _joined(eager_trajectory['messages']))
        self.assertEqual(eager_trajectory['progressive_tree']['current'], 'l2-eager-evaluation')
        self.assertEqual(stable_trajectory['progressive_tree']['current'], 'l2-call-site-binding')
        self.assertEqual([event['command'] for event in eager_trajectory['tree_navigation']], eager_commands)
        for label, rows in (('eager', eager_log), ('stable', stable_log)):
            print(f'PROGRESSIVE_TREE_EXCERPT {label}', flush=True)
            for row in rows:
                picked = [line.strip() for line in row['output'].splitlines()
                          if line.startswith(('title:', 'call_count=', 'query='))
                          or 'NODE_BODY l2-' in line or EAGER_SENTENCE in line or STABLE_SENTENCE in line]
                preview = ' | '.join(picked) if picked else row['output'].splitlines()[0].strip()
                print(f"  {row['command']} -> {preview}", flush=True)

    def test_unreadable_observation_backs_up_without_opening_a_leaf(self):
        folder, model, trajectory = self.run_case('unknown')
        log = command_log(folder)
        commands = [row['command'] for row in log]
        self.assertEqual(commands, [
            'rsi-tree show', 'rsi-tree expand l1-call-count-probe', 'probe-counter', 'probe-query',
            'probe-counter', 'rsi-tree back', 'rsi-tree show', SUBMIT])
        self.assertIn('query=unreadable', log[3]['output'])
        self.assertEqual(trajectory['tree_navigation'][5]['kind'], 'back')
        self.assertEqual(trajectory['tree_navigation'][5]['node_before'], 'l1-call-count-probe')
        self.assertEqual(trajectory['tree_navigation'][5]['node_after'], 'l0-default-evaluation')
        transcript = _joined(trajectory['messages'])
        self.assertNotIn('NODE_BODY l2-', transcript)
        self.assertNotIn(EAGER_SENTENCE, transcript)
        self.assertNotIn(STABLE_SENTENCE, transcript)
        self.assertIn('NODE_BODY l0-default-evaluation', log[-2]['output'])
        self.assertEqual(trajectory['progressive_tree']['current'], 'l0-default-evaluation')
        self.assertNotIn('NODE_BODY l2-', _joined(model.queries[-1]))
        # Same initial solver context as a run that later opens a leaf.
        eager_dir, eager_model, _ = self.run_case('eager')
        self.assertEqual(model.queries[0], eager_model.queries[0])
        self.assertEqual([row['command'] for row in command_log(eager_dir)][:4], commands[:4])

    def test_disabled_mode_keeps_the_skill_document_and_skips_the_tree(self):
        config = test_config()
        folder = Path(self.tmp.name) / 'legacy'

        class Once:
            def __init__(self):
                self.n_calls = 0
                self.cost = 0

            def get_template_vars(self):
                return {}

            def query(self, messages, **kwargs):
                self.n_calls += 1
                return {'content': _bash(SUBMIT)}

            def stats(self):
                return {'calls': self.n_calls, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}

        class Env:
            def get_template_vars(self):
                return {}

            def execute(self, command, cwd=''):
                if SUBMIT in command:
                    return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
                return {'returncode': 0, 'output': ''}

        class Handle:
            def __init__(self, task, folder, config):
                self.env = Env()

            def artifact(self):
                return 'patch'

            def close(self):
                return None

        result, _ = execute_one(self.task, 0, folder, self.skill, config, Handle, lambda _config: Once())
        self.assertEqual(result['status'], 'Submitted', result['error'])
        self.assertNotIn('progressive_tree', result)
        self.assertNotIn('tree_navigation', result)
        self.assertFalse((folder / 'tree-navigation.jsonl').exists())
        system = next(message['content'] for message in result['messages'] if message['role'] == 'system')
        self.assertIn('SKILL_MD_SHOULD_NOT_LEAK', system)
        self.assertTrue(system.endswith(skill_prompt(self.skill)))
        self.assertNotIn('progressive tree', system)

    def test_progressive_path_does_not_call_bm25_and_training_width_stays_five(self):
        config = copy.deepcopy(self.config)
        Backend.barrier = threading.Barrier(1)
        Backend.instances = []
        folder = Path(self.tmp.name) / 'bm25'
        with patch('rsi.agent.runner.route_skill', side_effect=AssertionError('route')) as route, \
                patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25')) as bm25, \
                patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25')) as repo_bm25:
            report, results, _ = run_group(self.task, folder, self.skill, config, backend_factory=Backend,
                                           model_factory=Models(no_changes=True))
        self.assertEqual(route.call_count, 0)
        self.assertEqual(bm25.call_count, 0)
        self.assertEqual(repo_bm25.call_count, 0)
        self.assertFalse((folder / 'skill-route.json').exists())
        system = next(message['content'] for message in results[0]['messages'] if message['role'] == 'system')
        self.assertIn('Upper summary', system)
        self.assertNotIn('NODE_BODY', system)
        self.assertNotIn('SKILL_MD_SHOULD_NOT_LEAK', system)
        self.assertEqual(report['progressive_tree']['rollouts'][0]['current'], 'l0-default-evaluation')
        rejected = copy.deepcopy(config)
        rejected.update(execution_mode='parallel', rollouts=3)
        with self.assertRaisesRegex(ValueError, 'five parallel'):
            run_group(self.task, Path(self.tmp.name) / 'wide', self.skill, rejected, backend_factory=Backend,
                      model_factory=Models(no_changes=True))
        both = copy.deepcopy(config)
        both['skill_routing'] = {'enabled': True}
        with patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25')) as bm25:
            with self.assertRaisesRegex(ValueError, 'BM25'):
                run_group(self.task, Path(self.tmp.name) / 'both', self.skill, both, backend_factory=Backend,
                          model_factory=Models(no_changes=True))
        self.assertEqual(bm25.call_count, 0)

    def test_load_config_enables_the_tree_without_changing_an_old_file(self):
        text = (ROOT / 'configs/agent/qwen.yaml').read_text(encoding='utf-8')
        path = Path(self.tmp.name) / 'agent.yaml'
        path.write_text(text + '\nprogressive_tree:\n  enabled: true\n  tree: skills/progressive/parameter-defaults.yaml\n',
                        encoding='utf-8')
        loaded = load_config(path)
        self.assertEqual(loaded['progressive_tree']['tree'], 'skills/progressive/parameter-defaults.yaml')
        self.assertNotIn('progressive_tree', load_config(ROOT / 'configs/agent/qwen.yaml'))


if __name__ == '__main__':
    unittest.main()
