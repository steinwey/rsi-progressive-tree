import json
import tempfile
import unittest
from pathlib import Path

from rsi import ROOT
from rsi.agent.runner import run_group
from rsi.core.config import load_config
from rsi.skills.progressive_tree import load_tree
from rsi.skills.tree_planner import validate_routes
from test_core_baseline import test_config as make_config
from test_progressive_allocation import AllocationBackend, _client, _seed, _system_text, decide_learn


def directions():
    return [{'path': path, 'hypothesis': f'candidate-{i}', 'first_check': f'inspect-{i}',
             'switch_if': f'contradiction-{i}'}
            for i, path in enumerate([['l1-check', 'l2-file'], ['l1-check', 'l2-env'], ['l1-check'], []])]


class TreePlannerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seed = self.root / 'tree.yaml'
        _seed(self.seed)
        self.skill = self.root / 'skill'
        self.skill.mkdir()
        (self.skill / 'SKILL.md').write_text('BASE_SKILL_SECRET', encoding='utf-8')
        self.cfg = make_config()
        self.cfg['progressive_tree'] = {'enabled': True, 'tree': str(self.seed), 'allocation': 'tree_planned'}

    def group(self, routes):
        factory = _client(decide_learn)
        requests = []

        def planner(messages):
            requests.append(json.loads(messages[1]['content']))
            return {'content': json.dumps({'routes': routes})}

        def model(cfg):
            client = factory(cfg)
            if cfg['name'] == 'judge':
                def query(messages):
                    client.n_calls += 1
                    return planner(messages)
                client.query = query
            return client

        report, results, _ = run_group(
            {'id': 'probe', 'prompt': 'Fix priority', 'benchmark': 'swe', 'gold': 'NEVER_SEND'},
            self.root / 'run', self.skill, self.cfg, backend_factory=AllocationBackend, model_factory=model)
        self.assertEqual(len(requests), 1)
        self.assertNotIn('NEVER_SEND', str(requests))
        self.assertNotIn('LEAF_SECRET', str(requests))
        self.assertEqual(report['tree_planner']['usage']['calls'], 1)
        self.assertEqual(report['skill_injected_rollouts'], 5)
        self.assertEqual(report['input_tokens'], 10 + sum(r['usage']['input_tokens'] for r in results))
        free = results[4]
        self.assertEqual(free['progressive_tree']['role'], 'free')
        self.assertIn('l1-check', _system_text(free))
        self.assertIn('rsi-tree expand', _system_text(free))
        for secret in ('LEAF_SECRET', 'BASE_SKILL_SECRET', 'candidate-', '角色 ', '建议起点'):
            self.assertNotIn(secret, _system_text(free))
        self.assertTrue(all(_system_text(item).startswith(_system_text(free)) for item in results[:4]))
        self.assertTrue(any(event['node_after'] == 'l2-file' and event['returncode'] == 0
                            for event in free['tree_navigation']))
        self.assertTrue(any('LEAF_SECRET_FILE' in m['content'] for m in free['messages'] if m['role'] == 'user'))
        return report, results

    def test_independent_routes(self):
        report, results = self.group(directions())
        self.assertEqual(report['tree_planner']['status'], 'planned')
        for i, item in enumerate(results[:4]):
            text = _system_text(item)
            self.assertIn(f'candidate-{i}', text)
            self.assertEqual(text.count('candidate-'), 1)
            self.assertNotIn('LEAF_SECRET', text)
            self.assertEqual(item['tree_navigation'][0]['returncode'], 0)

    def test_invalid_path_falls_back_only_for_guided_routes(self):
        routes = directions()
        routes[0]['path'] = ['l1-nonexistent']
        report, results = self.group(routes)
        self.assertEqual(report['tree_planner']['status'], 'fallback')
        self.assertIn('primary_input', _system_text(results[0]))

    def test_descendant_path_auto_completes(self):
        routes = directions()
        routes[0]['path'] = ['l2-file']
        validated = validate_routes({'routes': routes}, load_tree(self.seed))
        self.assertEqual(validated[0]['path'], ['l1-check', 'l2-file'])

    def test_duplicate_check(self):
        routes = directions()
        routes[1]['first_check'] = ' INSPECT-0 '
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_routes({'routes': routes}, load_tree(self.seed))

    def test_preset(self):
        cfg = load_config(ROOT / 'configs/agent/pt-planned4-free1.yaml')
        self.assertEqual(cfg['progressive_tree']['allocation'], 'tree_planned')
        self.assertEqual(cfg['judge_model']['name'], 'qwen3.8-max')
        self.assertEqual((cfg['rollouts'], cfg['rollout_workers'], cfg['step_limit']), (5, 5, 150))
