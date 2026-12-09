"""Exercise the two-tree agent loop without network, Docker or provider credentials."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi import ROOT
from rsi.agent.runner import run_experiment, run_group
from rsi.core.common import read_json, write_json
from rsi.core.config import load_config
from rsi.experiment import checkpoints
from rsi.skills import dual_tree, general_learning, progressive_tree as pt
from rsi.skills.tree_planner import validate_routes
from test_progressive_allocation import AllocationBackend, SUBMIT, _client, _bash, _seed, _system_text


def plan():
    return {'routes': [
        {'specific_path': ['l1-check', 'l2-file'], 'general_path': ['g1-' + strategy],
         'hypothesis': 'input precedence', 'strategy': strategy, 'first_check': 'check-' + str(i),
         'switch_if': 'irrelevant evidence'}
        for i, strategy in enumerate(('verify', 'implement', 'recover', 'explore'))]}


def strategy():
    return dict(key='priority-check', category='g1-verify', title='Compare configuration sources',
                premise='Two settings conflict', operation='Vary one setting at a time',
                verification='Check precedence independently', rollout=0, sequence=6)


def solve(messages):
    script = ['rsi-tree specific expand l1-check', 'rsi-tree general expand g1-verify',
              'rsi-tree specific expand l2-file', 'rsi-tree general expand g2-verify',
              'rsi-tree general back', 'check-config-priority', SUBMIT]
    if '本路已加载的 L1 分支' in messages[0]['content']:
        script[:3] = ['rsi-tree specific expand l2-file', 'rsi-tree general back',
                      'rsi-tree general expand g1-verify']
    return _bash(script[sum(m['role'] == 'assistant' for m in messages)])


class DualTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        # This in-memory backend has no shell filesystem to install the base skill on.
        self.enterContext(patch('rsi.agent.execution.install_skill'))
        self.skill = self.base / 'skill'
        self.skill.mkdir()
        (self.skill / 'SKILL.md').write_text('SECRET_BASE', encoding='utf8')
        self.cfg = load_config(ROOT / 'configs/agent/pt-dual-tree.yaml')
        self.assertEqual(self.cfg['judge_model']['name'], 'qwen3.8-max')
        self.assertEqual(self.cfg['model']['name'], 'qwen3.8-flash')
        self.cfg['model']['name'] = 'solver'
        _seed(self.base / 'seed.yaml')
        self.cfg['progressive_tree']['tree'] = str(self.base / 'seed.yaml')
        self.tasks = [{'id': f'probe-{i}', 'benchmark': 'swe', 'prompt': 'Fix priority ALL_PASS',
                       'gold': 'HIDDEN_GRADE'} for i in range(3)]
        self.plans, self.lessons = [], []
        self.answer = plan()
        self.output = self.base / 'out'

    def model(self, cfg):
        client = _client(solve)(cfg)
        if cfg['name'] == 'solver':
            return client
        self.assertEqual(cfg['name'], 'qwen3.8-max')

        def query(messages, **kwargs):
            client.n_calls += 1
            prompt = messages[0]['content']
            data = json.loads(messages[1]['content'])
            self.assertNotIn('HIDDEN_GRADE', str(data))
            if prompt.startswith('You are a strict zero-ground-truth'):
                self.assertEqual(len(data['routes']), 5)
                self.assertNotIn('trajectories', data)
                return {'content': json.dumps({
                    'best_rollout': 2, 'best_reason': 'Verified patch',
                    'routes': [dict(rollout=i, proxy_success=True, confidence='high',
                                    local_test_verified=True, reason='Verified') for i in range(5)]
                })}
            if 'specific' in data:
                self.plans.append(data)
                return {'content': json.dumps(self.answer)}
            if prompt.startswith('L1_ROUTE_MAINTENANCE'):
                self.assertEqual(data['tree'], 'general')
                return {'content': json.dumps({'routes': [
                    {'id': 'g1-verify', 'summary': 'Check a suspected priority mismatch.',
                     'body': 'Choose a focused check by observed failure.'}]})}
            if 'edits' in prompt and 'skills' in data:
                self.assertEqual(data['tree'], 'general')
                return {'content': json.dumps({'edits': []})}
            if prompt.startswith('GENERAL_SKILL_SELF_REFINE'):
                reviews = [{'index': c['index'], 'decision': 'keep', 'reason': 'already transferable'}
                           for c in data.get('candidates', [])]
                return {'content': json.dumps({'reviews': reviews})}
            self.lessons.append(data)
            return {'content': json.dumps({'strategies': [strategy()]})}
        client.query = query
        return client

    def group(self):
        report, results, _ = run_group(self.tasks[0], self.output, self.skill, self.cfg,
                                       backend_factory=AllocationBackend, model_factory=self.model)
        self.assertEqual(len(self.plans), 1)
        self.assertIn('general', self.plans[0])
        self.assertNotIn('LEAF_SECRET', str(self.plans))
        self.assertEqual(report['skill_injected_rollouts'], 5)
        free = report['progressive_tree']['diversity']['rollouts'][4]
        self.assertEqual(free['opened_by_tree']['general'][0]['leaf_id'], 'g2-verify')
        self.assertTrue(free['opened_by_tree']['specific'])
        for item in results:
            system = _system_text(item)
            self.assertIn('l1-check', system)
            self.assertIn('g1-verify', system)
            planned = item['rollout'] < 4 and report['tree_planner']['status'] == 'planned'
            expected = (self.answer['routes'][item['rollout']] if planned else {})
            for scope in ('specific', 'general'):
                self.assertEqual(item['preloaded_by_tree'][scope], expected.get(scope + '_path', [])[:1])
            logged = report['progressive_tree']['diversity']['rollouts'][item['rollout']]
            self.assertEqual(logged['preloaded_by_tree'], item['preloaded_by_tree'])
            self.assertNotIn('LEAF_SECRET_ENV', system)
            self.assertNotIn('LEAF_SECRET_FILE', system)
            self.assertEqual('NODE_BODY l1-check' in system, planned)
            self.assertNotIn('rsi-tree other', system)
            self.assertNotIn('SECRET_BASE', system)
            self.assertEqual(item['status'], 'Submitted')
            state = item['progressive_tree']
            self.assertEqual(state['current'], 'l2-file')
            self.assertEqual(state['general']['current'], 'g1-verify')
            self.assertEqual(state, read_json(self.output / f"rollout-{item['rollout']}/tree-state.json"))
            events = item['tree_navigation']
            self.assertEqual([e['sequence'] for e in events], list(range(1, len(events)+1)))
            self.assertIn('LEAF_SECRET_FILE', events[0 if planned else 2]['output'])
            self.assertIn('g2-verify', events[3]['output'])
            self.assertNotIn('rejected', [e['kind'] for e in events])
            if planned:
                self.assertEqual(events[0]['node_before'], 'l1-check')
                self.assertEqual(events[1]['node_before'], expected['general_path'][0])
            else:
                self.assertEqual([e['tree_scope'] for e in events[:4]], ['specific','general']*2)
        free = _system_text(results[4])
        self.assertNotIn('待验证假设', free)
        self.assertNotIn('规划不可用', free)
        self.assertNotIn('check-0', free)
        self.assertEqual(results[4]['progressive_tree']['role'], 'free')
        return report, results

    def test_matts_selection_preserves_all_route_training(self):
        report, _ = self.group()
        self.assertEqual(report['best_of_5_rollout'], 2)
        self.assertEqual(report['selector_usage']['calls'], 1)
        self.assertIsNone(report['selected'])
        self.assertEqual(report['graded_rollouts'], list(range(5)))
        self.assertFalse((self.output / 'predictions.json').exists())
        self.assertEqual(read_json(self.output / 'selection.json')['rollout'], 2)
        payload = read_json(self.output / 'proxy-judge/input.json')
        for route in payload['routes']:
            self.assertIn('patch_excerpt', route)
            self.assertIn('selected_observations', route)
            self.assertNotIn('messages', route)

    def test_matts_selection_submits_one_route_in_eval(self):
        self.cfg['evolve'] = False
        report, results = self.group()
        self.assertEqual(report['selected'], 2)
        self.assertEqual(report['graded_rollouts'], [2])
        self.assertEqual(read_json(self.output / 'predictions.json')[0]['model_patch'], results[2]['artifact'])
        self.assertFalse((self.output / 'selector.request.json').exists())

    def test_four_pairings_one_free(self):
        self.assertNotIn('rollout_timeout', self.cfg)
        report, results = self.group()
        self.assertEqual(report['tree_planner']['status'], 'planned')
        for item in results:
            reminders = [m['content'] for m in item['messages']
                         if m['role'] == 'user' and '[Live budget]' in m['content']]
            self.assertTrue(reminders)
            self.assertNotIn('time left:', '\n'.join(reminders))
        for i, item in enumerate(results[:4]):
            self.assertIn('check-' + str(i), _system_text(item))
            self.assertEqual(_system_text(item).count('首个只读检查'), 1)

    def test_preload_only_l1_and_navigate_from_each_branch(self):
        tree = pt.load_configured_tree(self.cfg)
        doc = dual_tree.seed_document(self.cfg)
        doc['nodes']['g2-verify']['operation'] = 'LEAF_ONLY_OPERATION'
        general = pt.validate_tree(doc)
        route = plan()['routes'][0]
        route['general_path'].append('g2-verify')
        loaded = {}
        guided = dual_tree.dual_guide(tree, general, 0, route, preloaded=loaded)
        for scope in ('specific', 'general'):
            branch, leaf = route[scope + '_path']
            self.assertEqual(loaded[scope], [branch])
            self.assertIn(f'node: {branch}\n', guided)
            self.assertNotIn(f'node: {leaf}\n', guided)
            self.assertNotIn(f'{branch} → {leaf}', guided)
        self.assertNotIn('LEAF_ONLY_OPERATION', guided)
        self.assertNotIn('LEAF_SECRET_FILE', guided)
        ready = pt.ProgressiveTreeSession(tree, self.base, allocation='dual_tree',
                                          general=general, preloaded=loaded)
        self.assertEqual(ready.events, [])
        self.assertIn('LEAF_ONLY_OPERATION', ready.execute('rsi-tree general expand g2-verify')['output'])
        self.assertIn('LEAF_SECRET_FILE', ready.execute('rsi-tree specific expand l2-file')['output'])
        ready.execute('rsi-tree specific back && rsi-tree specific back')
        self.assertEqual(ready.current, tree.root)
        self.assertEqual(ready.general.current, 'g2-verify')
        free = dual_tree.dual_guide(tree, general, 4, route)
        self.assertNotIn('LEAF_ONLY_OPERATION', free)
        self.assertNotIn('LEAF_SECRET_FILE', free)
        route.update(specific_path=[], general_path=['g1-verify'])
        partial = dual_tree.dual_guide(tree, general, 0, route)
        self.assertIn('node: g1-verify\n', partial)
        self.assertNotIn('LEAF_ONLY_OPERATION', partial)
        self.assertNotIn('LEAF_SECRET_FILE', partial)
        self.assertIn('L0 → L1 → L2', free)
        self.assertNotIn('rsi-tree general expand g2-verify', free)
        self.assertNotIn('本路探索方向', free)
        nav = pt.ProgressiveTreeSession(tree, self.base, allocation='dual_tree', general=general)
        hint = 'rsi-tree general expand <L2-ID>'
        branch = nav.execute('rsi-tree general expand g1-verify')['output']
        self.assertIn(hint, branch)
        self.assertNotIn(general.nodes['g2-verify'].operation, branch)
        self.assertIn('rsi-tree general back', nav.execute('rsi-tree general expand g1-explore')['output'])
        leaf = nav.execute('rsi-tree general expand g2-verify')['output']
        self.assertNotIn(hint, leaf)
        self.assertIn('LEAF_ONLY_OPERATION', leaf)
        self.assertIn(hint, nav.execute('rsi-tree general back')['output'])
        self.assertEqual(nav.current, tree.root)

    def test_root_leaf_is_not_preloaded_as_a_branch(self):
        import yaml
        doc = yaml.safe_load((self.base / 'seed.yaml').read_text())
        doc['nodes']['l0-root']['children'].append('l2-loose')
        doc['nodes']['l2-loose'] = dict(doc['nodes']['l2-file'], title='Loose', operation='LOOSE_SECRET')
        tree = pt.validate_tree(doc)
        general = dual_tree.general_for(self.cfg)
        route = dict(plan()['routes'][0], specific_path=['l2-loose'])
        loaded = {'specific': [], 'general': []}
        guide = dual_tree.dual_guide(tree, general, 0, route, preloaded=loaded)
        self.assertEqual(loaded, {'specific': [], 'general': ['g1-verify']})
        self.assertNotIn('LOOSE_SECRET', guide)
        nav = pt.ProgressiveTreeSession(tree, self.base, allocation='dual_tree',
                                        general=general, preloaded=loaded)
        self.assertEqual(nav.current, tree.root)
        self.assertEqual(nav.general.current, 'g1-verify')
        self.assertIn('LOOSE_SECRET', nav.execute('rsi-tree specific expand l2-loose')['output'])

    def test_bad_plan_falls_back_only_on_first_four(self):
        self.answer['routes'][0]['general_path'] = ['l1-check']
        report, results = self.group()
        self.assertEqual(report['tree_planner']['status'], 'fallback')
        self.assertTrue(all('规划不可用' in _system_text(r) for r in results[:4]))

    def test_edges_disabled_and_no_hint(self):
        cfg = load_config(ROOT / 'configs/agent/pt-dual-tree.yaml')
        tree = pt.load_configured_tree(cfg)
        general = dual_tree.general_for(cfg)
        nav = pt.ProgressiveTreeSession(tree, self.base, allocation='dual_tree', general=general)
        for cmd in ['rsi-tree other', 'rsi-tree general other', 'rsi-tree specific other',
                    'rsi-tree general show && ls', 'rsi-tree general expand l1-test-harness-probe']:
            self.assertNotEqual(nav.execute(cmd)['returncode'], 0)
        # Relaxed harmless cd prefix & chained pure tree commands should succeed
        self.assertEqual(nav.execute('cd /testbed && rsi-tree general show')['returncode'], 0)
        self.assertEqual(nav.execute('cd /testbed && rsi-tree specific show 2>/dev/null; rsi-tree general expand g1-explore')['returncode'], 0)
        self.assertEqual(nav.general.current, 'g1-explore')
        self.assertEqual(nav.execute('rsi-tree general back')['returncode'], 0)
        self.assertNotIn('rsi-tree other', nav.execute('rsi-tree specific show')['output'])
        self.assertEqual(nav.open_edges, [])
        self.assertEqual(nav.general.open_edges, [])
        for key, value in [('prediction', {'enabled': True}), ('open_root_expansion', True)]:
            with self.assertRaises(ValueError):
                pt.settings({**cfg, 'progressive_tree': {**cfg['progressive_tree'], key: value}})

    def test_duplicate_strategy_and_unsupported_evidence(self):
        repeated = plan()
        repeated['routes'][1]['strategy'] = 'verify'
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_routes(repeated, pt.load_configured_tree(self.cfg), dual_tree.general_for(self.cfg))
        bank = {'tree': dual_tree.seed_document(self.cfg), 'pending': {}}
        # Non-zero diagnostic observation step in a successful route is accepted evidence
        evidence = [{'rollout': 0, 'success': True, 'steps': [{'sequence': 6, 'result': 1}]}]
        bank, _ = general_learning.consolidate(bank, [strategy(), strategy()], 'first', evidence)
        self.assertEqual(len(bank['pending']), 1)
        # Unsupported sequence is skipped cleanly without discarding a valid sibling proposal
        bank_after_bad, dec_bad = general_learning.consolidate(
            bank, [dict(strategy(), sequence=55)], 'second', evidence)
        self.assertEqual(dec_bad[0]['decision'], 'skipped')
        self.assertEqual(len(bank_after_bad['pending']), 1)
        # Reusing same (key, category) with slightly different wording corroborates and promotes!
        bank_promoted, dec_prom = general_learning.consolidate(
            bank, [dict(strategy(), operation='Vary one setting at a time and re-check')], 'second', evidence)
        self.assertEqual(dec_prom[0]['decision'], 'promoted')
        self.assertIn('g2-learned-priority-check', bank_promoted['tree']['nodes'])

    def test_general_corroboration_and_self_refine_generalize_merge_drop(self):
        bank = {'tree': dual_tree.seed_document(self.cfg), 'pending': {}}
        evidence = [{'rollout': 0, 'success': True, 'steps': [{'sequence': 6, 'result': 0}, {'sequence': 12, 'result': 0}]}]
        # Task 1 seeds one pending candidate
        bank, dec1 = general_learning.consolidate(bank, [strategy()], 'task-1', evidence)
        self.assertEqual(dec1[0]['decision'], 'pending')
        # Task 2 corroborates pending via dedicated `corroborations` without consuming the 2-new-strategy cap
        fresh_a = dict(key='clean-cache-first', category='g1-verify', title='Purge stale caches',
                       premise='Stale bytecode masks edits', operation='Remove __pycache__ before tests',
                       verification='Re-run test suite after purge', rollout=0, sequence=12)
        fresh_b = dict(key='bisect-regression-hunks', category='g1-recover', title='Bisect failing edits',
                       premise='Multiple files changed and tests regress', operation='Revert hunks one at a time',
                       verification='Identify the single hunk causing failures', rollout=0, sequence=6)
        bank2, dec2 = general_learning.consolidate(
            bank, [fresh_a, fresh_b], 'task-2', evidence,
            corroborations=[{'key': 'priority-check', 'rollout': 0, 'sequence': 6, 'reason': 'same check'}],
        )
        self.assertEqual(dec2[0], {'key': 'priority-check', 'decision': 'promoted', 'via': 'corroboration'})
        self.assertIn('g2-learned-priority-check', bank2['tree']['nodes'])
        self.assertEqual(set(bank2['pending']), {'clean-cache-first', 'bisect-regression-hunks'})

        # Self-Refine: merge_pending promotes a paraphrased candidate, generalize cleans a repo-specific one, drop removes one
        paraphrased = dict(key='purge-pyc-before-pytest', category='g1-verify', title='Clear Flask pyc',
                           premise='Stale pyc in flask', operation='Delete pyc', verification='pytest passes',
                           rollout=0, sequence=12)
        repo_specific = dict(key='flask-cli-kwargs-guard', category='g1-implement', title='Guard Flask CLI kwargs',
                             premise='Flask cli factory uses kwargs', operation='Exclude VAR_KEYWORD in cli.py',
                             verification='CLI loads kwargs factory', rollout=0, sequence=6)
        refine_reply = {'reviews': [
            {'index': 0, 'decision': 'merge_pending', 'target_key': 'clean-cache-first',
             'reason': 'Same cache-purge strategy under a different slug'},
            {'index': 1, 'decision': 'generalize', 'reason': 'Strip Flask CLI specifics',
             'revised': {
                 'key': 'inspect-signature-parameter-kinds', 'category': 'g1-implement',
                 'title': 'Check parameter kinds before positional injection',
                 'premise': 'Introspecting callable signatures to decide legacy positional injection',
                 'operation': 'Verify parameter kind excludes VAR_KEYWORD before injecting positional arguments',
                 'verification': 'Invoke with a kwargs-only callable and confirm no TypeError',
             }},
        ]}
        refined, dropped, summary = general_learning._apply_general_refine([paraphrased, repo_specific], refine_reply, bank2)
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(dropped, [])
        bank3, dec3 = general_learning.consolidate(bank2, refined, 'task-3', evidence)
        self.assertEqual(dec3[0]['decision'], 'promoted')
        self.assertIn('g2-learned-clean-cache-first', bank3['tree']['nodes'])
        self.assertIn('inspect-signature-parameter-kinds', bank3['pending'])
        self.assertNotIn('flask-cli-kwargs-guard', bank3['pending'])

        # Drop decision removes purely task-specific noise
        refined_drop, dropped2, _ = general_learning._apply_general_refine(
            [repo_specific],
            {'reviews': [{'index': 0, 'decision': 'drop', 'reason': 'Single-task code fix'}]},
            bank3,
        )
        self.assertEqual(refined_drop, [])
        self.assertEqual(dropped2[0]['decision'], 'dropped_by_refine')

    def test_max_self_sampling_on_long_trajectory_and_fallback(self):
        # Build a 120-step trajectory with a mid-run failure+recovery turning point at steps 60-62
        events = []
        for seq in range(1, 121):
            rc = 1 if seq in (60, 61) else 0
            cmd = 'pytest tests/test_core.py -q' if seq in (60, 62, 119) else f'sed -n "{seq}p" src/app.py'
            out = 'FAILED test_core.py::test_x' if rc else 'ok'
            events.append({'kind': 'environment', 'sequence': seq, 'command': cmd, 'returncode': rc, 'output': out})
        results = [{'rollout': 0, 'status': 'Submitted', 'budget_calls': 120, 'tree_navigation': events}]
        supervision = {'routes': [{'rollout': 0, 'success': True}]}
        bank = {'tree': dual_tree.seed_document(self.cfg), 'pending': {}}
        seen_prompts = []
        hydrated_seqs = []

        tc = self
        def make_model(cfg):
            class FakeMax:
                n_calls = 0
                def query(self, messages, **kwargs):
                    self.n_calls += 1
                    sys_p = messages[0]['content']
                    payload = json.loads(messages[1]['content'])
                    seen_prompts.append(sys_p.splitlines()[0])
                    if sys_p.startswith('GENERAL_SKILL_STEP_SAMPLER'):
                        tc.assertEqual(len(payload['rollouts'][0]['index']), 120)
                        tc.assertEqual(payload['rollouts'][0]['telemetry']['fail_to_pass_recoveries'], 1)
                        return {'content': json.dumps({'selections': [
                            {'rollout': 0, 'sequences': [1, [60, 62], '119-120'], 'reason': 'mid-run fail and recovery'},
                        ]})}
                    if sys_p.startswith('GENERAL_SKILL_SELF_REFINE'):
                        return {'content': json.dumps({'reviews': [
                            {'index': 0, 'decision': 'keep', 'reason': 'transferable'},
                        ]})}
                    hydrated_seqs.extend(s['sequence'] for s in payload['routes'][0]['steps'])
                    return {'content': json.dumps({'corroborations': [], 'strategies': [
                        dict(strategy(), key='mid-run-recovery', rollout=0, sequence=62),
                    ]})}
                def stats(self):
                    return {'calls': self.n_calls, 'input_tokens': 10, 'output_tokens': 5}
            return FakeMax()

        out_dir = self.base / 'sample_test'
        out_dir.mkdir()
        updated, receipt = general_learning.learn(
            bank, self.tasks[0], results, supervision, self.cfg, out_dir, make_model,
        )
        self.assertEqual(receipt['status'], 'complete')
        self.assertEqual(receipt['sampling']['mode'], 'llm_selected')
        self.assertEqual(hydrated_seqs, [1, 60, 61, 62, 119, 120])
        self.assertIn('mid-run-recovery', updated['pending'])
        self.assertTrue((out_dir / 'general-learning-sample.json').is_file())
        self.assertEqual(seen_prompts[0], 'GENERAL_SKILL_STEP_SAMPLER')

        # Fallback path: if sampler raises or returns empty, deterministic salience still preserves steps 60-62
        def bad_sampler(cfg):
            class BadMax:
                n_calls = 0
                def query(self, messages, **kwargs):
                    self.n_calls += 1
                    sys_p = messages[0]['content']
                    if sys_p.startswith('GENERAL_SKILL_STEP_SAMPLER'):
                        return {'content': json.dumps({'selections': []})}
                    if sys_p.startswith('GENERAL_SKILL_SELF_REFINE'):
                        return {'content': json.dumps({'reviews': [{'index': 0, 'decision': 'keep', 'reason': 'ok'}]})}
                    payload = json.loads(messages[1]['content'])
                    seqs = {s['sequence'] for s in payload['routes'][0]['steps']}
                    tc.assertTrue({1, 60, 61, 62, 120}.issubset(seqs))
                    return {'content': json.dumps({'strategies': [dict(strategy(), key='fallback-ok', rollout=0, sequence=62)]})}
                def stats(self):
                    return {'calls': self.n_calls, 'input_tokens': 10, 'output_tokens': 5}
            return BadMax()

        out_dir2 = self.base / 'sample_fb'
        out_dir2.mkdir()
        updated2, receipt2 = general_learning.learn(
            bank, self.tasks[0], results, supervision, self.cfg, out_dir2, bad_sampler,
        )
        self.assertEqual(receipt2['sampling']['mode'], 'fallback_salience')
        self.assertIn('fallback-ok', updated2['pending'])

    def test_atomic_resume_and_next_task_visibility(self):
        # Keep specific skill synthesis isolated. Run the real dual planner, learning and checkpoint path.
        def no_specific_update(*args, **kwargs):
            return {'changes': [], 'reason': 'unchanged'}, None

        def run(resume=False):
            return run_experiment(self.tasks, self.cfg, self.output, resume=resume,
                                  backend_factory=AllocationBackend, model_factory=self.model)

        def interrupt(path, obj):
            if Path(path).name == 'checkpoint.json' and len(obj.get('completed', [])) == 2:
                raise KeyboardInterrupt()
            write_json(path, obj)

        with patch('rsi.agent.runner.functional_gate', return_value={'passed': True}), \
                patch('rsi.expansion.tree_learning.run_progressive_asymmetric', side_effect=no_specific_update):
            with patch('rsi.experiment.checkpoints.write_json', side_effect=interrupt), \
                    self.assertRaises(KeyboardInterrupt):
                run()
            state, _, _ = checkpoints.resume_request(self.output)
            self.assertEqual(len(state['completed']), 1)
            self.assertEqual(read_json(self.output / 'general-trees/current.json')['version'],
                             state['current_general_version'])
            run(True)
        state, _, _ = checkpoints.resume_request(self.output)
        self.assertEqual(len(state['completed']), 3)
        self.assertEqual(len(self.plans), 4)
        self.assertEqual(len(self.lessons), 4)
        self.assertEqual(state['completed'][1]['update']['general_learning']['semantic_maintenance']['status'],
                         'unchanged')
        for request in self.plans[:3]:
            self.assertNotIn('g2-learned-priority-check', str(request))
        self.assertIn('g2-learned-priority-check', str(self.plans[-1]))
        version = state['current_general_version']
        bank = general_learning.load_bank(self.output, version)
        self.assertFalse(bank['pending'])
        self.assertEqual(bank['tree']['nodes']['g1-verify']['summary'], 'Check a suspected priority mismatch.')
        self.assertIn('Check a suspected priority mismatch.', str(self.plans[-1]))
        self.assertEqual(len(bank['tree']['nodes']['g2-learned-priority-check']['provenance']['evidence']), 2)
        write_json(self.output / 'general-trees/versions' / (version + '.json'), {})
        with self.assertRaisesRegex(ValueError, 'General tree version mismatch'):
            checkpoints.resume_request(self.output)
