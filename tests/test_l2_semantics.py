import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.experiment.checkpoints import resume_request
from rsi.expansion.tree_learning import _consolidate_success_items, _publish_lessons
from rsi.skills.dual_tree import seed_document
from rsi.skills.trace2skill.prompts import analysis_prompt
from rsi.skills.progressive_tree import content_version, load_tree, validate_tree, verify_tree_chain
from rsi.skills.semantic_maintenance import apply_edits, maintain_specific


class Model:
    def __init__(self, reply):
        self.reply = reply

    def query(self, messages):
        return {'content': json.dumps(self.reply)}

    def stats(self):
        return {'calls': 1, 'input_tokens': 20, 'output_tokens': 10}


def lesson(title, operation, category='api'):
    return dict(title=title, premise='When processing ' + title, operation=operation,
                verification='Check that the intended caller sees the expected result.', category=category)


class L2Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.config = {'judge_model': {}, 'progressive_tree': {'routes': {'enabled': True}}}
        self.seed = ROOT / 'skills/progressive/general-python-swe.yaml'
        self.items = [
            dict(title='Session headers', description='Empty sessions were read before serialization.',
                 content='Set the cache variation header before returning early.', facet='state',
                 evidence_rollouts=[0]),
            dict(title='Session expiry', description='Session lifetime differs after a refresh.',
                 content='Recalculate expiration after refreshing the session.', facet='state',
                 evidence_rollouts=[1])]

    def publish(self):
        items, _ = _consolidate_success_items({'id': 'task'}, [{'title': 'Mixed task'}], self.config,
                                               lambda _: Model({'lessons': self.items}))
        return _publish_lessons({'id': 'task'}, items, self.config, self.folder, self.folder,
                                self.seed, {}, [0, 1], 'success_trace', 'success_trace', None)

    def tree(self, result):
        return load_tree(self.folder / 'trees/versions' / (result['version'] + '.yaml'))

    def test_specific_analysis_keeps_local_details_and_baseline_unchanged(self):
        for success in (True, False):
            baseline = analysis_prompt(success)
            specific = analysis_prompt(success, specific=True)
            self.assertIn('generalizable insight', baseline)
            self.assertIn('A narrow skill', specific)
            self.assertNotIn('generalizable', specific)
            self.assertNotIn('no more than 3', specific)

    def test_multi_leaf_independent_evidence_and_one_copy_of_operation(self):
        self.items.insert(1, {'title': 'Bad', 'content': 'tiny'})
        result = self.publish()
        tree = self.tree(result)
        self.assertEqual(len(result['leaves']), 2)
        for i, leaf in enumerate(result['leaves']):
            n = tree.nodes[leaf['leaf_id']]
            self.assertEqual(n.provenance['evidence_rollouts'], [i])
            self.assertEqual(n.operation.count(self.items[i * 2]['content']), 1)
        self.assertEqual(len(tree.nodes['l1-route-state'].children), 2)

    def test_lossy_split_merge_reparent_and_resume(self):
        result = self.publish()
        original = dict(result)
        a, b = result['accepted_leaves']
        split = {'sources': [a], 'replacements': [
            lesson('Cache metadata', 'Mark cookie-dependent responses as varying.', 'state'),
            lesson('Early exits', 'Check all return paths before the final response.', 'api')]}
        maintain_specific(result, self.config, self.folder, self.folder, lambda _: Model({'edits': [split]}))
        self.assertEqual(len(result['accepted_leaves']), 3)
        new = next(k for k in result['accepted_leaves'] if k not in (a, b))
        self.assertIn(new, self.tree(result).nodes[self.tree(result).root].children)
        merge = {'sources': [b, a], 'replacements': [
            lesson('Cookie lifecycle', 'Refresh cookie metadata for every applicable exit.', 'api')]}
        maintain_specific(result, self.config, self.folder, self.folder, lambda _: Model({'edits': [merge]}))
        tree = self.tree(result)
        self.assertNotIn(a, tree.nodes)
        self.assertNotIn('l1-route-state', tree.nodes)
        self.assertEqual(set(tree.nodes['l1-route-api'].children), {b, new})
        self.assertEqual(set(result['accepted_leaves']), {b, new})
        self.assertIn(a, self.tree(original).nodes)
        for key, version in result['accepted_leaves'].items():
            n = tree.nodes[key]
            self.assertEqual(content_version(n.premise, n.operation, n.verification), version)
        state = dict(initial_tree_version=original['version'], current_tree_version=result['version'],
                     accepted_leaves=result['accepted_leaves'])
        update = dict(before_tree_version=original['version'], after_tree_version=result['version'],
                      tree_accepted=True, accepted_leaves=result['accepted_leaves'])
        verify_tree_chain(self.folder, [{'id': 'x'}], [{'report': {'task_id': 'x'}, 'update': update}], state)

    def test_imported_learned_leaf_with_empty_run_ledger(self):
        result = self.publish()
        tree = self.tree(result)
        key = result['leaf']['leaf_id']
        doc, versions, changes = apply_edits(tree, {}, [
            {'sources': [key], 'replacements': [lesson('Header ordering', 'Update headers before exiting.')]},
            {'sources': ['l2-src-layout-slot'], 'replacements': [lesson('Invalid', 'Never touch seed checks.')]}])
        self.assertEqual(len(changes), 1)
        self.assertEqual(set(versions), {key})
        self.assertEqual(doc['nodes'][key]['title'], 'Header ordering')

    def test_general_rewrite_preserves_seed_and_evidence(self):
        doc = seed_document(self.config)
        nodes = doc['nodes']
        key = 'g2-learned-probe'
        nodes[key] = dict(nodes['g2-verify'], provenance={'source': 'general_contrast',
                                                         'evidence': {'task-a': {}, 'task-b': {}}})
        nodes['g1-verify']['children'].append(key)
        edits = [{'sources': [source], 'replacements': [
            lesson('Differentiate causes', 'Probe a prediction unique to each cause.', 'g1-explore')]}
                 for source in ('g2-verify', key)]
        updated, _, changes = apply_edits(validate_tree(doc), None, edits)
        self.assertEqual(len(changes), 1)
        self.assertIn(key, updated['nodes']['g1-explore']['children'])
        self.assertEqual(updated['nodes'][key]['provenance']['evidence'], nodes[key]['provenance']['evidence'])
        self.assertEqual(nodes['g2-verify'], updated['nodes']['g2-verify'])

    def test_bad_review_keeps_original_batch(self):
        result = self.publish()
        version = result['version']
        maintain_specific(result, self.config, self.folder, self.folder, lambda _: Model({'edits': [None]}))
        self.assertEqual(result['semantic_maintenance']['status'], 'fallback')
        self.assertEqual(result['version'], version)

    def test_runner_continues_after_route_failure(self):
        from test_core_baseline import test_config
        from test_progressive_success_tree import Scenario, SuccessTreeBackend, SuccessTreeModels, _fake_evolve
        cfg = test_config()
        cfg['progressive_tree'] = {'enabled': True, 'tree': str(self.seed), 'success_to_tree': True,
                                   'route_maintenance': True}
        cfg['expansion'] = {'mode': 'off', 'asymmetric': 'B'}
        cfg['model']['name'] = 'solver'
        out = self.folder / 'failed-review'
        tasks = [{'id': f'task-{i}', 'benchmark': 'swe', 'prompt': f'Solve task {i}'} for i in range(2)]
        with patch.object(Scenario, 'mode', 'all-pass'), patch.object(Scenario, 'editor_style', 'bullet'), \
                patch('rsi.agent.runner.evolve_skill', side_effect=_fake_evolve), \
                patch('rsi.agent.runner.functional_gate', return_value={'passed': True}), \
                patch('rsi.skills.route_maintenance.generate_object', side_effect=RuntimeError('offline')):
            run_experiment(tasks, cfg, out, backend_factory=SuccessTreeBackend, model_factory=SuccessTreeModels())
        state, _, _ = resume_request(out)
        self.assertEqual(len(state['completed']), 2)
        first, second = [item['update'] for item in state['completed']]
        self.assertEqual(first['route_maintenance']['status'], 'fallback')
        self.assertEqual(first['route_maintenance']['before'], second['before_tree_version'])
        self.assertTrue(first['accepted_leaves'])

    def test_runner_commits_reviewed_leaves_and_preserves_pre_review_snapshot(self):
        from test_core_baseline import test_config
        from test_progressive_success_tree import Scenario, SuccessTreeBackend, SuccessTreeModels, _fake_evolve
        cfg = test_config()
        cfg['progressive_tree'] = {'enabled': True, 'tree': str(self.seed), 'success_to_tree': True,
                                   'semantic_maintenance': True, 'route_maintenance': True,
                                   'routes': {'enabled': True}}
        cfg['expansion'] = {'mode': 'off', 'asymmetric': 'B'}
        cfg['model']['name'] = 'solver'
        out = self.folder / 'run'

        class Review(Model):
            def query(self, messages):
                data = json.loads(messages[1]['content'])
                if 'leaves' in data:
                    self.reply = {'routes': [{'id': 'l1-topic-parse', 'summary': 'Parsing differs',
                                              'members': data['incoming']}]}
                    return super().query(messages)
                skills = data['skills']
                self.reply = {'edits': [{'sources': [skills[0]['id']], 'replacements': [
                    lesson('Raw syntax', 'Inspect the original parse tree before normalization.'),
                    lesson('Normalized syntax', 'Verify normalized values at downstream call sites.')]}]}
                return super().query(messages)

        def factory(options):
            if options.get('response_format') and options['name'] == 'editor':
                return Review({})
            return SuccessTreeModels()(options)

        cfg['skill_editor_model']['name'] = 'editor'
        with patch.object(Scenario, 'mode', 'all-pass'), patch.object(Scenario, 'editor_style', 'bullet'), \
                patch('rsi.agent.runner.evolve_skill', side_effect=_fake_evolve), \
                patch('rsi.agent.runner.functional_gate', return_value={'passed': True}):
            run_experiment([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Solve task zero'}], cfg, out,
                           backend_factory=SuccessTreeBackend, model_factory=factory)
        state, _, _ = resume_request(out)
        update = state['completed'][0]['update']
        review = update['semantic_maintenance']
        self.assertEqual(review['status'], 'applied')
        self.assertEqual(review['usage']['calls'], 1)
        self.assertNotEqual(review['before'], state['current_tree_version'])
        self.assertTrue((out / 'trees/versions' / (review['before'] + '.yaml')).is_file())
        routing = update['route_maintenance']
        self.assertEqual(routing['status'], 'applied')
        self.assertEqual(routing['usage']['calls'], 1)
        versions = out / 'trees/versions'
        before = load_tree(versions / (routing['before'] + '.yaml'))
        after = load_tree(versions / (state['current_tree_version'] + '.yaml'))
        key = routing['routes'][0]
        self.assertFalse(any(n.kind == 'route' for n in before.nodes.values()))
        self.assertEqual(key, 'l1-topic-parse')
        self.assertEqual(after.nodes[key].summary, 'Parsing differs')
        self.assertEqual(len(update['tree_leaves']), 2)
        self.assertEqual(set(state['accepted_leaves']), {leaf['leaf_id'] for leaf in update['tree_leaves']})
