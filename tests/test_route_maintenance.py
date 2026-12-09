import copy
import json
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from rsi.skills import general_learning
from rsi.skills.dual_tree import directory, seed_document
from rsi.skills.progressive_tree import commit_tree, render_node, validate_tree
from rsi.skills.route_maintenance import maintain_specific, refresh


class RouteTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.tree = validate_tree(seed_document({'progressive_tree': {}}))

    def apply(self, tree, routes, scope='specific', previous=None):
        model = Mock()
        model.stats.return_value = {}
        model.query.return_value = {'content': json.dumps({'routes': routes})}
        doc, receipt = refresh(tree, scope, model, self.folder, previous=previous)
        self.assertEqual(receipt['status'], 'applied', receipt)
        return validate_tree(doc), receipt

    def test_merge_split_and_lossy_description(self):
        root = self.tree.nodes[self.tree.root]
        first, second, third = root.children[:3]
        a, b, c = [self.tree.nodes[k].children[0] for k in (first, second, third)]
        revised = replace(self.tree, nodes={**self.tree.nodes, b: replace(self.tree.nodes[b], premise='Revised')})
        merged, receipt = self.apply(revised, [
            {'id': first, 'title': 'Diagnosis', 'summary': 'Ambiguous failures',
             'body': 'Distinguish causes by symptoms.', 'members': [1, '2', 99], 'related': [1, 3]},
            {'id': third, 'summary': 'Other issues', 'members': [2, 3]}], previous=self.tree)
        self.assertEqual(merged.nodes[third].summary, 'Other issues')
        self.assertEqual(merged.nodes[third].children, (c,))
        self.assertEqual(merged.nodes[first].children, (a, b))
        self.assertEqual(merged.nodes[first].see_also, (c,))
        self.assertNotIn(second, merged.nodes)
        self.assertEqual(len(receipt['moves']), 1)
        self.assertIn('Ambiguous failures', directory(merged))
        self.assertNotIn('Distinguish causes', directory(merged))
        self.assertIn('Distinguish causes', render_node(merged, first))
        self.assertNotIn(merged.nodes[a].operation, render_node(merged, first))
        changed = replace(merged, nodes={**merged.nodes, b: self.tree.nodes[b]})
        split, _ = self.apply(changed, [
            {'id': 'l1-route-runtime', 'summary': 'Initialization fails', 'members': [2]},
            {'id': first, 'summary': 'Conflicting observations'}], previous=merged)
        self.assertEqual(split.nodes['l1-route-runtime'].children, (b,))
        self.assertEqual(split.nodes[first].children, (a,))
        self.assertEqual(split.nodes[first].summary, 'Conflicting observations')
        for key, node in self.tree.nodes.items():
            if node.kind == 'skill':
                self.assertEqual(node, split.nodes[key])

    def test_general_stage_membership_is_fixed(self):
        updated, receipt = self.apply(self.tree, [
            {'id': 'g1-verify', 'summary': 'Potential regression', 'members': [1, 2]},
            {'id': 'new', 'summary': 'Extra', 'members': [3]}], 'general')
        self.assertFalse(receipt['moves'])
        self.assertEqual(updated.nodes.keys(), self.tree.nodes.keys())
        self.assertEqual(updated.nodes['g1-verify'].summary, 'Potential regression')
        for key, node in self.tree.nodes.items():
            self.assertEqual(node.children, updated.nodes[key].children)

    def test_incremental_mount_and_new_topic(self):
        root = self.tree.nodes[self.tree.root]
        first, second = root.children[:2]
        a, b = self.tree.nodes[first].children[0], self.tree.nodes[second].children[0]
        nodes = dict(self.tree.nodes)
        nodes[root.id] = replace(root, children=root.children + ('l2-a', 'l2-b'))
        nodes['l2-a'] = replace(nodes[a], id='l2-a')
        nodes['l2-b'] = replace(nodes[b], id='l2-b')
        tree = replace(self.tree, nodes=nodes)
        updated, receipt = self.apply(tree, [
            {'id': first, 'summary': 'Expanded scope', 'members': [6]},
            {'id': 'l1-topic-new', 'summary': 'Different mechanism', 'members': [7]},
            {'id': second, 'summary': 'Distinguish from new topic'}], previous=self.tree)
        self.assertEqual(updated.nodes[first].children, (a, 'l2-a'))
        self.assertEqual(updated.nodes[second].children, (b,))
        self.assertEqual(updated.nodes[second].summary, 'Distinguish from new topic')
        self.assertEqual(updated.nodes['l1-topic-new'].children, ('l2-b',))
        self.assertEqual(len(receipt['moves']), 2)
        model = Mock()
        doc, receipt = refresh(updated, 'specific', model, self.folder, previous=updated)
        self.assertIsNone(doc)
        model.query.assert_not_called()

    def test_single_leaf_cold_start_and_detached_rewrite(self):
        root = self.tree.nodes[self.tree.root]
        leaf = self.tree.nodes[self.tree.nodes[root.children[0]].children[0]]
        nodes = {root.id: replace(root, children=(leaf.id,)), leaf.id: leaf}
        cold = replace(self.tree, nodes=nodes)
        key = 'l1-topic-hypotheses'
        mounted, _ = self.apply(cold, [{'id': key, 'summary': 'Several causes', 'members': [1]}])
        self.assertEqual(mounted.nodes[key].children, (leaf.id,))
        revised = replace(cold, nodes={**nodes, leaf.id: replace(leaf, premise='Ambiguous failure')})
        model = Mock()
        model.stats.return_value = {}
        model.query.return_value = {'content': json.dumps({'routes': [
            {'id': key, 'summary': 'Competing explanations', 'members': [1]}]})}
        doc, _ = refresh(revised, 'specific', model, self.folder, previous=mounted)
        data = json.loads(model.query.call_args.args[0][1]['content'])
        self.assertEqual(data['routes'][0]['id'], key)
        self.assertEqual(data['routes'][0]['previous_members'], [1])
        self.assertEqual(validate_tree(doc).nodes[key].children, (leaf.id,))

    def test_old_leaf_reorganization_while_another_leaf_changes(self):
        first, second, third = self.tree.nodes[self.tree.root].children[:3]
        a, b, c = [self.tree.nodes[k].children[0] for k in (first, second, third)]
        nodes = dict(self.tree.nodes)
        nodes[c] = replace(nodes[c], premise='New symptom')
        current = replace(self.tree, nodes=nodes)
        merged, _ = self.apply(current, [
            {'id': first, 'members': [2]},
            {'id': third, 'body': 'Follow a different symptom.'}], previous=self.tree)
        self.assertNotIn(second, merged.nodes)
        self.assertEqual(merged.nodes[first].children, (a, b))
        self.assertEqual(merged.nodes[first].summary, self.tree.nodes[first].summary)
        self.assertEqual(merged.nodes[third].body, 'Follow a different symptom.')
        split, _ = self.apply(merged, [
            {'id': 'l1-topic-split', 'members': ['2'], 'title': 'Separate direction'},
            {'id': first, 'summary': 'Narrower scope'}])
        self.assertEqual(split.nodes['l1-topic-split'].children, (b,))
        self.assertEqual(split.nodes[first].children, (a,))
        for k in (a, b, c):
            self.assertEqual(split.nodes[k], current.nodes[k])

    def test_partial_malformed_response_keeps_useful_fields(self):
        first, second, third = self.tree.nodes[self.tree.root].children[:3]
        updated, _ = self.apply(self.tree, [
            None, {'id': first, 'summary': ['invalid'], 'body': 'Useful hint', 'related': [None, {}]},
            {'id': second, 'title': {}, 'summary': 'Short', 'members': [99, [], 'bad']},
            {'id': 'l1-topic-fresh', 'title': 'New', 'body': 'Valid guide', 'members': 3},
            {'id': 'l1-topic-unused', 'summary': [], 'members': [4]}])
        self.assertEqual(updated.nodes[first].body, 'Useful hint')
        self.assertEqual(updated.nodes[first].summary, self.tree.nodes[first].summary)
        self.assertEqual(updated.nodes[second].summary, 'Short')
        self.assertEqual(updated.nodes['l1-topic-fresh'].summary, 'Valid guide')
        self.assertNotIn(third, updated.nodes)
        self.assertNotIn('l1-topic-unused', updated.nodes)

    def test_specific_setup_and_save_errors_preserve_l2_version(self):
        doc = seed_document({'progressive_tree': {}})
        before = commit_tree(self.folder, doc, {})
        doc['nodes']['g2-verify']['premise'] = 'New premise'
        current = commit_tree(self.folder, doc, {})
        config = {'progressive_tree': {'tree': str(before['path'])}, 'judge_model': {}}
        factory = Mock(side_effect=RuntimeError('model offline'))
        maintain_specific(current, config, self.folder, self.folder, factory)
        self.assertEqual(current['route_maintenance']['status'], 'fallback')
        model = Mock()
        model.stats.return_value = {}
        model.query.return_value = {'content': json.dumps({'routes': [
            {'id': 'g1-verify', 'summary': 'Changed'}]})}
        with patch('rsi.skills.route_maintenance.commit_tree', side_effect=OSError('write failed')) as save:
            maintain_specific(current, config, self.folder, self.folder, lambda _: model)
        save.assert_called_once()
        self.assertEqual(current['route_maintenance']['status'], 'fallback')
        self.assertEqual(current['version'], current['route_maintenance']['before'])
        self.assertNotEqual(current['version'], before['version'])

    def test_general_save_retries_without_l1_edits(self):
        old = {'tree': seed_document({'progressive_tree': {}}), 'pending': {}}
        updated = copy.deepcopy(old)
        updated['tree']['nodes']['g1-verify']['summary'] = 'New guide'
        updated['tree']['nodes']['g2-verify']['premise'] = 'New lesson'
        receipt = {'route_maintenance': {'status': 'applied'}}
        save = general_learning.save_bank
        with patch.object(general_learning, 'save_bank',
                          side_effect=[OSError('write failed'), 'saved']) as writer:
            general_learning.save_update(self.folder, old, updated, receipt)
        restored = writer.call_args.args[1]
        version = save(self.folder, restored)
        nodes = general_learning.load_bank(self.folder, version)['tree']['nodes']
        self.assertEqual(receipt['route_maintenance']['status'], 'fallback')
        self.assertEqual(nodes['g1-verify'], old['tree']['nodes']['g1-verify'])
        self.assertEqual(nodes['g2-verify']['premise'], 'New lesson')

    def test_failure_keeps_published_tree(self):
        model = Mock()
        model.stats.return_value = {}
        model.query.side_effect = RuntimeError('unavailable')
        doc, receipt = refresh(self.tree, 'general', model, self.folder)
        self.assertIsNone(doc)
        self.assertEqual(receipt['status'], 'fallback')
