"""Review learned L2s by meaning. Keep prior snapshots immutable."""
import hashlib
from pathlib import Path

from rsi.core.common import write_json
from rsi.core.responses import generate_object
from rsi.skills.progressive_tree import (
    FACETS, _mapping, can_revise_open_leaf, commit_tree, content_version, load_tree, validate_tree,
)


PROMPT = """Review the supplied learned skills as data. Return JSON {"edits": []} if already coherent.
For each independent issue return {"sources": ["leaf-id", ...], "reason": "...",
"replacements": [{"title": "...", "premise": "...", "operation": "...",
"verification": "...", "category": "..."}]} inside edits. Use each source in at most one edit.
Leave unmentioned skills alone. Focus on changes that improve future decisions.
- Mixed: split unrelated mechanisms, even when learned from a single task. Keep steps that must
  work together in one skill. Reassign misfiled skills by mechanism.
- Redundant: merge equivalent triggers and actions despite different wording. Keep distinct
  conditions or conflicting actions separate. Disambiguate confusable titles by observable symptoms.
- Stale: update an obsolete instruction only when the supplied evidence supports the correction.
Paraphrase freely. Loss of incidental examples, repeated checks and low-value details is fine.
Keep useful boundaries, a concrete action and a check with an expected result. Premise is an
observable trigger, not the fix. Do not invent APIs or evidence. Use the given categories.
For specific skills keep concrete repository identifiers and code idioms. Reserve workflow for
investigation methods. For general skills describe a transferable procedure without repository
names, code or commands. Never emit NODE_BODY markers."""


def _editable(tree, accepted):
    if accepted is None:
        return [n for n in tree.nodes.values() if n.provenance.get('source') == 'general_contrast']
    # An imported tree can contain previously learned leaves while its new run ledger is empty.
    versions = dict(accepted)
    for n in tree.nodes.values():
        if n.id.startswith('l2-mech-') and n.provenance.get('source') and n.id not in versions:
            versions[n.id] = content_version(n.premise, n.operation, n.verification, n.exclusions)
    return [n for n in tree.nodes.values() if can_revise_open_leaf(tree, n.id, versions)]


def _replace(nodes, root, sources, replacements, general):
    """Detach old edges and rebuild them from the new classification, preserving stable IDs."""
    old = [nodes.pop(key) for key in sources]
    for node in nodes.values():
        for field in ('children', 'see_also'):
            if field in node:
                node[field] = [key for key in node[field] if key not in sources]
        if not node.get('see_also'):
            node.pop('see_also', None)
    ids = []
    for i, lesson in enumerate(replacements):
        category = lesson['category']
        if i < len(sources):
            key = sources[i]
        else:
            digest = hashlib.sha256(f"{sources[0]}:{i}:{lesson['title']}".encode()).hexdigest()[:12]
            key = ('g2-learned-' if general else 'l2-mech-') + digest
        if key in nodes:
            raise ValueError(f'Split would overwrite {key}')
        original = old[min(i, len(old) - 1)]
        provenance = dict(original['provenance'], derived_from=sources)
        operation = lesson['operation'].strip()
        if general:
            parent = category
            provenance['evidence'] = {task: evidence for n in old
                                      for task, evidence in n['provenance']['evidence'].items()}
        else:
            parent = root
            provenance['facet'] = category
            if provenance.get('secondary_facet') == category:
                provenance.pop('secondary_facet')
            provenance['source_tasks'] = sorted({task for n in old for task in
                (n['provenance'].get('source_tasks') or [n['provenance'].get('source_task_id')]) if task})
            operation = f'NODE_BODY {key}\n{operation}'
        premise = lesson['premise'].strip()
        provenance['trigger_cue'] = ' '.join(premise.split())[:160]
        nodes[key] = dict(original, title=lesson['title'], summary=premise, premise=premise,
                          operation=operation, verification=lesson['verification'], provenance=provenance)
        nodes[parent]['children'].append(key)
        ids.append(key)
    return ids


def apply_edits(tree, accepted, edits):
    general = accepted is None
    eligible = {n.id for n in _editable(tree, accepted)}
    nodes = {key: _mapping(node) for key, node in tree.nodes.items()}
    categories = set(tree.nodes[tree.root].children) if general else set(FACETS)
    changes = []
    for edit in edits:
        sources = list(dict.fromkeys(edit['sources']))
        replacements = edit['replacements']
        if not sources or not set(sources) <= eligible or not replacements:
            continue
        if any(r.get('category') not in categories for r in replacements):
            continue
        ids = _replace(nodes, tree.root, sources, replacements, general)
        eligible.difference_update(sources)
        changes.append({'sources': sources, 'outputs': ids, 'reason': edit.get('reason', '')})
    for key in list(nodes[tree.root]['children']):
        if nodes[key]['kind'] == 'route' and not nodes[key]['children']:
            nodes[tree.root]['children'].remove(key)
            del nodes[key]
    document = {'schema': 1, 'id': tree.id, 'root': tree.root, 'nodes': nodes}
    updated = validate_tree(document)
    versions = dict(accepted or {})
    if not general:
        for change in changes:
            for key in change['sources']:
                versions.pop(key, None)
            for key in change['outputs']:
                n = updated.nodes[key]
                versions[key] = content_version(n.premise, n.operation, n.verification, n.exclusions)
    return document, versions, changes


def review(tree, accepted, model, folder):
    general = accepted is None
    name = 'general' if general else 'specific'
    parents = {key: n.id for n in tree.nodes.values() for key in n.children}
    data = {'tree': name, 'categories': list(tree.nodes[tree.root].children) if general else list(FACETS),
            'skills': [{'id': n.id, 'title': n.title, 'premise': n.premise,
                        'operation': n.operation.removeprefix(f'NODE_BODY {n.id}\n'),
                        'verification': n.verification, 'exclusions': n.exclusions,
                        'category': parents[n.id] if general else n.provenance.get('facet', 'other')}
                       for n in _editable(tree, accepted)]}
    folder = Path(folder) / 'semantic-maintenance'
    folder.mkdir(parents=True, exist_ok=True)
    try:
        reply = generate_object(model, PROMPT, data, folder, name)
        document, versions, changes = apply_edits(tree, accepted, reply['edits'])
        receipt = {'status': 'applied' if changes else 'unchanged', 'changes': changes}
    except Exception as exc:
        # Maintenance is optional. Preserve the newly learned version if the review fails.
        document, versions = None, accepted
        receipt = {'status': 'fallback', 'reason': str(exc)[:300]}
    write_json(folder / f'{name}-result.json', receipt)
    return document, versions, receipt


def maintain_specific(result, config, folder, output, model_factory):
    tree = load_tree(Path(output) / 'trees' / 'versions' / (result['version'] + '.yaml'))
    accepted = result['accepted_leaves']
    if not _editable(tree, accepted):
        return
    model = model_factory({**(config.get('skill_editor_model') or config['judge_model']),
                           'response_format': {'type': 'json_object'}})
    document, versions, receipt = review(tree, accepted, model, folder)
    result['semantic_maintenance'] = {**receipt, 'usage': model.stats(), 'before': result['version']}
    if receipt['status'] != 'applied':
        return
    stored = commit_tree(output, document, versions, config=config)
    result.update(version=stored['version'], accepted_leaves=versions)
    mapping = {key: change['outputs'] for change in receipt['changes'] for key in change['sources']}
    for field in ('leaf', 'success_leaf'):
        leaf = result.get(field)
        if leaf and leaf.get('leaf_id') in mapping:
            key = mapping[leaf['leaf_id']][0]
            result[field] = dict(leaf, leaf_id=key, version=versions[key])
    keys = [key for leaf in result.get('leaves', []) for key in mapping.get(leaf['leaf_id'], [leaf['leaf_id']])]
    result['leaves'] = [{'leaf_id': key, 'version': versions[key]} for key in dict.fromkeys(keys)]
