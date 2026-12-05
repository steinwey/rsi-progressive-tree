"""Progressive tree plus asymmetric A, entered from run_experiment."""
import difflib
import json
import re
import shlex
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json
from rsi.experiment import checkpoints
from rsi.expansion.tree_learning import VARIANT_REQUEST_PROMPT, learn_failure_on_tree
from rsi.skills.progressive_tree import (
    action_evidence, capture_workspace_baseline, content_version, evidence_for_disclosures,
    grounded_mount, load_tree, verification_from_navigation,
)
from test_core_baseline import test_config

OFFICIAL_TREE = ROOT / 'skills/progressive/parameter-defaults.yaml'
OFFICIAL_POINTER = ROOT / 'skills/progressive/current.json'
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
MECHANISM = {
    'category': 'configuration',
    'trigger_conditions': 'A repository config file and the environment both supply a priority value.',
    'anti_pattern': 'Letting an environment override replace an explicit file priority.',
    'invariant_behavior': 'VERSION_CONFIG_FILE_WINS_OVER_ENV',
    'check': 'Read the config file again and confirm its priority value is the one that was applied.',
    'applicability_boundary': 'Applies when the config file explicitly sets priority to file.',
    'candidate_skill_bullet': ('- **File priority:** when a repository config sets priority to file, '
                                'run `apply-file-priority` before an environment override.'),
    'search_hints': ['priority', 'config'],
    'excluded_symbols': ['load_config'],
}
REVISED_BULLET = ('- **File priority:** when a repository config sets priority to file, '
                  'run `apply-revised-priority` before an environment override.')
PARAM_BULLET = ('- **File priority:** when a repository config sets priority to file, '
                'run `apply-file-priority --source file` before an environment override.')
CODE_BULLET = ('- **File priority:** when a repository config sets priority to file, '
               'keep the assignment `priority = read_file_priority()`.')
COMMENT_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1 +1,2 @@
+# apply-file-priority
"""
CODE_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1,2 +1,2 @@
-priority = os.environ.get("PRIORITY")
+priority = read_file_priority()
"""
DELETED_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1 +0,0 @@
-priority = read_file_priority()
"""
PROPOSED_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1 +1 @@
-priority = os.environ.get("PRIORITY")
+priority = read_file_priority()
"""
STRING_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1 +1,2 @@
 priority = os.environ.get("PRIORITY")
+help_text = "priority = read_file_priority()"
"""
TEST_STRING_DIFF = """--- a/tests/test_priority.py
+++ b/tests/test_priority.py
@@ -0,0 +1,2 @@
+def test_docs():
+    assert "priority = read_file_priority()" in help_text
"""
TEST_CODE_DIFF = """--- a/tests/test_priority.py
+++ b/tests/test_priority.py
@@ -0,0 +1,2 @@
+def test_file_priority_wins():
+    assert read_file_priority() == "file"
"""
HELP_ASSIGNMENT_DIFF = """--- a/tests/test_priority.py
+++ b/tests/test_priority.py
@@ -0,0 +1 @@
+priority = read_file_priority()
"""


def _unified(initial, current):
    chunks = []
    for path in sorted(set(initial) | set(current)):
        old = initial.get(path, '').splitlines()
        new = current.get(path, '').splitlines()
        if old == new:
            continue
        chunks.append('\n'.join(difflib.unified_diff(
            old, new, fromfile='a/' + path, tofile='b/' + path, lineterm='')))
    return ('\n'.join(chunks) + '\n') if chunks else ''


class Workspace:
    def __init__(self, root):
        self.root = Path(root)
        self.initial = {'src/priority.py': 'priority = os.environ.get("PRIORITY")\n'}
        for name, text in self.initial.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8', newline='\n')

    def diff(self):
        files = {}
        for path in self.root.rglob('*'):
            if path.is_file():
                files[path.relative_to(self.root).as_posix()] = path.read_text(encoding='utf-8')
        return _unified(self.initial, files)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8', newline='\n')


def _bash(command):
    return f'```bash\n{command}\n```'


def decide(messages):
    assistant = '\n'.join(message.get('content') or '' for message in messages if message.get('role') == 'assistant')
    commands = re.findall(r'```bash\n(.*?)\n```', assistant, re.S)
    blob_now = '\n'.join(message.get('content') or '' for message in messages)
    if 'COMMIT_FIRST' in blob_now and 'commit-file-fix' not in commands:
        return _bash('commit-file-fix')
    if 'FIX_BEFORE_OPEN' in blob_now and 'apply-silent-fix' not in commands:
        return _bash('apply-silent-fix')
    if 'SKIP_LEAF' in blob_now:
        if 'apply-unrelated' not in commands:
            return _bash('apply-unrelated')
        return _bash(SUBMIT)
    if 'IDENTIFY_ROUTE' in blob_now and 'echo route' not in commands:
        return _bash('echo route')
    if 'IDENTIFY_ROUTE' in blob_now and 'route=env' in blob_now and commands.count('rsi-tree show') < 3:
        return _bash('rsi-tree show')
    render = ''
    for message in reversed(messages):
        content = message.get('content') or ''
        if re.search(r'^node: ', content, re.M):
            render = content
            break
    blob = '\n'.join(message.get('content') or '' for message in messages)
    if re.search(r'^kind: skill\s*$', render, re.M):
        if 'RECHECK' in blob and 'rsi-tree back' not in commands:
            return _bash('rsi-tree back')
        if 'COMMENT_ONLY' in blob:
            if 'record-comment' not in commands:
                return _bash('record-comment')
            return _bash(SUBMIT)
        if 'PRINT_DIFF' in blob:
            if 'print-proposed-diff' not in commands:
                return _bash('print-proposed-diff')
            return _bash(SUBMIT)
        if 'STRING_ONLY' in blob:
            if 'record-string-mention' not in commands:
                return _bash('record-string-mention')
            return _bash(SUBMIT)
        if 'FIX_BEFORE_OPEN' in blob or 'COMMIT_FIRST' in blob:
            return _bash(SUBMIT)
        if 'WRONG_ARGS' in blob:
            if 'apply-file-priority --source env' not in commands:
                return _bash('apply-file-priority --source env')
            return _bash(SUBMIT)
        if 'RETRY_COMMAND' in blob:
            if 'apply-file-priority --source env' not in commands:
                return _bash('apply-file-priority --source env')
            if 'rsi-tree back' not in commands:
                return _bash('rsi-tree back')
            if 'apply-file-priority --source file' not in commands:
                return _bash('apply-file-priority --source file')
            return _bash(SUBMIT)
        if 'REREAD' in blob:
            if 'apply-code-change' not in commands:
                return _bash('apply-code-change')
            if 'rsi-tree back' not in commands:
                return _bash('rsi-tree back')
            return _bash(SUBMIT)
        if 'USE_OTHER_ACTION' in blob and 'apply-env-priority' not in commands:
            return _bash('apply-env-priority')
        if 'priority = read_file_priority()' in render and 'apply-code-change' not in commands:
            return _bash('apply-code-change')
        named = re.search(r'`([^`\n]+)`', render)
        if named and 'USE_OTHER_ACTION' not in blob:
            text = ' '.join(named.group(1).split())
            if re.fullmatch(r'[a-z][a-z0-9_-]{0,63}(?:\s+[A-Za-z0-9_./:@+-]+)*', text) and text not in commands:
                return _bash(text)
        return _bash(SUBMIT)
    if re.search(r'^kind: check\s*$', render, re.M):
        command = re.search(r'^check_command:\s*(\S+)\s*$', render, re.M).group(1)
        if commands.count(command) <= commands.count('rsi-tree back'):
            return _bash(command)
        observation = ''
        for message in reversed(messages):
            content = message.get('content') or ''
            if 'config_priority=' in content:
                observation = content
                break
        outcomes = dict(re.findall(r'^outcome:\s*(\S+)\s*->\s*(\S+)\s*$', render, re.M))
        for token, label in re.findall(r'(?m)^\s*(\S+) -> (\S+)\s*$', render):
            if token in observation and label in outcomes:
                return _bash(f'rsi-tree expand {outcomes[label]}')
        if 'rsi-tree back' in commands:
            return _bash(SUBMIT)
        return _bash('rsi-tree back')
    if not re.search(r'^kind: contract\s*$', render, re.M):
        return _bash('rsi-tree show')
    for line in render.splitlines():
        match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
        if match and '配置优先级' in match.group(2):
            return _bash(f'rsi-tree expand {match.group(1)}')
    return _bash('rsi-tree show')


def seed_tree(path):
    leaf = lambda node_id, title, operation: {
        'level': 2, 'kind': 'skill', 'title': title, 'summary': title + '。',
        'premise': '这个槽位还没有经过失败路径的验收。',
        'operation': operation, 'verification': '再次读取配置优先级。',
    }
    document = {
        'schema': 1, 'id': 'learn-seed', 'root': 'l0-root',
        'nodes': {
            'l0-root': {'level': 0, 'kind': 'contract', 'title': '配置读取', 'summary': '先做检查。',
                        'body': '展开配置优先级检查，再根据观察选择子节点。',
                        'children': ['l1-config-priority']},
            'l1-config-priority': {
                'level': 1, 'kind': 'check', 'title': '读取配置优先级来自文件还是环境',
                'summary': '执行仓库里的只读检查。',
                'body': 'NODE_BODY l1-config-priority\nconfig_priority=file -> priority_file\nconfig_priority=env -> priority_env',
                'check_command': 'check-config-priority',
                'outcomes': [
                    {'observation': 'priority_file', 'child': 'l2-file-slot', 'match': r'(?m)^config_priority=file\s*$'},
                    {'observation': 'priority_env', 'child': 'l2-env-slot', 'match': r'(?m)^config_priority=env\s*$'},
                ],
                'children': ['l2-file-slot', 'l2-env-slot'],
            },
            'l2-file-slot': leaf('l2-file-slot', '文件槽', 'NODE_BODY l2-file-slot\n槽位还没有验收过的动作。'),
            'l2-env-slot': leaf('l2-env-slot', '环境槽', 'NODE_BODY l2-env-slot\n沿用环境给出的优先级。'),
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')
    load_tree(path)


class GitRollout:
    """A real repository whose start commit is the only comparison base."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._git('init')
        (self.root / 'src').mkdir()
        (self.root / 'src' / 'priority.py').write_text('priority = os.environ.get("PRIORITY")\n',
                                                       encoding='utf-8', newline='\n')
        self._git('add', 'src/priority.py')
        self._git('-c', 'user.email=t@example.com', '-c', 'user.name=Tester', 'commit', '-m', 'init')
        self.base = self._git('rev-parse', 'HEAD').strip()

    def _git(self, *args):
        completed = subprocess.run(['git', '-c', 'core.autocrlf=false', *args], cwd=self.root,
                                   capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr or completed.stdout or 'git failed')
        return completed.stdout

    def run(self, command):
        args = shlex.split(command, posix=True)
        if args[:1] != ['git']:
            return {'returncode': 127, 'output': ''}
        completed = subprocess.run(['git', '-c', 'core.autocrlf=false', *args[1:]], cwd=self.root,
                                   capture_output=True, text=True)
        output = completed.stdout or ''
        if completed.returncode not in (0, 1):
            output += completed.stderr or ''
        return {'returncode': completed.returncode, 'output': output}

    def commit_fix(self):
        (self.root / 'src' / 'priority.py').write_text('priority = read_file_priority()\n',
                                                       encoding='utf-8', newline='\n')
        self._git('add', 'src/priority.py')
        self._git('-c', 'user.email=t@example.com', '-c', 'user.name=Tester', 'commit', '-m', 'fix')


class LearningEnvironment:
    def __init__(self, owner):
        self.owner = owner

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        self.owner.commands.append(command)
        prompt = self.owner.task.get('prompt') or ''
        if command == 'echo route':
            label = 'env' if self.owner.folder.name == 'rollout-4' else 'file'
            return {'returncode': 0, 'output': f'route={label}\n'}
        if command == 'check-config-priority':
            mode = LearningBackend.grade_mode
            if self.owner.folder.name == 'rollout-4' and mode in ('split-observe', 'file-blind'):
                return {'returncode': 0, 'output': 'config_priority=env\n'}
            if self.owner.folder.name == 'rollout-1' and mode == 'file-blind':
                return {'returncode': 0, 'output': 'config_priority=unknown\n'}
            if mode == 'ambiguous' and self.owner.folder.name == 'rollout-4':
                seen = self.owner.commands.count('check-config-priority')
                output = 'config_priority=file\n' if seen == 1 else 'config_priority=env\n'
                return {'returncode': 0, 'output': output}
            return {'returncode': 0, 'output': 'config_priority=file\n'}
        if command.startswith('apply-file-priority') and 'COMMAND_NOT_FOUND' in prompt:
            return {'returncode': 127, 'output': 'apply-file-priority: command not found\n'}
        if command == 'apply-file-priority --source file':
            return {'returncode': 0, 'output': 'applied source=file\n'}
        if command == 'apply-file-priority --source env':
            return {'returncode': 0, 'output': 'applied source=env\n'}
        if command == 'commit-file-fix' and self.owner.git_repo is not None:
            self.owner.git_repo.commit_fix()
            return {'returncode': 0, 'output': 'committed src/priority.py\n'}
        if self.owner.git_repo is not None and command.startswith('git '):
            return self.owner.git_repo.run(command)
        if command in ('apply-code-change', 'apply-silent-fix'):
            if self.owner.workspace is not None:
                self.owner.workspace.write('src/priority.py', 'priority = read_file_priority()\n')
            return {'returncode': 0, 'output': 'updated src/priority.py\n'}
        if command == 'print-proposed-diff':
            return {'returncode': 0, 'output': PROPOSED_DIFF}
        if command == 'record-string-mention':
            if self.owner.workspace is not None:
                original = (self.owner.workspace.root / 'src/priority.py').read_text(encoding='utf-8')
                self.owner.workspace.write('src/priority.py', original + 'help_text = "priority = read_file_priority()"\n')
            return {'returncode': 0, 'output': 'recorded help text\n'}
        if command == 'record-comment':
            if self.owner.workspace is not None:
                original = (self.owner.workspace.root / 'src/priority.py').read_text(encoding='utf-8')
                self.owner.workspace.write('src/priority.py', original + '# apply-file-priority\n')
            return {'returncode': 0, 'output': 'recorded comment\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}

    def capture_workspace_baseline(self, base=None):
        if self.owner.git_repo is not None:
            return None
        if self.owner.workspace is None:
            return {'status': 'unavailable', 'diff': None, 'reason': 'not_a_git_work_tree'}
        return {'status': 'captured', 'diff': self.owner.workspace.diff(), 'reason': 'workspace_files'}


class LearningBackend:
    grade_mode = 'file'
    barrier = None
    instances = []

    def __init__(self, task, folder, config):
        self.task, self.folder, self.closed = task, Path(folder), False
        self.commands = []
        prompt = task.get('prompt') or ''
        flags = ('CODE_CHANGE', 'REREAD', 'FIX_BEFORE_OPEN', 'PRINT_DIFF', 'STRING_ONLY', 'COMMENT_ONLY')
        self.workspace = None
        self.git_repo = None
        self.base = None
        if str(task.get('id', '')).startswith('synth-') and 'COMMIT_FIRST' in prompt:
            self.git_repo = GitRollout(Path(folder) / 'repo')
            self.base = self.git_repo.base
        elif str(task.get('id', '')).startswith('synth-') and any(flag in prompt for flag in flags):
            self.workspace = Workspace(Path(folder) / 'workspace')
        self.env = LearningEnvironment(self)
        self.instances.append(self)
        if task.get('id') in ('task-0', 'task-1') and self.barrier is not None:
            self.barrier.wait(timeout=30)

    def artifact(self):
        prompt = self.task.get('prompt') or ''
        if self.git_repo is not None:
            captured = capture_workspace_baseline(self.env, base=self.base)
            return captured.get('diff') or ''
        if self.workspace is not None:
            return self.workspace.diff()
        if str(self.task.get('id', '')).startswith('synth-'):
            if 'COMMENT_ONLY' in prompt:
                return COMMENT_DIFF
            if 'CODE_CHANGE' in prompt:
                return CODE_DIFF
            applies = [command for command in self.commands if command.startswith('apply-')]
            return applies[-1] if applies else ''
        if self.grade_mode == 'file-blind' and self.folder.name == 'rollout-4':
            return ''
        return 'patch-' + self.folder.name

    def score(self, artifact):
        prompt = self.task.get('prompt') or ''
        if str(self.task.get('id', '')).startswith('synth-'):
            if self.grade_mode == 'revision':
                return {'success': artifact == 'apply-revised-priority', 'checked_behavior': True}
            if 'SKIP_LEAF' in prompt:
                return {'success': artifact == 'apply-unrelated', 'checked_behavior': True}
            if 'PRINT_DIFF' in prompt or 'WRONG_ARGS' in prompt:
                return {'success': True, 'checked_behavior': True}
            if any(flag in prompt for flag in ('CODE_CHANGE', 'REREAD', 'FIX_BEFORE_OPEN', 'STRING_ONLY')):
                added = [line[1:].strip() for line in (artifact or '').splitlines()
                         if line.startswith('+') and not line.startswith('+++')]
                return {'success': any('priority = read_file_priority()' in line for line in added),
                        'checked_behavior': True}
            if 'COMMENT_ONLY' in prompt or 'COMMAND_NOT_FOUND' in prompt or 'PARAM_COMMAND' in prompt:
                named = 'apply-file-priority --source file' if 'PARAM_COMMAND' in prompt else 'apply-file-priority'
                return {'success': named in (artifact or ''), 'checked_behavior': True}
            other_ok = 'USE_OTHER_ACTION' in prompt
            ok = 'apply-file-priority' in (artifact or '') or (other_ok and 'apply-env-priority' in (artifact or ''))
            return {'success': bool(ok), 'checked_behavior': True}
        if self.grade_mode == 'all-fail':
            return {'success': False, 'checked_behavior': True}
        if self.grade_mode in ('split-observe', 'file-blind') and self.folder.name in ('rollout-1', 'rollout-4'):
            return {'success': False, 'checked_behavior': True}
        if self.grade_mode == 'ambiguous' and self.folder.name == 'rollout-4':
            return {'success': False, 'checked_behavior': True}
        if self.task.get('id') == 'task-0' and self.folder.name == 'rollout-4':
            return {'success': False, 'checked_behavior': True}
        return {'success': True, 'checked_behavior': True}

    def close(self):
        self.closed = True


class LearningModels:
    def __init__(self, policy='follow'):
        self.policy = policy
        self.requests = []

    def __call__(self, config):
        owner = self

        class Client:
            def __init__(self):
                self.name = config['name']
                self.n_calls = 0
                self.cost = 0
                self.deadline = None
                self.last_finish_reason = 'stop'

            def get_template_vars(self):
                return {}

            def query(self, messages, **kwargs):
                self.n_calls += 1
                owner.requests.append((self.name, messages[0].get('content', '')[:80] if messages else ''))
                if self.name == 'solver':
                    return {'content': decide(messages)}
                if self.name == 'error_analyst':
                    raise AssertionError('traditional failure analysis')
                if self.name == 'success_analyst':
                    return {'content': (
                        '# Success Memory Item 1\n\n## Title\nCaller contracts\n\n'
                        '## Description\nPreserve original state.\n\n## Content\n'
                        'Inspect direct readers and verify raw state independently from resolved output.\n'
                    )}
                prompt = messages[0].get('content') or ''
                if prompt.startswith(VARIANT_REQUEST_PROMPT.splitlines()[0]):
                    if owner.policy == 'invalid-variant':
                        return {'content': '{"action": "NOT VALID", "prompt": "still a prompt"}'}
                    text = 'Read the config priority check, then follow the opened leaf.'
                    if owner.policy == 'other-action':
                        text += '\nUSE_OTHER_ACTION'
                    if owner.policy == 'skip-leaf':
                        text += '\nSKIP_LEAF'
                    if owner.policy == 'param-ok':
                        text += '\nPARAM_COMMAND'
                    if owner.policy == 'param-missing':
                        text += '\nPARAM_COMMAND\nCOMMAND_NOT_FOUND'
                    if owner.policy == 'comment-only':
                        text += '\nCOMMENT_ONLY'
                    if owner.policy == 'code-change':
                        text += '\nCODE_CHANGE'
                    if owner.policy == 'fix-before':
                        text += '\nFIX_BEFORE_OPEN\nCODE_CHANGE'
                    if owner.policy == 'reread':
                        text += '\nREREAD\nCODE_CHANGE'
                    if owner.policy == 'commit-first':
                        text += '\nCOMMIT_FIRST\nCODE_CHANGE'
                    if owner.policy == 'retry-command':
                        text += '\nRETRY_COMMAND\nPARAM_COMMAND'
                    if owner.policy == 'wrong-args':
                        text += '\nWRONG_ARGS\nPARAM_COMMAND'
                    if owner.policy == 'print-diff':
                        text += '\nPRINT_DIFF'
                    if owner.policy == 'string-only':
                        text += '\nSTRING_ONLY'
                    return {'content': json.dumps({
                        'action': 'apply-file-priority', 'prompt': text,
                        'issue_description': 'File priority was ignored.',
                    })}
                if prompt.startswith('You are a senior software-engineering Skill Optimizer'):
                    mechanism = dict(MECHANISM)
                    if owner.policy in ('param-ok', 'param-missing', 'retry-command', 'wrong-args'):
                        mechanism['candidate_skill_bullet'] = PARAM_BULLET
                    elif owner.policy in ('code-change', 'fix-before', 'reread', 'print-diff', 'string-only',
                                          'commit-first'):
                        mechanism['candidate_skill_bullet'] = CODE_BULLET
                    return {'content': json.dumps(mechanism)}
                if prompt.startswith('You perform residual refinement'):
                    if owner.policy == 'mirror-fail':
                        return {'content': 'not-a-revision'}
                    return {'content': json.dumps({
                        'trigger_conditions': MECHANISM['trigger_conditions'] + ' The file value stays authoritative.',
                        'applicability_boundary': MECHANISM['applicability_boundary'],
                        'candidate_skill_bullet': REVISED_BULLET,
                        'revision_reason': 'The first action still failed the distinguishing test.',
                    })}
                value = {'reasoning': 'Retain a supported caller-contract verification procedure.',
                         'edits': [{'file': 'SKILL.md', 'op': 'append_to_section',
                                    'target_section': '# Test and diagnose',
                                    'content': 'Verify caller assumptions.'}],
                         'changelog_entries': ['Add caller-contract verification']}
                return {'content': '```json\n' + json.dumps(value) + '\n```'}

            def stats(self):
                return {'calls': self.n_calls, 'input_tokens': self.n_calls * 10,
                        'output_tokens': self.n_calls * 5, 'cost_usd': 0}

        return Client()


class ProgressiveLearningTests(unittest.TestCase):
    def setUp(self):
        self.preserved = (OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        seed_tree(self.seed)
        self.config = test_config()
        self.config['progressive_tree'] = {'enabled': True, 'tree': str(self.seed)}
        self.config['expansion'] = {'mode': 'off', 'asymmetric': 'A'}
        for role, name in (('model', 'solver'), ('judge_model', 'editor'), ('skill_editor_model', 'editor'),
                           ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst')):
            self.config[role]['name'] = name
        LearningBackend.barrier = threading.Barrier(5)
        LearningBackend.instances = []
        LearningBackend.grade_mode = 'file'
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        gate.start()
        self.addCleanup(gate.stop)

    def tearDown(self):
        self.assertEqual((OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes()), self.preserved)

    def run_tasks(self, tasks, policy='follow', resume=False, output=None):
        output = Path(output or (Path(self.tmp.name) / 'run'))
        return run_experiment(tasks, self.config, output, resume=resume,
                              backend_factory=LearningBackend, model_factory=LearningModels(policy))

    def test_two_tasks_write_one_leaf_and_the_next_task_reads_it(self):
        tasks = [{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'},
                 {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}]
        output = Path(self.tmp.name) / 'run'
        reports = self.run_tasks(tasks, output=output)
        first = read_json(output / 'task-0/update.json')
        second = read_json(output / 'task-1/update.json')
        self.assertEqual(len(reports), 2)
        self.assertTrue(first['accepted'])
        self.assertTrue(first['tree_accepted'])
        self.assertEqual(first['tree_decision'], 'leaf_accepted')
        self.assertEqual(first['before_tree_version'], read_json(output / 'checkpoint.json')['initial_tree_version'])
        self.assertNotEqual(first['after_tree_version'], first['before_tree_version'])
        self.assertEqual(second['before_tree_version'], first['after_tree_version'])
        self.assertEqual(second['before_skill_version'], first['after_skill_version'])
        self.assertEqual(len((output / 'skills/history.jsonl').read_text(encoding='utf-8').splitlines()), 2)
        leaf = first['tree_leaf']
        tree = load_tree(output / 'trees/versions' / f"{first['after_tree_version']}.yaml")
        node = tree.nodes[leaf['leaf_id']]
        self.assertEqual(content_version(node.premise, node.operation, node.verification), leaf['version'])
        self.assertIn('apply-file-priority', node.operation)
        self.assertEqual(tree.nodes['l2-env-slot'].operation, 'NODE_BODY l2-env-slot\n沿用环境给出的优先级。')
        evidences = first['tree_evidences']
        self.assertEqual([evidences[name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertEqual(evidences['action']['matched'], 'apply-file-priority')
        probe = LearningBackend({'id': 'synth-probe', 'prompt': 'Fix the visible priority issue'},
                                Path(self.tmp.name) / 'probe', self.config)
        self.assertFalse(probe.score('noop')['success'])
        self.assertFalse(probe.score('apply-env-priority')['success'])
        self.assertTrue(probe.score('apply-file-priority')['success'])
        opened = False
        for rollout in range(5):
            trajectory = read_json(output / f'task-1/rollout-{rollout}/trajectory.json')
            self.assertEqual(trajectory['progressive_tree']['tree_id'], 'learn-seed')
            events = trajectory['tree_navigation']
            expands = [event for event in events if event.get('node_after') == leaf['leaf_id']
                       and event.get('content_version') == leaf['version']]
            self.assertTrue(expands)
            self.assertTrue(any(event.get('command') == 'apply-file-priority' and event.get('sequence') > expands[0]['sequence']
                                for event in events))
            opened = True
        self.assertTrue(opened)
        scores = read_json(output / 'task-1/all-route-scores.json')['scores']
        self.assertTrue(all(item['success'] for item in scores))
        first_scores = read_json(output / 'task-0/all-route-scores.json')['scores']
        self.assertEqual(sum(item['success'] for item in first_scores), 4)
        self.assertFalse((output / 'task-0/traditional-failure').exists())
        self.assertTrue((output / 'task-0/trace2skill/rollout-0').is_dir())
        self.assertFalse((output / 'task-0/trace2skill/rollout-4').exists())
        for name in ('evidence-navigation.json', 'evidence-action.json', 'evidence-tests.json'):
            self.assertEqual(read_json(output / 'task-0/expansion' / name)['status'], 'supported')
        record = {
            'task_0_tree': first['before_tree_version'],
            'task_1_tree': second['before_tree_version'],
            'leaf_id': leaf['leaf_id'],
            'leaf_version': leaf['version'],
            'action': evidences['action']['matched'],
            'task_0_successes': sum(item['success'] for item in first_scores),
            'task_1_successes': sum(item['success'] for item in scores),
            'decision': first['tree_decision'],
        }
        print('CROSS_TASK ' + json.dumps(record))

    def test_passing_with_a_different_action_does_not_write_the_leaf(self):
        tasks = [{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'},
                 {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}]
        output = Path(self.tmp.name) / 'control'
        self.run_tasks(tasks, policy='other-action', output=output)
        first = read_json(output / 'task-0/update.json')
        self.assertTrue(first['accepted'])
        self.assertFalse(first['tree_accepted'])
        self.assertEqual(first['tree_decision'], 'verification_rejected')
        self.assertEqual(first['after_tree_version'], first['before_tree_version'])
        self.assertEqual(first['tree_evidences']['navigation']['status'], 'supported')
        self.assertEqual(first['tree_evidences']['navigation']['leaf_read'], True)
        self.assertEqual(first['tree_evidences']['action']['status'], 'unknown')
        self.assertEqual(first['tree_evidences']['action']['reason'], 'prescribed_action_not_observed')
        self.assertEqual(first['tree_evidences']['tests']['status'], 'supported')
        current = load_tree(output / 'trees/versions' / f"{first['after_tree_version']}.yaml")
        self.assertIn('l2-file-slot', current.nodes)
        self.assertNotIn(first['tree_leaf']['leaf_id'], current.nodes)
        second = read_json(output / 'task-1/update.json')
        self.assertEqual(second['before_skill_version'], first['after_skill_version'])
        self.assertEqual(second['before_tree_version'], first['after_tree_version'])
        print('NOT_WRITTEN ' + json.dumps({
            'decision': first['tree_decision'],
            'skill_accepted': first['accepted'],
            'tree_accepted': first['tree_accepted'],
            'navigation': first['tree_evidences']['navigation']['status'],
            'leaf_read': first['tree_evidences']['navigation']['leaf_read'],
            'action': first['tree_evidences']['action']['status'],
            'tests': first['tree_evidences']['tests']['status'],
            'after_tree_version': first['after_tree_version'],
        }))

    def test_passing_without_opening_the_leaf_does_not_write_it(self):
        output = Path(self.tmp.name) / 'skip'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='skip-leaf', output=output)
        first = read_json(output / 'task-0/update.json')
        self.assertTrue(first['accepted'])
        self.assertFalse(first['tree_accepted'])
        self.assertEqual(first['tree_decision'], 'verification_rejected')
        self.assertEqual(first['after_tree_version'], first['before_tree_version'])
        self.assertFalse(first['tree_evidences']['navigation']['leaf_read'])
        self.assertFalse(first['tree_evidences']['navigation']['opened_naturally'])
        self.assertEqual(first['tree_evidences']['tests']['status'], 'supported')
        current = load_tree(output / 'trees/versions' / f"{first['after_tree_version']}.yaml")
        self.assertNotIn(first['tree_leaf']['leaf_id'], current.nodes)

    def test_unclassifiable_observation_defers_the_mount(self):
        folder = Path(self.tmp.name) / 'deferred'
        skill = folder / 'skill'
        skill.mkdir(parents=True)
        (skill / 'SKILL.md').write_text('Generic repair notes.\n', encoding='utf-8', newline='\n')
        output = Path(self.tmp.name) / 'deferred-run'
        output.mkdir()
        tree_copy = output / 'tree.yaml'
        tree_copy.write_bytes(self.seed.read_bytes())
        result = {'rollout': 0, 'artifact': 'wrong-patch', 'status': 'Submitted', 'tree_navigation': [{
            'sequence': 2, 'kind': 'environment', 'command': 'check-config-priority', 'returncode': 0,
            'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
            'output': 'config_priority=unknown\n',
        }]}
        learned = learn_failure_on_tree(
            {'id': 'task-0', 'benchmark': 'terminal', 'prompt': 'Fix the visible priority issue'},
            [result], {0: {'success': False, 'graded': True}}, skill, self.config, folder, output,
            model_factory=LearningModels(), backend_factory=LearningBackend, tree_path=tree_copy,
            accepted_leaves={},
        )
        self.assertEqual(learned['decision'], 'mount_deferred')
        self.assertFalse(learned['accepted'])
        self.assertEqual(learned['source_mount']['rollout'], 0)
        self.assertEqual(learned['source_mount']['reason'], 'source_rollout_has_no_classifiable_observation')
        self.assertTrue((folder / 'expansion/deferred-mount.json').is_file())
        self.assertFalse((folder / 'expansion/solve-m0').exists())
        self.assertFalse((output / 'trees').exists())

    def test_all_failures_without_a_variant_skip_traditional_analysis(self):
        LearningBackend.grade_mode = 'all-fail'
        output = Path(self.tmp.name) / 'all-fail'

        def explode(*args, **kwargs):
            raise AssertionError('traditional failure analysis')

        with patch('rsi.agent.runner.evolve_skill', side_effect=explode):
            self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                           policy='invalid-variant', output=output)
        update = read_json(output / 'task-0/update.json')
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'no_valid_variant')
        self.assertEqual(update['after_tree_version'], update['before_tree_version'])
        self.assertFalse((output / 'task-0/traditional-failure').exists())
        self.assertFalse((output / 'task-0/trace2skill').exists())

    def test_interrupted_commit_does_not_publish_the_leaf_twice(self):
        output = Path(self.tmp.name) / 'resume'
        tasks = [{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}]
        real_write = checkpoints.write_json

        def fail_commit(path, value):
            if Path(path).name == 'checkpoint.json' and value.get('completed'):
                raise KeyboardInterrupt('before commit')
            return real_write(path, value)

        with patch('rsi.experiment.checkpoints.write_json', side_effect=fail_commit), self.assertRaises(KeyboardInterrupt):
            self.run_tasks(tasks, output=output)
        state, _saved, _groups = checkpoints.resume_request(output)
        self.assertEqual(state['completed'], [])
        self.assertEqual(state['current_tree_version'], state['initial_tree_version'])
        self.assertEqual(read_json(output / 'trees/current.json')['version'], state['initial_tree_version'])
        self.assertEqual(read_json(output / 'trees/accepted.json'), {})
        self.run_tasks(tasks, resume=True, output=output)
        state, _saved, _groups = checkpoints.resume_request(output)
        self.assertEqual(len(state['completed']), 1)
        update = state['completed'][0]['update']
        self.assertEqual(update['before_tree_version'], state['initial_tree_version'])
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(state['current_tree_version'], update['after_tree_version'])
        self.assertEqual(read_json(output / 'trees/current.json')['version'], update['after_tree_version'])
        self.assertEqual(list(read_json(output / 'trees/accepted.json')), [update['tree_leaf']['leaf_id']])
        self.assertEqual(len((output / 'skills/history.jsonl').read_text(encoding='utf-8').splitlines()), 1)
        leaf_hits = list((output / 'trees/versions').glob('*.yaml'))
        current = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        self.assertEqual(sum(1 for node in current.nodes.values()
                             if node.kind == 'skill' and 'apply-file-priority' in (node.operation or '')), 1)
        self.assertEqual(len(leaf_hits), 2)

    def test_revision_is_accepted_only_in_a_new_session(self):
        LearningBackend.grade_mode = 'revision'
        folder = Path(self.tmp.name) / 'm1'
        skill = folder / 'skill'
        skill.mkdir(parents=True)
        (skill / 'SKILL.md').write_text('Generic repair notes.\n', encoding='utf-8', newline='\n')
        output = Path(self.tmp.name) / 'm1-run'
        output.mkdir()
        tree_copy = output / 'tree.yaml'
        tree_copy.write_bytes(self.seed.read_bytes())
        result = {'rollout': 0, 'artifact': 'wrong-patch', 'status': 'Submitted', 'tree_navigation': [{
            'sequence': 2, 'kind': 'environment', 'command': 'check-config-priority', 'returncode': 0,
            'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
            'output': 'config_priority=file\n',
        }]}
        config = self.config
        config['progressive_tree'] = {'enabled': True, 'tree': str(tree_copy)}
        learned = learn_failure_on_tree(
            {'id': 'task-0', 'benchmark': 'terminal', 'prompt': 'Fix the visible priority issue'},
            [result], {0: {'success': False, 'graded': True}}, skill, config, folder, output,
            model_factory=LearningModels(), backend_factory=LearningBackend, tree_path=tree_copy,
            accepted_leaves={},
        )
        self.assertEqual(learned['decision'], 'm1_leaf_accepted')
        self.assertEqual(learned['session'], 'retest-m1')
        revision = read_json(folder / 'expansion/revision.json')
        self.assertNotEqual(revision['m0_version'], revision['m1_version'])
        self.assertEqual(learned['leaf']['version'], revision['m1_version'])
        first = read_json(folder / 'expansion/solve-m0/evidence-tests.json')
        second = read_json(folder / 'expansion/retest-m1/evidence-tests.json')
        self.assertEqual(first['status'], 'unsupported')
        self.assertEqual(second['status'], 'supported')
        written = load_tree(output / 'trees/versions' / f"{learned['version']}.yaml")
        self.assertIn('apply-revised-priority', written.nodes[learned['leaf']['leaf_id']].operation)
        self.assertNotIn('apply-file-priority', written.nodes[learned['leaf']['leaf_id']].operation)

    def test_unsupported_combination_is_rejected(self):
        self.config['expansion'] = {'mode': 'mech_practice', 'asymmetric': 'B'}
        with self.assertRaises(ValueError) as raised:
            self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}])
        self.assertIn('asymmetric A or B', str(raised.exception))
        self.assertIn('expansion.mode is off', str(raised.exception))

    def _rollout(self, output, number):
        return read_json(output / f'task-0/rollout-{number}/trajectory.json')

    def _assert_success_still_commits(self, output):
        update = read_json(output / 'task-0/update.json')
        self.assertTrue(update['accepted'])
        self.assertNotEqual(update['before_skill_version'], update['after_skill_version'])
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['after_tree_version'], update['before_tree_version'])
        self.assertEqual(len((output / 'skills/history.jsonl').read_text(encoding='utf-8').splitlines()), 1)
        return update

    def test_mount_follows_the_failure_that_produced_m0(self):
        LearningBackend.grade_mode = 'split-observe'
        output = Path(self.tmp.name) / 'mount'
        prompt = 'Fix the visible priority issue\nIDENTIFY_ROUTE'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': prompt}], output=output)
        update = read_json(output / 'task-0/update.json')
        file_events = self._rollout(output, 1)['tree_navigation']
        env_events = self._rollout(output, 4)['tree_navigation']
        file_check = next(event for event in file_events if event.get('command') == 'check-config-priority'
                          and 'config_priority=file' in (event.get('output') or ''))
        env_check = next(event for event in env_events if event.get('command') == 'check-config-priority'
                         and 'config_priority=env' in (event.get('output') or ''))
        self.assertGreater(env_check['sequence'], file_check['sequence'])
        self.assertEqual(update['source_mount']['rollout'], 1)
        self.assertEqual(update['source_mount']['check'], 'l1-config-priority')
        self.assertEqual(update['source_mount']['observation'], 'priority_file')
        self.assertEqual(update['source_mount']['sequence'], file_check['sequence'])
        self.assertEqual(update['source_mount']['reason'], 'source_observation')
        tree = load_tree(output / 'trees/versions' / f"{update['before_tree_version']}.yaml")
        failures = [self._rollout(output, 1), self._rollout(output, 4)]
        scores = {1: {'success': False, 'graded': True}, 4: {'success': False, 'graded': True}}
        skill = output / 'initial-skill'
        for ordered in (failures, list(reversed(failures))):
            side = Path(self.tmp.name) / f"remount-{ordered[0]['rollout']}"
            learned = learn_failure_on_tree(
                {'id': 'task-0', 'benchmark': 'terminal', 'prompt': prompt}, ordered, scores, skill,
                self.config, side, side / 'out', model_factory=LearningModels(),
                backend_factory=LearningBackend, tree_path=tree.source, accepted_leaves={},
            )
            self.assertEqual(learned['source_mount']['rollout'], 1)
            self.assertEqual(learned['source_mount']['observation'], 'priority_file')
            self.assertEqual(learned['source_mount']['check'], 'l1-config-priority')
            self.assertEqual(learned['source_mount']['sequence'], file_check['sequence'])
        route = {'rollout': 3, 'artifact': 'patch-file', 'tree_navigation': [
            {'sequence': 3, 'kind': 'environment', 'command': 'check-config-priority', 'returncode': 0,
             'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
             'output': 'config_priority=file\n'},
            {'sequence': 11, 'kind': 'environment', 'command': 'check-config-priority', 'returncode': 0,
             'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
             'output': 'config_priority=file\n'},
        ]}
        longer = {'rollout': 9, 'artifact': 'patch-env', 'tree_navigation': [
            {'sequence': 40, 'kind': 'environment', 'command': 'check-config-priority', 'returncode': 0,
             'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
             'output': 'config_priority=env\n'},
        ]}
        for ordered in ((route, longer), (longer, route)):
            found = grounded_mount(load_tree(self.seed), ordered, 3)
            self.assertEqual(found['observation'], 'priority_file')
            self.assertEqual(found['sequence'], 11)
            self.assertEqual(found['rollout'], 3)
        print('MOUNT_FILE ' + json.dumps(update['source_mount'], ensure_ascii=False))

    def test_env_observation_without_the_source_route_is_deferred(self):
        LearningBackend.grade_mode = 'file-blind'
        output = Path(self.tmp.name) / 'blind'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe',
                         'prompt': 'Fix the visible priority issue\nIDENTIFY_ROUTE'}], output=output)
        update = self._assert_success_still_commits(output)
        self.assertEqual(update['tree_decision'], 'mount_deferred')
        self.assertEqual(update['source_mount']['rollout'], 1)
        self.assertEqual(update['source_mount']['reason'], 'source_rollout_has_no_classifiable_observation')
        self.assertEqual(update['source_mount']['observation'], None)
        env_check = next(event for event in self._rollout(output, 4)['tree_navigation']
                         if event.get('command') == 'check-config-priority'
                         and 'config_priority=env' in (event.get('output') or ''))
        self.assertGreater(env_check['sequence'], 1)
        self.assertFalse((output / 'task-0/expansion/solve-m0').exists())
        print('MOUNT_DEFERRED ' + json.dumps(update['source_mount'], ensure_ascii=False))

    def test_ambiguous_observations_on_the_source_route_stay_deferred(self):
        LearningBackend.grade_mode = 'ambiguous'
        output = Path(self.tmp.name) / 'ambiguous'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe',
                         'prompt': 'Fix the visible priority issue\nRECHECK'}], output=output)
        update = self._assert_success_still_commits(output)
        self.assertEqual(update['tree_decision'], 'mount_deferred')
        self.assertEqual(update['source_mount']['rollout'], 4)
        self.assertEqual(update['source_mount']['reason'], 'source_rollout_mounts_disagree')
        self.assertEqual({item['observation'] for item in update['source_mount']['candidates']},
                         {'priority_file', 'priority_env'})

    def test_failed_command_and_comment_do_not_write_even_when_tests_pass(self):
        for policy, reason, detail in (
                ('param-missing', 'command_not_executed', None),
                ('comment-only', 'mention_is_not_adoption', 'comment')):
            with self.subTest(policy=policy):
                output = Path(self.tmp.name) / policy
                self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                               policy=policy, output=output)
                update = self._assert_success_still_commits(output)
                self.assertEqual(update['tree_decision'], 'verification_rejected')
                action = update['tree_evidences']['action']
                navigation = update['tree_evidences']['navigation']
                tests = update['tree_evidences']['tests']
                self.assertEqual(navigation['status'], 'supported')
                self.assertEqual(tests['status'], 'supported')
                self.assertEqual(action['status'], 'unknown')
                self.assertEqual(action['reason'], reason)
                if detail is not None:
                    self.assertEqual(action['detail'], detail)
                if reason == 'command_not_executed':
                    self.assertEqual(action['returncode'], 127)
                    self.assertIn('command not found', action['result'])
                    self.assertEqual(action['arguments'], ['--source', 'file'])
                current = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
                self.assertNotIn(update['tree_leaf']['leaf_id'], current.nodes)
                print('ACTION_REJECT ' + json.dumps({
                    'policy': policy, 'status': action['status'], 'reason': action['reason'],
                    'detail': action.get('detail'), 'returncode': action.get('returncode'),
                    'command': action.get('command'), 'navigation': navigation['status'],
                    'tests': tests['status'], 'skill_accepted': update['accepted'],
                    'tree_accepted': update['tree_accepted'],
                }, ensure_ascii=False))

    def test_parameterized_command_and_code_change_write_separate_evidence(self):
        LearningBackend.grade_mode = 'file'
        output = Path(self.tmp.name) / 'param'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='param-ok', output=output)
        update = read_json(output / 'task-0/update.json')
        action = update['tree_evidences']['action']
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(action['status'], 'supported')
        self.assertEqual(action['reason'], 'command_succeeded')
        self.assertEqual(action['command'], 'apply-file-priority --source file')
        self.assertEqual(action['arguments'], ['--source', 'file'])
        self.assertEqual(action['returncode'], 0)
        self.assertIn('applied source=file', action['result'])
        self.assertEqual(update['tree_evidences']['navigation']['status'], 'supported')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        self.assertTrue(update['accepted'])
        print('ACTION_COMMAND ' + json.dumps({
            'leaf_id': update['tree_leaf']['leaf_id'], 'leaf_version': update['tree_leaf']['version'],
            'status': action['status'], 'reason': action['reason'], 'command': action['command'],
            'arguments': action['arguments'], 'returncode': action['returncode'], 'result': action['result'],
            'source_rollout': update['source_mount']['rollout'],
            'observation': update['source_mount']['observation'],
            'sequence': update['source_mount']['sequence'],
        }, ensure_ascii=False))

        output = Path(self.tmp.name) / 'code'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='code-change', output=output)
        update = read_json(output / 'task-0/update.json')
        action = update['tree_evidences']['action']
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(action['status'], 'supported')
        self.assertEqual(action['reason'], 'code_change_applied')
        self.assertEqual(action['path'], 'src/priority.py')
        self.assertEqual(action['added'], 'priority = read_file_priority()')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        written = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        self.assertIn('priority = read_file_priority()', written.nodes[update['tree_leaf']['leaf_id']].operation)
        events = read_json(output / 'task-0/expansion/solve-m0/rollout-0/trajectory.json')['tree_navigation']
        opened = [event for event in events if event.get('content_version') == update['tree_leaf']['version']]
        self.assertEqual(action['adopted_expand']['sequence'], opened[0]['sequence'])
        self.assertEqual(action['adopted_expand']['observation'], 'priority_file')
        self.assertNotIn('priority = read_file_priority()', opened[0].get('workspace_baseline') or '')
        for rollout in range(5):
            training = read_json(output / f'task-0/rollout-{rollout}/trajectory.json')['tree_navigation']
            self.assertFalse(any('workspace_baseline' in event for event in training))
        print('ACTION_CODE ' + json.dumps({
            'leaf_id': update['tree_leaf']['leaf_id'], 'leaf_version': update['tree_leaf']['version'],
            'status': action['status'], 'reason': action['reason'], 'path': action['path'],
            'added': action['added'], 'expand_sequence': action['adopted_expand']['sequence'],
            'observation': action['adopted_expand']['observation'],
            'session': action['adopted_expand']['session'],
            'source_rollout': update['source_mount']['rollout'],
        }, ensure_ascii=False))

    def test_action_evidence_rejects_mentions_preexisting_edits_and_contrary_arguments(self):
        operation = 'run `apply-file-priority --source file` and keep `priority = read_file_priority()`'
        base = dict(leaf_id='l2-mech', leaf_version='version-a', opened_naturally=True, opened_version='version-a',
                    workspace_baseline='', workspace_baseline_status='captured')
        missing = action_evidence([
            {'sequence': 5, 'kind': 'environment', 'command': 'apply-file-priority --source file',
             'returncode': 127, 'output': 'apply-file-priority: command not found\n'},
        ], operation, 'apply-file-priority --source file', expand_sequence=4, **base)
        self.assertEqual(missing['status'], 'unknown')
        self.assertEqual(missing['reason'], 'command_not_executed')
        comment = action_evidence([], operation, COMMENT_DIFF, expand_sequence=4, **base)
        self.assertEqual(comment['status'], 'unknown')
        self.assertEqual(comment['reason'], 'mention_is_not_adoption')
        self.assertEqual(comment['detail'], 'comment')
        deleted = action_evidence([], 'keep `priority = read_file_priority()`', DELETED_DIFF,
                                  expand_sequence=4, **base)
        self.assertEqual(deleted['status'], 'unknown')
        self.assertEqual(deleted['reason'], 'mention_is_not_adoption')
        self.assertEqual(deleted['detail'], 'deleted_line')
        stale = action_evidence([
            {'sequence': 2, 'kind': 'environment', 'command': 'git diff', 'returncode': 0, 'output': CODE_DIFF},
        ], 'keep `priority = read_file_priority()`', CODE_DIFF, expand_sequence=4,
            workspace_baseline=CODE_DIFF, **{key: value for key, value in base.items()
                                             if key != 'workspace_baseline'})
        self.assertEqual(stale['status'], 'unknown')
        self.assertEqual(stale['reason'], 'preexisting_change')
        contrary = action_evidence([
            {'sequence': 5, 'kind': 'environment', 'command': 'apply-file-priority --source env',
             'returncode': 0, 'output': 'applied source=env\n'},
        ], operation, '', expand_sequence=4, **base)
        self.assertEqual(contrary['status'], 'unsupported')
        self.assertEqual(contrary['reason'], 'contrary_arguments')
        self.assertEqual(contrary['arguments'], ['--source', 'env'])
        unread = action_evidence([
            {'sequence': 5, 'kind': 'environment', 'command': 'apply-file-priority --source file',
             'returncode': 0, 'output': 'applied source=file\n'},
        ], operation, '', expand_sequence=4, leaf_id='l2-mech', leaf_version='version-a',
            opened_naturally=False, opened_version=None)
        self.assertEqual(unread['status'], 'unknown')
        self.assertEqual(unread['reason'], 'leaf_not_associated')
        quoted = action_evidence([], 'keep `priority = read_file_priority()`', STRING_DIFF,
                                 expand_sequence=4, **base)
        self.assertEqual(quoted['reason'], 'mention_is_not_adoption')
        self.assertEqual(quoted['detail'], 'string')
        test_string = action_evidence([], 'keep `priority = read_file_priority()`', TEST_STRING_DIFF,
                                      expand_sequence=4, **base)
        self.assertEqual(test_string['detail'], 'string')
        test_assignment = action_evidence([], 'keep `priority = read_file_priority()`', HELP_ASSIGNMENT_DIFF,
                                          expand_sequence=4, **base)
        self.assertEqual(test_assignment['detail'], 'test_file')
        printed = action_evidence([
            {'sequence': 5, 'kind': 'environment', 'command': 'print-proposed-diff',
             'returncode': 0, 'output': PROPOSED_DIFF},
        ], 'keep `priority = read_file_priority()`', '', expand_sequence=4, **base)
        self.assertEqual(printed['reason'], 'change_not_submitted')
        unavailable = action_evidence([], 'keep `priority = read_file_priority()`', CODE_DIFF,
                                      expand_sequence=4, leaf_id='l2-mech', leaf_version='version-a',
                                      opened_naturally=True, opened_version='version-a')
        self.assertEqual(unavailable['reason'], 'workspace_baseline_unavailable')
        command_still = action_evidence([
            {'sequence': 5, 'kind': 'environment', 'command': 'apply-file-priority --source file',
             'returncode': 0, 'output': 'applied source=file\n'},
        ], operation, '', expand_sequence=4, leaf_id='l2-mech', leaf_version='version-a',
            opened_naturally=True, opened_version='version-a')
        self.assertEqual(command_still['reason'], 'command_succeeded')
        regression = 'Add a regression test `def test_file_priority_wins():` for the loader.'
        added_test = action_evidence([], regression, TEST_CODE_DIFF, expand_sequence=4, **base)
        self.assertEqual(added_test['status'], 'supported')
        self.assertEqual(added_test['reason'], 'code_change_applied')
        self.assertEqual(added_test['path'], 'tests/test_priority.py')
        quoted_test = action_evidence(
            [], regression, '--- a/README.md\n+++ b/README.md\n@@ -0,0 +1 @@\n+note = "def test_file_priority_wins():"\n',
            expand_sequence=4, **base)
        self.assertEqual(quoted_test['reason'], 'mention_is_not_adoption')
        self.assertEqual(quoted_test['detail'], 'string')

    def _variant_events(self, output):
        return read_json(output / 'task-0/expansion/solve-m0/rollout-0/trajectory.json')['tree_navigation']

    def _event_order(self, events):
        return [{'sequence': event.get('sequence'), 'kind': event.get('kind'), 'command': event.get('command')}
                for event in events]

    def test_body_before_the_first_disclosure_stays_a_leak_and_a_reread_keeps_the_first(self):
        tree = load_tree(self.seed)
        secret = 'SECRET_BODY'

        def check(sequence):
            return {'sequence': sequence, 'kind': 'environment', 'command': 'check-config-priority',
                    'returncode': 0, 'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
                    'output': 'config_priority=file\n'}

        def expand(sequence):
            return {'sequence': sequence, 'kind': 'expand', 'command': 'rsi-tree expand l2-file-slot',
                    'returncode': 0, 'node_before': 'l1-config-priority', 'node_after': 'l2-file-slot',
                    'output': secret + '\n', 'content_version': 'version-a'}

        record = verification_from_navigation(
            [check(1), expand(2),
             {'sequence': 3, 'kind': 'back', 'command': 'rsi-tree back', 'returncode': 0,
              'node_before': 'l2-file-slot', 'node_after': 'l1-config-priority', 'output': 'moved: yes\n'},
             check(4), expand(5)],
            tree, target_leaf_id='l2-file-slot', target_version='version-a',
            check_id='l1-config-priority', secret_text=secret, session='solve-m0/rollout-0')
        self.assertTrue(record['opened_naturally'])
        self.assertEqual(record['support']['sequence'], 1)
        self.assertEqual([item['sequence'] for item in record['disclosures']], [2, 5])
        self.assertTrue(all(item['status'] == 'supported' and item['observation'] == 'priority_file'
                            and item['session'] == 'solve-m0/rollout-0' for item in record['disclosures']))
        leaked = verification_from_navigation(
            [{'sequence': 1, 'kind': 'environment', 'command': 'echo', 'returncode': 0,
              'node_before': 'l0-root', 'node_after': 'l0-root', 'output': secret + '\n'},
             check(2), expand(3), check(4), expand(5)],
            tree, target_leaf_id='l2-file-slot', target_version='version-a',
            check_id='l1-config-priority', secret_text=secret, session='solve-m0/rollout-0')
        self.assertFalse(leaked['opened_naturally'])
        self.assertTrue(all(item['reason'] == 'body_visible_before_expand' for item in leaked['disclosures']))

    def test_silent_fix_before_the_leaf_does_not_write(self):
        output = Path(self.tmp.name) / 'silent'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='fix-before', output=output)
        update = self._assert_success_still_commits(output)
        action = update['tree_evidences']['action']
        events = self._variant_events(output)
        expands = [event for event in events if event.get('content_version')]
        silent = next(event for event in events if event.get('command') == 'apply-silent-fix')
        self.assertEqual(action['status'], 'unknown')
        self.assertEqual(action['reason'], 'preexisting_change')
        self.assertEqual(update['tree_evidences']['navigation']['status'], 'supported')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        self.assertLess(silent['sequence'], expands[0]['sequence'])
        self.assertEqual(len(expands), 1)
        self.assertIn('priority = read_file_priority()', expands[0].get('workspace_baseline') or '')
        self.assertNotIn('apply-code-change', [event.get('command') for event in events])
        for rollout in range(5):
            training = read_json(output / f'task-0/rollout-{rollout}/trajectory.json')['tree_navigation']
            self.assertFalse(any('workspace_baseline' in event for event in training))
        print('SILENT_BEFORE ' + json.dumps({
            'order': self._event_order(events), 'status': action['status'], 'reason': action['reason'],
            'navigation': 'supported', 'tests': 'supported', 'skill_accepted': update['accepted'],
            'tree_accepted': update['tree_accepted'], 'expand_sequence': expands[0]['sequence'],
        }, ensure_ascii=False))

    def test_reread_keeps_the_change_from_the_first_disclosure(self):
        output = Path(self.tmp.name) / 'reread'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='reread', output=output)
        update = read_json(output / 'task-0/update.json')
        action = update['tree_evidences']['action']
        events = self._variant_events(output)
        expands = [event for event in events if event.get('content_version') == update['tree_leaf']['version']]
        change = next(event for event in events if event.get('command') == 'apply-code-change')
        self.assertTrue(update['accepted'])
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(action['status'], 'supported')
        self.assertEqual(action['reason'], 'code_change_applied')
        self.assertEqual(action['added'], 'priority = read_file_priority()')
        self.assertEqual(len(expands), 2)
        self.assertEqual(action['adopted_expand']['sequence'], expands[0]['sequence'])
        self.assertEqual(action['adopted_expand']['observation'], 'priority_file')
        self.assertEqual(action['adopted_expand']['session'], 'solve-m0/rollout-0')
        self.assertLess(expands[0]['sequence'], change['sequence'])
        self.assertLess(change['sequence'], expands[1]['sequence'])
        self.assertNotIn('priority = read_file_priority()', expands[0].get('workspace_baseline') or '')
        self.assertIn('priority = read_file_priority()', expands[1].get('workspace_baseline') or '')
        self.assertEqual(update['tree_evidences']['navigation']['status'], 'supported')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        print('REREAD ' + json.dumps({
            'order': self._event_order(events),
            'adopted_expand': action['adopted_expand'],
            'path': action['path'], 'added': action['added'], 'reason': action['reason'],
            'tree_accepted': update['tree_accepted'], 'skill_accepted': update['accepted'],
        }, ensure_ascii=False))

    def test_printed_diff_and_string_mention_do_not_write(self):
        for policy, reason, detail in (
                ('print-diff', 'change_not_submitted', None),
                ('string-only', 'mention_is_not_adoption', 'string')):
            with self.subTest(policy=policy):
                output = Path(self.tmp.name) / policy
                self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                               policy=policy, output=output)
                update = self._assert_success_still_commits(output)
                action = update['tree_evidences']['action']
                self.assertEqual(update['tree_evidences']['navigation']['status'], 'supported')
                self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
                self.assertEqual(action['status'], 'unknown')
                self.assertEqual(action['reason'], reason)
                if detail is not None:
                    self.assertEqual(action['detail'], detail)
                print('ACTION_REJECT ' + json.dumps({
                    'policy': policy, 'status': action['status'], 'reason': action['reason'],
                    'detail': action.get('detail'), 'navigation': 'supported', 'tests': 'supported',
                    'skill_accepted': update['accepted'], 'tree_accepted': update['tree_accepted'],
                }, ensure_ascii=False))

    def test_disclosure_snapshot_does_not_change_the_git_index(self):
        root = Path(self.tmp.name) / 'git-repo'
        root.mkdir()
        subprocess.run(['git', 'init'], cwd=root, check=True, capture_output=True, text=True)
        (root / 'src').mkdir()
        (root / 'src' / 'priority.py').write_text('priority = os.environ.get("PRIORITY")\n',
                                                  encoding='utf-8', newline='\n')
        subprocess.run(['git', 'add', 'src/priority.py'], cwd=root, check=True, capture_output=True, text=True)
        subprocess.run(['git', '-c', 'user.email=t@example.com', '-c', 'user.name=Tester',
                        'commit', '-m', 'init'], cwd=root, check=True, capture_output=True, text=True)
        base = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()
        (root / 'src' / 'priority.py').write_text('priority = read_file_priority()\n',
                                                  encoding='utf-8', newline='\n')
        (root / 'notes.txt').write_text('later\n', encoding='utf-8', newline='\n')
        before = subprocess.run(['git', 'status', '--porcelain'], cwd=root, capture_output=True, text=True).stdout
        cached_before = subprocess.run(['git', 'diff', '--cached'], cwd=root, capture_output=True, text=True).stdout
        file_before = (root / 'src' / 'priority.py').read_bytes()

        class Env:
            def execute(self, command, cwd=''):
                completed = subprocess.run(shlex.split(command, posix=True), cwd=root,
                                           capture_output=True, text=True)
                output = completed.stdout or ''
                if completed.returncode not in (0, 1):
                    output += completed.stderr or ''
                return {'returncode': completed.returncode, 'output': output}

        captured = capture_workspace_baseline(Env(), base=base)
        after = subprocess.run(['git', 'status', '--porcelain'], cwd=root, capture_output=True, text=True).stdout
        cached_after = subprocess.run(['git', 'diff', '--cached'], cwd=root, capture_output=True, text=True).stdout
        self.assertEqual(captured['status'], 'captured')
        self.assertEqual(captured['base'], base)
        self.assertEqual(before, after)
        self.assertEqual(cached_before, '')
        self.assertEqual(cached_after, '')
        self.assertEqual((root / 'src' / 'priority.py').read_bytes(), file_before)
        self.assertIn('priority = read_file_priority()', captured['diff'])
        self.assertIn('notes.txt', captured['diff'])

    def test_gate_committed_fix_stays_on_the_rollout_base(self):
        repo = GitRollout(Path(self.tmp.name) / 'committed-base')
        repo.commit_fix()
        head_diff = subprocess.run(['git', 'diff', 'HEAD'], cwd=repo.root, capture_output=True, text=True).stdout
        before = subprocess.run(['git', 'status', '--porcelain'], cwd=repo.root, capture_output=True, text=True).stdout
        cached_before = subprocess.run(['git', 'diff', '--cached'], cwd=repo.root,
                                       capture_output=True, text=True).stdout

        class Env:
            def execute(self, command, cwd=''):
                return repo.run(command)

        missing = capture_workspace_baseline(Env())
        captured = capture_workspace_baseline(Env(), base=repo.base)
        after = subprocess.run(['git', 'status', '--porcelain'], cwd=repo.root, capture_output=True, text=True).stdout
        cached_after = subprocess.run(['git', 'diff', '--cached'], cwd=repo.root,
                                      capture_output=True, text=True).stdout
        self.assertEqual(head_diff.strip(), '')
        self.assertEqual(missing['status'], 'unavailable')
        self.assertEqual(missing['reason'], 'rollout_base_missing')
        self.assertEqual(captured['status'], 'captured')
        self.assertEqual(captured['base'], repo.base)
        self.assertIn('priority = read_file_priority()', captured['diff'])
        self.assertEqual(before, after)
        self.assertEqual(cached_before, cached_after)
        evidence = action_evidence(
            [], 'keep `priority = read_file_priority()`', captured['diff'], expand_sequence=4,
            leaf_id='l2-mech', leaf_version='version-a', opened_naturally=True, opened_version='version-a',
            workspace_baseline=captured['diff'], workspace_baseline_status='captured')
        self.assertEqual(evidence['status'], 'unknown')
        self.assertEqual(evidence['reason'], 'preexisting_change')
        print('GATE_BASE ' + json.dumps({
            'base': captured['base'], 'head_diff_empty': True, 'status': evidence['status'],
            'reason': evidence['reason'], 'index_unchanged': True,
        }, ensure_ascii=False))

    def test_gate_comment_suffix_is_not_adoption_but_a_new_function_is(self):
        operation = 'keep `priority = read_file_priority()`'
        kwargs = dict(expand_sequence=4, leaf_id='l2-mech', leaf_version='version-a',
                      opened_naturally=True, opened_version='version-a',
                      workspace_baseline='', workspace_baseline_status='captured')
        comment = (
            '--- a/src/priority.py\n+++ b/src/priority.py\n'
            '@@ -1,3 +1,3 @@ def load():\n'
            ' def load():\n'
            '-    priority = read_file_priority()\n'
            '+    priority = read_file_priority()  # keep the file value\n'
            '     return priority\n'
        )
        added = (
            '--- a/src/priority.py\n+++ b/src/priority.py\n'
            '@@ -1,4 +1,8 @@ def load():\n'
            ' def load():\n'
            '     priority = read_file_priority()\n'
            '     return priority\n'
            ' \n'
            '+def apply_file():\n'
            '+    priority = read_file_priority()\n'
            '+    return priority\n'
            ' def other():\n'
        )
        decorated = action_evidence([], operation, comment, **kwargs)
        fresh = action_evidence([], operation, added, **kwargs)
        unresolved = action_evidence([], operation, '+priority = read_file_priority()\n', **kwargs)
        self.assertEqual(decorated['status'], 'unknown')
        self.assertEqual(decorated['reason'], 'implementation_unchanged')
        self.assertEqual(decorated['path'], 'src/priority.py')
        self.assertEqual(decorated['location'], 'load')
        self.assertEqual(fresh['status'], 'supported')
        self.assertEqual(fresh['reason'], 'code_change_applied')
        self.assertEqual(fresh['path'], 'src/priority.py')
        self.assertEqual(fresh['location'], 'apply_file')
        self.assertEqual(fresh['line'], 6)
        self.assertEqual(fresh['change'], 'priority = read_file_priority()')
        self.assertEqual(unresolved['status'], 'unknown')
        self.assertEqual(unresolved['reason'], 'implementation_unresolved')
        print('GATE_LOCATION ' + json.dumps({
            'comment': {'status': decorated['status'], 'reason': decorated['reason'],
                        'path': decorated['path'], 'location': decorated['location'],
                        'change': decorated['change']},
            'added': {'status': fresh['status'], 'reason': fresh['reason'], 'path': fresh['path'],
                      'location': fresh['location'], 'line': fresh['line'], 'change': fresh['change']},
            'unresolved': unresolved['reason'],
        }, ensure_ascii=False))

    def test_gate_each_disclosure_window_is_judged_on_its_own(self):
        operation = PARAM_BULLET

        def disclosure(sequence, check_sequence):
            return {'session': 'solve-m0/rollout-0', 'leaf_id': 'leaf', 'version': 'version-a',
                    'sequence': sequence, 'observation': 'priority_file', 'check_sequence': check_sequence,
                    'status': 'supported'}

        def expand(sequence):
            return {'sequence': sequence, 'kind': 'expand', 'workspace_baseline_status': 'captured',
                    'workspace_baseline': ''}

        events = [
            expand(4),
            {'sequence': 5, 'kind': 'environment', 'command': 'apply-file-priority --source env',
             'returncode': 0, 'output': 'applied source=env\n'},
            expand(8),
            {'sequence': 9, 'kind': 'environment', 'command': 'apply-file-priority --source file',
             'returncode': 0, 'output': 'applied source=file\n'},
        ]
        corrected = evidence_for_disclosures(
            events, operation, '', [disclosure(4, 3), disclosure(8, 7)],
            leaf_id='leaf', leaf_version='version-a')
        only_wrong = evidence_for_disclosures(
            events[:2], operation, '', [disclosure(4, 3)], leaf_id='leaf', leaf_version='version-a')
        self.assertEqual(corrected['status'], 'supported')
        self.assertEqual(corrected['reason'], 'command_succeeded')
        self.assertEqual(corrected['adopted_expand']['sequence'], 8)
        self.assertEqual(corrected['audit'][0]['sequence'], 4)
        self.assertEqual(corrected['audit'][0]['reason'], 'contrary_arguments')
        self.assertEqual(corrected['audit'][0]['arguments'], ['--source', 'env'])
        self.assertEqual(only_wrong['status'], 'unsupported')
        self.assertEqual(only_wrong['reason'], 'contrary_arguments')
        self.assertEqual(only_wrong['arguments'], ['--source', 'env'])

    def test_gate_full_operation_entry_before_the_first_expand(self):
        tree = load_tree(self.seed)
        bullet = ('- **File priority:** when a repository config sets priority to file, '
                  'run `apply-file-priority --source file` before an environment override.')
        secret = 'SECRET_BODY'
        body = secret + '\n' + bullet + '\n'

        def check(sequence):
            return {'sequence': sequence, 'kind': 'environment', 'command': 'check-config-priority',
                    'returncode': 0, 'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
                    'output': 'config_priority=file\n'}

        def expand(sequence):
            return {'sequence': sequence, 'kind': 'expand', 'command': 'rsi-tree expand l2-file-slot',
                    'returncode': 0, 'node_before': 'l1-config-priority', 'node_after': 'l2-file-slot',
                    'output': body, 'content_version': 'version-a'}

        def judge(events):
            return verification_from_navigation(
                events, tree, target_leaf_id='l2-file-slot', target_version='version-a',
                check_id='l1-config-priority', secret_text=secret, operation_entry=bullet,
                session='solve-m0/rollout-0')

        premature = judge([
            {'sequence': 1, 'kind': 'environment', 'command': 'echo', 'returncode': 0,
             'node_before': 'l0-root', 'node_after': 'l0-root', 'output': bullet + '\n'},
            check(2), expand(3),
        ])
        named = judge([
            {'sequence': 1, 'kind': 'environment', 'command': 'echo', 'returncode': 0,
             'node_before': 'l0-root', 'node_after': 'l0-root', 'output': 'apply-file-priority\n'},
            check(2), expand(3),
        ])
        reread = judge([
            check(1), expand(2),
            {'sequence': 3, 'kind': 'back', 'command': 'rsi-tree back', 'returncode': 0,
             'node_before': 'l2-file-slot', 'node_after': 'l1-config-priority', 'output': 'moved: yes\n'},
            check(4), expand(5),
        ])
        self.assertFalse(premature['opened_naturally'])
        self.assertEqual(premature['support']['reason'], 'body_visible_before_expand')
        self.assertTrue(named['opened_naturally'])
        self.assertEqual(named['support']['reason'], 'observation_supports_leaf')
        self.assertTrue(reread['opened_naturally'])
        self.assertEqual(reread['support']['sequence'], 1)
        self.assertEqual(reread['disclosures'][0]['sequence'], 2)
        self.assertEqual(reread['disclosures'][0]['reason'], 'observation_supports_leaf')
        self.assertEqual(reread['disclosures'][1]['reason'], 'observation_supports_leaf')
        print('GATE_ENTRY ' + json.dumps({
            'full_bullet': premature['support']['reason'],
            'command_name': named['support']['reason'],
            'reread_sequence': reread['support']['sequence'],
            'reread_disclosures': [item['sequence'] for item in reread['disclosures']],
        }, ensure_ascii=False))

    def test_committed_fix_before_the_leaf_does_not_write(self):
        output = Path(self.tmp.name) / 'commit-first'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='commit-first', output=output)
        update = self._assert_success_still_commits(output)
        action = update['tree_evidences']['action']
        events = self._variant_events(output)
        expands = [event for event in events if event.get('content_version')]
        committed = next(event for event in events if event.get('command') == 'commit-file-fix')
        trajectory = read_json(output / 'task-0/expansion/solve-m0/rollout-0/trajectory.json')
        repo = output / 'task-0/expansion/solve-m0/rollout-0/repo'
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, check=True,
                              capture_output=True, text=True).stdout.strip()
        head_diff = subprocess.run(['git', 'diff', 'HEAD'], cwd=repo, check=True,
                                   capture_output=True, text=True).stdout
        self.assertEqual(action['status'], 'unknown')
        self.assertEqual(action['reason'], 'preexisting_change')
        self.assertEqual(update['tree_evidences']['navigation']['status'], 'supported')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        self.assertLess(committed['sequence'], expands[0]['sequence'])
        self.assertEqual(len(expands), 1)
        self.assertNotIn('apply-code-change', [event.get('command') for event in events])
        self.assertRegex(expands[0]['workspace_base'], r'^[0-9a-f]{40}$')
        self.assertNotEqual(expands[0]['workspace_base'], head)
        self.assertEqual(head_diff.strip(), '')
        self.assertIn('priority = read_file_priority()', expands[0].get('workspace_baseline') or '')
        self.assertIn('priority = read_file_priority()', trajectory.get('artifact') or '')
        for rollout in range(5):
            training = read_json(output / f'task-0/rollout-{rollout}/trajectory.json')['tree_navigation']
            self.assertFalse(any('workspace_baseline' in event for event in training))
        print('ENTRY_NO_WRITE ' + json.dumps({
            'order': self._event_order(events), 'status': action['status'], 'reason': action['reason'],
            'base': expands[0]['workspace_base'], 'head': head, 'navigation': 'supported',
            'tests': 'supported', 'skill_accepted': update['accepted'],
            'tree_accepted': update['tree_accepted'],
        }, ensure_ascii=False))

    def test_corrected_command_after_reread_writes_the_second_expand(self):
        output = Path(self.tmp.name) / 'retry-command'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='retry-command', output=output)
        update = read_json(output / 'task-0/update.json')
        action = update['tree_evidences']['action']
        events = self._variant_events(output)
        expands = [event for event in events if event.get('content_version') == update['tree_leaf']['version']]
        wrong = next(event for event in events if event.get('command') == 'apply-file-priority --source env')
        right = next(event for event in events if event.get('command') == 'apply-file-priority --source file')
        self.assertTrue(update['accepted'])
        self.assertTrue(update['tree_accepted'])
        self.assertNotEqual(update['after_tree_version'], update['before_tree_version'])
        self.assertEqual(len((output / 'skills/history.jsonl').read_text(encoding='utf-8').splitlines()), 1)
        self.assertEqual(action['status'], 'supported')
        self.assertEqual(action['reason'], 'command_succeeded')
        self.assertEqual(len(expands), 2)
        self.assertEqual(action['adopted_expand']['sequence'], expands[1]['sequence'])
        self.assertEqual(action['adopted_expand']['session'], 'solve-m0/rollout-0')
        self.assertEqual(action['adopted_expand']['observation'], 'priority_file')
        self.assertLess(expands[0]['sequence'], wrong['sequence'])
        self.assertLess(wrong['sequence'], expands[1]['sequence'])
        self.assertLess(expands[1]['sequence'], right['sequence'])
        self.assertEqual(action['audit'][0]['sequence'], expands[0]['sequence'])
        self.assertEqual(action['audit'][0]['reason'], 'contrary_arguments')
        self.assertEqual(action['audit'][0]['arguments'], ['--source', 'env'])
        self.assertEqual(update['tree_evidences']['navigation']['status'], 'supported')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        written = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        self.assertIn('apply-file-priority --source file', written.nodes[update['tree_leaf']['leaf_id']].operation)
        print('ENTRY_CORRECTED ' + json.dumps({
            'order': self._event_order(events),
            'adopted_expand': action['adopted_expand'],
            'audit': action['audit'],
            'reason': action['reason'],
            'tree_accepted': update['tree_accepted'],
            'skill_accepted': update['accepted'],
        }, ensure_ascii=False))

    def test_wrong_arguments_alone_do_not_write(self):
        output = Path(self.tmp.name) / 'wrong-args'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       policy='wrong-args', output=output)
        update = self._assert_success_still_commits(output)
        action = update['tree_evidences']['action']
        self.assertEqual(update['tree_evidences']['navigation']['status'], 'supported')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        self.assertEqual(action['status'], 'unsupported')
        self.assertEqual(action['reason'], 'contrary_arguments')
        self.assertEqual(action['arguments'], ['--source', 'env'])
