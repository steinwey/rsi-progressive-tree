"""ReasoningBank + MaTTS (Parallel Scaling) structured reasoning-memory baseline.

Faithful re-implementation of "ReasoningBank: Scaling Agent Self-Evolving with
Reasoning Memory" (arXiv:2509.25140) restricted to the *parallel* test-time
scaling path (MaTTS Parallel Scaling).  It is a standalone baseline: it never
writes SKILL.md, never enables ``progressive_tree`` and never reads a hidden
formal grade before learning.

The four algorithmic stages of the paper map onto this module as follows.

1. Structured memory bank.  A memory item is a strategy-level lesson distilled
   from earlier milestones::

       {id, title, description, content, outcome_type, source_task_id,
        milestone_index, scope_key, keywords, created_ts}

   ``outcome_type`` is one of ``success`` (a behaviour that recurred in
   trajectories the proxy judge accepted), ``failure`` (a counterfactual lesson
   distilled from a rejected trajectory) or ``contrast`` (a decision boundary
   that only becomes visible when two trajectories disagree).  The bank lives
   in an immutable, hash-addressed snapshot store (``matts/versions/<16-hex>.json``)
   with human-readable ``matts/current.json`` and ``matts/items.jsonl``
   projections, and is committed atomically with ``checkpoint.json``.

2. Task-conditioned top-K retrieval (``prepare_task``).  Before milestone x_t
   the raw task statement alone is used to rank already-committed items with a
   purely local, CPU-only scorer: Okapi BM25 over the item text plus coverage of
   the item's code-identifier keywords and repository-path keywords, filtered by
   ``min_score`` and ``scope: chain | global``.  The top-K items are rendered
   under a hard ``char_budget`` and prepended as a *ReasoningBank Memory* block.
   The full ranking is archived in ``matts/retrieval.json``.

3. MaTTS parallel exploration.  Five independent solver rollouts attempt the
   same milestone and the zero-ground-truth proxy judge labels each of them from
   visible local evidence only (see ``rsi.skills.proxy_judge``).

4. MaTTS parallel self-contrast extraction (``evolve_skill``).  A temperature
   0.0, JSON-mode extractor reads all five visible trajectories together with
   the proxy verdicts, contrasts them against each other and emits at most
   ``max_items_per_task`` general strategy items.  New items are de-duplicated
   against the matching scope window, appended to the bank, and a new immutable
   snapshot is materialised.  This happens strictly *before* any official
   grading call: the runner defers ``handle.score()`` until the snapshot is on
   disk (Update-Before-Score).
"""
from __future__ import annotations

import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any

from rsi.core.common import digest, parse_object, read_json, write_json

MEMORY_BLOCK_OPEN = '<!-- BEGIN REASONINGBANK MEMORY (injected by rsi.frameworks.matts) -->'
MEMORY_BLOCK_CLOSE = '<!-- END REASONINGBANK MEMORY -->'

OUTCOME_TYPES = ('success', 'failure', 'contrast')
ITEM_FIELDS = ('id', 'title', 'description', 'content', 'outcome_type',
               'source_task_id', 'milestone_index', 'scope_key', 'keywords', 'created_ts')

MAX_TITLE_CHARS = 120
MAX_DESCRIPTION_CHARS = 420
MAX_CONTENT_CHARS = 1600
MAX_KEYWORDS = 8
MAX_EXISTING_MEMORY = 40

MATTS_DEFAULTS: dict[str, Any] = {
    'top_k': 3,
    'char_budget': 3000,
    'min_score': 0.05,
    'scope': 'chain',
    'max_items_per_task': 3,
    'timeout': 1800,
    'bm25_weight': 0.55,
    'keyword_weight': 0.25,
    'path_weight': 0.20,
    'max_evidence_chars': 9000,
    'max_prompt_chars': 60000,
    'dedupe_threshold': 0.85,
    'fallback_on_invalid_json': True,
}

EXTRACTION_INSTRUCTION = '''You are the ReasoningBank memory extractor running the MaTTS
parallel self-contrast stage for a repository-evolution agent.

Five independent solver rollouts attempted the SAME milestone. You receive, for each
rollout, only evidence that was visible inside the repository: the final git diff, the
observed local command and test outputs, and a compact list of its actions. You also
receive `proxy_verdicts`: a strict zero-ground-truth judge's verdict per rollout
(proxy_success, local_test_verified, confidence, reason) derived from exactly the same
visible evidence. No hidden evaluation test, official grade, or grader output exists in
this prompt, and you must not assume any.

Contrast the rollouts against each other and extract general, strategy-level memory
items that would help a solver on a DIFFERENT milestone of the same repository:
- a procedure that recurs in rollouts the proxy judge accepted is outcome_type
  "success";
- a visible mistake of a rejected rollout, rewritten as a counterfactual lesson
  ("doing X leaves Y broken; do Z instead"), is outcome_type "failure";
- a decision where two rollouts diverged and the visible evidence shows which side is
  right is outcome_type "contrast".

Hard rules:
- NEVER copy a literal patch, diff hunk, file body or the milestone's specific answer.
  The `content` field is reusable advice, not a report of what happened here.
- NEVER mention hidden tests, official grades, FAIL_TO_PASS/PASS_TO_PASS, graders,
  score files, or tools that the solver cannot run inside the repository.
- Phrase lessons imperatively and tie them to the code identifiers, file paths or APIs
  that make them applicable; list those triggers in `keywords`.
- `description` states when the item applies, in one or two sentences.
- Do not invent evidence. Reuse an item from `existing_memory` only by returning a
  genuinely distinct strategy; otherwise omit it. If the visible evidence supports no
  general lesson, return an empty `items` list.

Return ONLY JSON:
{"reason": "how the five trajectories were contrasted",
 "items": [{"title": "short imperative title", "description": "...", "content": "...",
            "outcome_type": "success|failure|contrast", "keywords": ["..."]}]}
'''

_STOPWORDS = {
    'the', 'and', 'for', 'with', 'from', 'this', 'that', 'into', 'under', 'over',
    'have', 'has', 'had', 'are', 'was', 'were', 'been', 'will', 'would', 'should',
    'could', 'can', 'may', 'might', 'must', 'not', 'only', 'also', 'when', 'where',
    'what', 'which', 'while', 'then', 'than', 'they', 'them', 'their', 'there',
    'here', 'some', 'more', 'most', 'other', 'such', 'same', 'each', 'both',
    'after', 'before', 'about', 'above', 'below', 'between', 'through', 'during',
    'without', 'within', 'using', 'used', 'uses', 'make', 'made', 'does', 'did',
    'done', 'file', 'files', 'code', 'line', 'lines',
    # EvoArena / SWE-Chain-Evo milestone prompt boilerplate
    'implement', 'project', 'evolution', 'milestone', 'coherent', 'step',
    'preserve', 'existing', 'public', 'behavior', 'except', 'intentionally',
    'changes', 'keep', 'implementation', 'focused', 'add', 'regression',
    'coverage', 'changed', 'goal', 'contract', 'clarification', 'this',
}

_GENERIC_PATH_SEGMENTS = {
    'src', 'lib', 'pkg', 'packages', 'test', 'tests', 'py', 'go', 'js', 'ts', 'md', 'docs',
}

_FILE_PATH_RE = re.compile(
    r'(?<![A-Za-z0-9_./-])'
    r'(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|pyi|go|js|ts|tsx|jsx|c|cc|cpp|h|hpp|rs|java|rb|sh|yaml|yml|toml|json|ini|cfg|sql|md|txt)'
    r'(?![A-Za-z0-9_./-])'
)
_BACKTICK_RE = re.compile(r'`([^`\n]{2,120})`')
_SYMBOL_RE = re.compile(
    r'\b(?:'
    r'[A-Z][a-zA-Z0-9]+(?:[A-Z][a-zA-Z0-9]*)+'
    r'|[A-Z][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*'
    r'|[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*'
    r'|[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+'
    r'|[a-zA-Z_][a-zA-Z0-9_]*\(\)'
    r')\b'
)
_WORD_RE = re.compile(r'[A-Za-z0-9_]{3,}')
_HEX16_RE = re.compile(r'^[0-9a-f]{16}$')

# Deterministic leakage guards applied to every extracted item.
_BANNED_ITEM_MARKERS = (
    'diff --git', '+++ b/', '@@ -', 'fail_to_pass', 'pass_to_pass', 'hidden test',
    'hidden-test', 'ground truth', 'ground-truth', 'grader', 'score.json',
    'evaluation_dataset',
)


def matts_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and return normalized ReasoningBank + MaTTS settings."""
    raw = config.get('matts')
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('matts configuration must be a mapping')
    unknown = raw.keys() - MATTS_DEFAULTS.keys()
    if unknown:
        raise ValueError('Unknown matts settings: ' + ', '.join(sorted(map(str, unknown))))
    merged = MATTS_DEFAULTS | raw
    for key in ('top_k', 'char_budget', 'timeout', 'max_evidence_chars', 'max_prompt_chars'):
        val = merged[key]
        if type(val) is not int or val <= 0:
            raise ValueError(f'matts.{key} must be a positive integer')
    if type(merged['max_items_per_task']) is not int or merged['max_items_per_task'] < 0:
        raise ValueError('matts.max_items_per_task must be a nonnegative integer')
    for key in ('min_score', 'dedupe_threshold'):
        val = merged[key]
        if type(val) not in (int, float) or not 0 <= val <= 1 or not math.isfinite(val):
            raise ValueError(f'matts.{key} must be a finite number between 0 and 1')
    for key in ('bm25_weight', 'keyword_weight', 'path_weight'):
        val = merged[key]
        if type(val) not in (int, float) or val < 0 or not math.isfinite(val):
            raise ValueError(f'matts.{key} must be a finite nonnegative number')
    if merged['bm25_weight'] + merged['keyword_weight'] + merged['path_weight'] <= 0:
        raise ValueError('matts retrieval weights must be positive')
    if merged['scope'] not in ('chain', 'global'):
        raise ValueError("matts.scope must be 'chain' or 'global'")
    if type(merged['fallback_on_invalid_json']) is not bool:
        raise ValueError('matts.fallback_on_invalid_json must be a boolean')
    return merged


def initialize(config: dict[str, Any]) -> None:
    matts_settings(config)


# ---------------------------------------------------------------------------
# Immutable versioned memory bank (crash-safe, atomic with checkpoint.json)
# ---------------------------------------------------------------------------

def _store_root(output: Path | str) -> Path:
    return Path(output) / 'matts'


def _versions_dir(output: Path | str) -> Path:
    return _store_root(output) / 'versions'


def _version_path(output: Path | str, version: str) -> Path:
    if not isinstance(version, str) or not _HEX16_RE.fullmatch(version):
        raise ValueError(f'Invalid ReasoningBank memory version identifier: {version!r}')
    return _versions_dir(output) / f'{version}.json'


def items_digest(items: list[dict[str, Any]]) -> str:
    return digest(items)


def materialize_matts(output: Path | str, items: list[dict[str, Any]]) -> str:
    """Persist an immutable snapshot of memory items and return its 16-hex hash."""
    if not isinstance(items, list):
        raise ValueError('ReasoningBank memory items must be a list')
    version = items_digest(items)
    path = _version_path(output, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema': 1, 'version': version, 'count': len(items), 'items': items}
    if path.is_file():
        existing = read_json(path)
        if existing.get('items') != items or items_digest(existing.get('items', [])) != version:
            raise ValueError(f'ReasoningBank memory snapshot hash mismatch for {version}')
        return version
    write_json(path, payload)
    return version


def load_matts_items(output: Path | str, version: str) -> list[dict[str, Any]]:
    """Read and verify an immutable ReasoningBank memory snapshot."""
    path = _version_path(output, version)
    if not path.is_file():
        raise ValueError(f'Missing ReasoningBank memory snapshot: {path}')
    payload = read_json(path)
    items = payload.get('items')
    if payload.get('schema') != 1 or not isinstance(items, list):
        raise ValueError(f'Invalid ReasoningBank memory snapshot format: {path}')
    if items_digest(items) != version or payload.get('version') != version:
        raise ValueError(f'ReasoningBank memory snapshot content hash mismatch: {path}')
    return items


def ensure_matts_store(output: Path | str, state: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Initialize an empty bank on a fresh run or verify the committed version on resume."""
    current = state.get('current_matts_version')
    if current is None:
        version = materialize_matts(output, [])
        next_state = {**state, 'current_matts_version': version}
        publish_matts(output, next_state)
        return next_state, version
    load_matts_items(output, current)
    return state, current


def publish_matts(output: Path | str, state: dict[str, Any]) -> None:
    """Rebuild the human-readable current.json and items.jsonl projections."""
    version = state.get('current_matts_version')
    if version is None:
        return
    items = load_matts_items(output, version)
    root = _store_root(output)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'current.json', {'schema': 1, 'version': version, 'count': len(items)})
    jsonl_path = root / 'items.jsonl'
    tmp = jsonl_path.with_suffix('.jsonl.tmp')
    tmp.write_text(
        ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items),
        encoding='utf-8',
        newline='\n',
    )
    tmp.replace(jsonl_path)


def verify_matts_chain(
    output: Path | str,
    tasks: list[dict[str, Any]],
    completed: list[dict[str, Any]],
    state: dict[str, Any],
) -> None:
    """Verify monotonic, hash-verified memory-bank transitions across checkpoint entries."""
    empty_version = items_digest([])
    version = empty_version
    if not completed:
        current = state.get('current_matts_version')
        if current is not None:
            if current != empty_version:
                raise ValueError('Empty ReasoningBank checkpoint must point to the empty snapshot')
            load_matts_items(output, current)
        return
    load_matts_items(output, version)
    for task, entry in zip(tasks, completed):
        update = entry['update']
        before = update.get('before_matts_version')
        after = update.get('after_matts_version')
        if before != version:
            raise ValueError(f"ReasoningBank memory version chain broken before task {task['id']}")
        before_items = load_matts_items(output, before)
        after_items = load_matts_items(output, after)
        if len(after_items) < len(before_items) or after_items[:len(before_items)] != before_items:
            raise ValueError(f"ReasoningBank memory bank must be append-only at task {task['id']}")
        if update.get('matts_added') != len(after_items) - len(before_items):
            raise ValueError(f"ReasoningBank added count mismatch at task {task['id']}")
        version = after
    if state.get('current_matts_version') != version:
        raise ValueError('Checkpoint ReasoningBank memory pointer mismatch')


# ---------------------------------------------------------------------------
# Scope, query construction and local retrieval
# ---------------------------------------------------------------------------

def _task_scope_key(task: dict[str, Any]) -> str:
    chain = task.get('chain')
    if isinstance(chain, dict) and chain.get('id'):
        return str(chain['id'])
    instance = task.get('instance')
    if isinstance(instance, dict) and instance.get('repo'):
        return str(instance['repo'])
    return 'default'


def _task_repo(task: dict[str, Any]) -> str:
    instance = task.get('instance')
    if isinstance(instance, dict) and instance.get('repo'):
        return str(instance['repo'])
    return ''


def _task_milestone_index(task: dict[str, Any]) -> int:
    chain = task.get('chain')
    if isinstance(chain, dict) and isinstance(chain.get('index'), int):
        return chain['index']
    return -1


def _normalize_repo_path(path: str) -> str:
    clean = str(path or '').strip().strip("`'\"(),:;")
    for prefix in ('a/', 'b/', './', '/testbed/', '/app/'):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    return clean.strip('/')


def _path_segments(paths: list[str] | set[str]) -> set[str]:
    segments: set[str] = set()
    for raw in paths:
        norm = _normalize_repo_path(raw).lower()
        if not norm:
            continue
        for part in re.split(r'[/._-]+', norm):
            if len(part) >= 2 and part not in _GENERIC_PATH_SEGMENTS:
                segments.add(part)
    return segments


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD_RE.findall((text or '').lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(raw)
        if '_' in raw:
            for sub in raw.split('_'):
                if len(sub) >= 3 and sub not in _STOPWORDS:
                    tokens.append(sub)
    return tokens


def extract_query(prompt: str) -> dict[str, Any]:
    """Build the retrieval query from the raw task statement only."""
    text = str(prompt or '')
    file_hints = sorted({_normalize_repo_path(m) for m in _FILE_PATH_RE.findall(text) if _normalize_repo_path(m)})

    symbols: set[str] = set()
    for span in _BACKTICK_RE.findall(text):
        cleaned = span.strip().rstrip('()')
        if not cleaned:
            continue
        if '/' in cleaned and '.' in cleaned.rsplit('/', 1)[-1]:
            norm = _normalize_repo_path(cleaned)
            if norm and norm not in file_hints:
                file_hints.append(norm)
        elif ' ' not in cleaned:
            symbols.add(cleaned)
        else:
            for match in _SYMBOL_RE.findall(span):
                symbols.add(match.rstrip('()'))
    for match in _SYMBOL_RE.findall(text):
        symbols.add(match.rstrip('()'))

    file_hints = sorted(set(file_hints))
    symbols = sorted(s for s in symbols if len(s) >= 2)
    symbol_tokens: set[str] = set()
    for sym in symbols:
        lower = sym.lower()
        symbol_tokens.add(lower)
        for part in re.split(r'[._]+', lower):
            if len(part) >= 2 and part not in _STOPWORDS:
                symbol_tokens.add(part)

    path_segments = _path_segments(file_hints)
    for sym in symbols:
        if '.' in sym:
            for part in sym.lower().split('.'):
                if len(part) >= 2 and part not in _GENERIC_PATH_SEGMENTS and part not in _STOPWORDS:
                    path_segments.add(part)

    terms = sorted(set(_tokenize(text)))
    return {
        'file_hints': file_hints,
        'path_segments': sorted(path_segments),
        'symbols': symbols,
        'symbol_tokens': sorted(symbol_tokens),
        'terms': terms,
    }


def _item_text(item: dict[str, Any]) -> str:
    return '\n'.join([
        str(item.get('title') or ''),
        str(item.get('description') or ''),
        str(item.get('content') or ''),
        ' '.join(str(k) for k in (item.get('keywords') or [])),
    ])


def _item_keyword_tokens(item: dict[str, Any]) -> set[str]:
    tokens: set[str] = set()
    for raw in item.get('keywords') or []:
        low = str(raw or '').strip().lower()
        if not low:
            continue
        tokens.add(low)
        for part in re.split(r'[^a-z0-9]+', low):
            if len(part) >= 2:
                tokens.add(part)
    return tokens


def _item_path_segments(item: dict[str, Any]) -> set[str]:
    paths: list[str] = [str(k) for k in (item.get('keywords') or []) if '/' in str(k)]
    if not paths:
        paths = _FILE_PATH_RE.findall(
            f"{item.get('title') or ''} {item.get('description') or ''} {item.get('content') or ''}"
        )
    return _path_segments(paths)


def retrieve_items(
    query: dict[str, Any],
    items: list[dict[str, Any]],
    settings: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank memory items with BM25 text similarity plus identifier/path key coverage.

    The three normalized components are combined as
    ``(w_bm25 * s_text + w_kw * s_keyword + w_path * s_path) / sum(weights)`` so the
    final score stays in ``[0, 1]`` and ``min_score`` is directly meaningful.
    """
    if not items:
        return [], []

    doc_tokens = [_tokenize(_item_text(item)) for item in items]
    doc_keywords = [_item_keyword_tokens(item) for item in items]
    doc_paths = [_item_path_segments(item) for item in items]

    df: dict[str, int] = {}
    for tokens in doc_tokens:
        for token in set(tokens):
            df[token] = df.get(token, 0) + 1

    n_docs = len(items)
    avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)

    q_terms = list(query.get('terms') or [])
    q_symbol_tokens = set(query.get('symbol_tokens') or [])
    q_vocabulary = set(q_terms) | q_symbol_tokens
    q_path_segments = set(query.get('path_segments') or [])

    w_bm25 = float(settings['bm25_weight'])
    w_kw = float(settings['keyword_weight'])
    w_path = float(settings['path_weight'])
    weight_sum = w_bm25 + w_kw + w_path
    min_score = float(settings['min_score'])
    top_k = int(settings['top_k'])

    k1, b = 1.2, 0.75
    scored: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        tokens = doc_tokens[idx]
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        dl = len(tokens)

        bm25_raw = 0.0
        max_bm25 = 0.0
        for term in q_terms:
            idf = math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            boost = 2.0 if term in q_symbol_tokens else 1.0
            max_bm25 += boost * idf * (k1 + 1.0)
            freq = counts.get(term, 0)
            if freq > 0:
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                bm25_raw += boost * idf * (freq * (k1 + 1.0) / denom)
        s_text = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0

        keywords = doc_keywords[idx]
        s_keyword = (len(q_vocabulary & keywords) / len(keywords)) if keywords else 0.0

        paths = doc_paths[idx]
        s_path = (len((q_path_segments | q_symbol_tokens) & paths) / len(paths)) if paths else 0.0

        total = (w_bm25 * s_text + w_kw * min(1.0, s_keyword) + w_path * min(1.0, s_path)) / weight_sum
        scored.append({
            'item': item,
            'item_id': item.get('id'),
            'title': item.get('title'),
            'outcome_type': item.get('outcome_type'),
            'score': round(total, 6),
            's_text': round(s_text, 6),
            's_keyword': round(s_keyword, 6),
            's_path': round(s_path, 6),
            'milestone_index': int(item.get('milestone_index', -1)),
            'created_ts': float(item.get('created_ts', 0.0)),
        })

    scored.sort(key=lambda entry: (entry['score'], entry['milestone_index'], entry['created_ts']), reverse=True)
    selected = [entry['item'] for entry in scored if entry['score'] >= min_score][:top_k]
    diagnostics = [{k: v for k, v in entry.items() if k != 'item'} for entry in scored]
    return selected, diagnostics


# ---------------------------------------------------------------------------
# Rendering the injected ReasoningBank Memory block
# ---------------------------------------------------------------------------

def _trim_lines(text: str, limit: int) -> str:
    text = (text or '').strip()
    if limit <= 0 or not text:
        return ''
    if len(text) <= limit:
        return text
    if limit <= 20:
        return text[:limit].rstrip()
    clipped = text[: limit - 16].rsplit('\n', 1)[0].rstrip()
    if not clipped:
        clipped = text[: limit - 16].rstrip()
    return clipped + '\n... [truncated]'


def _render_single_item(item: dict[str, Any], rank: int, remaining_budget: int) -> str:
    title = str(item.get('title') or 'memory').strip()
    outcome = str(item.get('outcome_type') or 'contrast')
    description = ' '.join(str(item.get('description') or '').split()).strip()
    content_lines = [
        '  ' + line.strip()
        for line in str(item.get('content') or '').splitlines()
        if line.strip()
    ]
    keywords = [str(k).strip() for k in (item.get('keywords') or []) if str(k).strip()]

    lines = [f'### [{rank}] {title} ({outcome})']
    if description:
        lines.append(f'- When it applies: {description[:360]}')
    if content_lines:
        lines.append('- Strategy:')
        lines.extend(content_lines)
    if keywords:
        lines.append('- Keywords: ' + ', '.join(keywords[:8]))
    block = '\n'.join(lines)
    if len(block) <= remaining_budget:
        return block
    if rank == 1 and remaining_budget >= 120:
        return _trim_lines(block, remaining_budget)
    return ''


def render_memory_block(items: list[dict[str, Any]], *, char_budget: int = 3000) -> tuple[str, list[str]]:
    """Render the retrieved items strictly within ``char_budget`` characters."""
    if not items:
        return '', []
    header = (
        '## ReasoningBank Memory (retrieved strategies from earlier milestones)\n'
        'The task specification below remains authoritative. These are general, '
        'strategy-level lessons distilled from earlier milestones in this repository; '
        'apply one when its applicability condition matches the current task, otherwise '
        'ignore it.'
    )
    wrapper_overhead = len(MEMORY_BLOCK_OPEN) + len(MEMORY_BLOCK_CLOSE) + 2
    inner_budget = max(0, char_budget - wrapper_overhead)
    if inner_budget <= len(header) + 40:
        return '', []

    parts = [header]
    used = len(header)
    included: list[str] = []
    for index, item in enumerate(items, start=1):
        separator = 2
        remaining = inner_budget - used - separator
        if remaining < 120:
            break
        block = _render_single_item(item, index, remaining)
        if not block:
            break
        parts.append(block)
        used += separator + len(block)
        included.append(str(item.get('id') or ''))

    if not included:
        return '', []
    inner = '\n\n'.join(parts)
    rendered = f'{MEMORY_BLOCK_OPEN}\n{inner}\n{MEMORY_BLOCK_CLOSE}'
    if len(rendered) > char_budget:
        inner = _trim_lines(inner, inner_budget)
        rendered = f'{MEMORY_BLOCK_OPEN}\n{inner}\n{MEMORY_BLOCK_CLOSE}'
    return rendered, included


def scope_items(items: list[dict[str, Any]], scope: str, scope_key: str) -> list[dict[str, Any]]:
    if scope == 'chain':
        return [item for item in items if item.get('scope_key') == scope_key]
    return list(items)


def prepare_task(task: dict[str, Any], skill: Path, config: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Before milestone x_t: retrieve Top-K memory items and prepend them."""
    _ = skill
    settings = matts_settings(config)
    original_prompt = task['prompt']
    run_dir = config.get('_matts_run_dir')
    version = config.get('_matts_version')
    scope_key = _task_scope_key(task)
    root = Path(folder) / 'matts'
    root.mkdir(parents=True, exist_ok=True)

    prior_items: list[dict[str, Any]] = []
    if run_dir and version:
        prior_items = scope_items(load_matts_items(run_dir, version), settings['scope'], scope_key)

    query = extract_query(original_prompt)
    selected, diagnostics = retrieve_items(query, prior_items, settings)
    rendered, included_ids = render_memory_block(selected, char_budget=settings['char_budget'])

    injected = bool(rendered)
    write_json(root / 'retrieval.json', {
        'task_id': task['id'],
        'scope': settings['scope'],
        'scope_key': scope_key,
        'matts_version': version,
        'top_k': settings['top_k'],
        'candidate_count': len(prior_items),
        'query': query,
        'ranked_candidates': diagnostics[:20],
        'selected_item_ids': [str(item.get('id') or '') for item in selected],
        'rendered_item_ids': included_ids,
        'injected': injected,
        'rendered_chars': len(rendered),
        'char_budget': settings['char_budget'],
        'rendered_memory': rendered,
    })

    prepared = dict(task)
    prepared['_matts_original_prompt'] = original_prompt
    if injected:
        prepared['prompt'] = f'{rendered}\n\n{original_prompt}'
    return prepared


# ---------------------------------------------------------------------------
# MaTTS parallel self-contrast extraction (unsupervised, zero ground truth)
# ---------------------------------------------------------------------------

def _clean_line(value: Any, limit: int) -> str:
    return ' '.join(str(value or '').split()).strip()[:limit].rstrip()


def _clean_block(value: Any, limit: int) -> str:
    lines = [line.rstrip() for line in str(value or '').splitlines()]
    text = '\n'.join(lines).strip()
    while '\n\n\n' in text:
        text = text.replace('\n\n\n', '\n\n')
    return text[:limit].rstrip()


def _normalize_keywords(value: Any) -> list[str]:
    if isinstance(value, str):
        raw = [part for part in re.split(r'[,;]', value)]
    elif isinstance(value, list):
        raw = [str(part) for part in value]
    else:
        raw = []
    keywords: list[str] = []
    seen: set[str] = set()
    for part in raw:
        clean = ' '.join(part.split()).strip().strip('.,;')
        if not clean or len(clean) > 80:
            continue
        low = clean.lower()
        if low in seen:
            continue
        seen.add(low)
        keywords.append(clean)
        if len(keywords) >= MAX_KEYWORDS:
            break
    return keywords


def _leaks(item: dict[str, Any]) -> str | None:
    blob = ' '.join([
        str(item.get('title') or ''),
        str(item.get('description') or ''),
        str(item.get('content') or ''),
        ' '.join(str(k) for k in (item.get('keywords') or [])),
    ]).lower()
    for marker in _BANNED_ITEM_MARKERS:
        if marker in blob:
            return marker
    return None


def validate_extraction_reply(
    answer: Any,
    *,
    task: dict[str, Any],
    scope_key: str,
    max_items: int,
    created_ts: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Validate and normalize an extractor reply; never accept a literal patch."""
    if not isinstance(answer, dict) or not isinstance(answer.get('items'), list):
        raise ValueError('ReasoningBank extraction reply must contain an items list')
    reason = _clean_line(answer.get('reason'), 600)
    raw_items = answer['items']
    accepted: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    truncated = max(0, len(raw_items) - max_items)
    for raw in raw_items:
        if len(accepted) >= max_items:
            break
        if not isinstance(raw, dict):
            dropped.append({'reason': 'not_an_object', 'title': None})
            continue
        title = _clean_line(raw.get('title'), MAX_TITLE_CHARS)
        description = _clean_line(raw.get('description'), MAX_DESCRIPTION_CHARS)
        content = _clean_block(raw.get('content'), MAX_CONTENT_CHARS)
        outcome = str(raw.get('outcome_type') or '').strip().lower()
        keywords = _normalize_keywords(raw.get('keywords'))
        if not title or not description or not content:
            dropped.append({'reason': 'empty_fields', 'title': title or None})
            continue
        if outcome not in OUTCOME_TYPES:
            dropped.append({'reason': f'invalid_outcome_type:{outcome or "missing"}', 'title': title})
            continue
        candidate = {
            'id': f"mem-{uuid.uuid4().hex[:12]}",
            'title': title,
            'description': description,
            'content': content,
            'outcome_type': outcome,
            'source_task_id': str(task['id']),
            'milestone_index': _task_milestone_index(task),
            'scope_key': scope_key,
            'keywords': keywords,
            'created_ts': created_ts,
        }
        leak = _leaks(candidate)
        if leak:
            dropped.append({'reason': f'banned_marker:{leak}', 'title': title})
            continue
        accepted.append(candidate)
    if truncated:
        dropped.append({'reason': 'over_max_items', 'count': truncated})
    return accepted, dropped, reason


def _dedupe_key(item: dict[str, Any]) -> str:
    return ' '.join(_tokenize(
        f"{item.get('title') or ''} {item.get('description') or ''} {item.get('content') or ''}"
    ))


def _similarity(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def merge_memory_items(
    existing: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Append-only de-duplication: a near-duplicate lesson never creates a second copy."""
    accepted: list[dict[str, Any]] = []
    merged: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = list(existing)
    keys: list[str] = [_dedupe_key(item) for item in items]
    for candidate in candidates:
        key = _dedupe_key(candidate)
        best_score, best_item = 0.0, None
        for index, item in enumerate(items):
            score = _similarity(key, keys[index])
            if score > best_score:
                best_score, best_item = score, item
        if best_item is not None and (
            best_score >= threshold
            or str(best_item.get('title') or '').strip().lower() == candidate['title'].strip().lower()
        ):
            merged.append({
                'candidate_id': candidate['id'],
                'title': candidate['title'],
                'existing_id': best_item.get('id'),
                'similarity': round(best_score, 6),
            })
            continue
        accepted.append(candidate)
        items.append(candidate)
        keys.append(key)
    return accepted, merged


def _visible_evidence(results: list[dict[str, Any]], settings: dict[str, Any]) -> list[dict[str, Any]]:
    from rsi.skills.proxy_judge import extract_visible_route_evidence

    evidence: list[dict[str, Any]] = []
    for result in sorted(results, key=lambda item: int(item['rollout'])):
        raw = extract_visible_route_evidence(result, max_chars=int(settings['max_evidence_chars']))
        evidence.append({
            'rollout': raw['rollout'],
            'status': raw['status'],
            'patch_nonempty': raw['patch_nonempty'],
            'patch_chars': raw['patch_chars'],
            'artifact_sha256': raw['artifact_sha256'],
            'patch_excerpt': raw['patch_excerpt'],
            'total_commands': raw['total_commands'],
            'selected_observations': raw['selected_observations'],
        })
    return evidence


def _payload_size(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def _fit_payload(payload: dict[str, Any], limit: int) -> dict[str, Any]:
    """Bound the extraction request size deterministically, dropping evidence last."""
    trimmed = 0
    guard = 0
    while _payload_size(payload) > limit and guard < 400:
        guard += 1
        routes = [route for route in payload['rollouts'] if route.get('selected_observations')]
        if not routes:
            break
        target = max(routes, key=lambda route: len(json.dumps(route['selected_observations'], ensure_ascii=False)))
        target['selected_observations'].pop(0)
        trimmed += 1
    halvings = 0
    while _payload_size(payload) > limit and halvings < 5:
        halvings += 1
        for route in payload['rollouts']:
            route['patch_excerpt'] = route['patch_excerpt'][: max(400, len(route['patch_excerpt']) // 2)]
        payload['existing_memory'] = payload['existing_memory'][: max(0, len(payload['existing_memory']) // 2)]
    if _payload_size(payload) > limit:
        payload['task'] = payload['task'][: max(2000, limit // 4)]
    payload['evidence_trimmed_observations'] = trimmed
    return payload


def _compact_existing(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'id': item.get('id'),
            'title': item.get('title'),
            'description': str(item.get('description') or '')[:240],
            'outcome_type': item.get('outcome_type'),
            'keywords': list(item.get('keywords') or [])[:6],
        }
        for item in items[-MAX_EXISTING_MEMORY:]
    ]


def evolve_skill(
    task: dict[str, Any],
    results: list[dict[str, Any]],
    skill: Path,
    config: dict[str, Any],
    model_factory: Any,
    *,
    folder: Path,
    supervision: Any = None,
    prepared_evidence: Any = None,
) -> dict[str, Any]:
    """After milestone x_t: MaTTS self-contrast extraction and append-only bank update."""
    _ = (skill, prepared_evidence)
    settings = matts_settings(config)
    root = Path(folder) / 'matts'
    root.mkdir(parents=True, exist_ok=True)
    run_dir = config.get('_matts_run_dir')
    before_version = config.get('_matts_version')
    if not run_dir or not before_version:
        raise ValueError('ReasoningBank requires initialized run store metadata')
    if supervision is None:
        raise ValueError('ReasoningBank + MaTTS extraction requires zero-ground-truth proxy supervision')
    if supervision.get('source') != 'llm_proxy_judge' or supervision.get('ground_truth_used') is not False:
        raise ValueError('ReasoningBank + MaTTS extraction must never receive formal grades')

    rollouts = {int(result['rollout']) for result in results}
    verdicts = supervision.get('routes') or []
    if supervision.get('task_id') != task['id'] or {int(v['rollout']) for v in verdicts} != rollouts:
        raise ValueError('Proxy supervision does not cover every MaTTS rollout')

    scope_key = _task_scope_key(task)
    before_items = load_matts_items(run_dir, before_version)
    scoped_items = scope_items(before_items, settings['scope'], scope_key)
    original_prompt = str(task.get('_matts_original_prompt') or task.get('prompt') or '')
    max_items = int(settings['max_items_per_task'])
    started = time.monotonic()

    verdict_payload = [
        {
            'rollout': int(verdict['rollout']),
            'proxy_success': bool(verdict.get('success')),
            'local_test_verified': bool(verdict.get('local_test_verified')),
            'confidence': verdict.get('confidence'),
            'reason': str((verdict.get('grade') or {}).get('reason') or '')[:600],
        }
        for verdict in sorted(verdicts, key=lambda item: int(item['rollout']))
    ]
    payload = {
        'task_id': task['id'],
        'task': original_prompt,
        'repo': _task_repo(task),
        'milestone_index': _task_milestone_index(task),
        'max_items': max_items,
        'rollouts': _visible_evidence(results, settings),
        'proxy_verdicts': verdict_payload,
        'existing_memory': _compact_existing(scoped_items),
    }
    payload = _fit_payload(payload, int(settings['max_prompt_chars']))

    accepted: list[dict[str, Any]] = []
    deduped: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    reason = ''
    status = 'no_items'
    modes: list[str] = []
    after_version = before_version
    client = None
    usage: dict[str, Any] = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}

    try:
        if max_items <= 0:
            status = 'disabled'
        else:
            # Appendix: memory extraction temperature = 0.0, JSON mode.
            client = model_factory(config['skill_editor_model'] | {
                'temperature': 0.0,
                'response_format': {'type': 'json_object'},
            })
            client.deadline = started + settings['timeout']
            answer: Any = None
            try:
                answer = _query_extraction_json(client, payload, root)
                accepted, dropped, reason = validate_extraction_reply(
                    answer,
                    task=task,
                    scope_key=scope_key,
                    max_items=max_items,
                    created_ts=time.time(),
                )
                modes.append('llm')
            except ValueError:
                response_path = root / 'extract.response.json'
                if not response_path.exists():
                    raise  # Transport/API failure keeps the task uncommitted for resume.
                if not settings['fallback_on_invalid_json']:
                    raise
                accepted, dropped, reason = [], [], 'invalid extraction response'
                modes.append('invalid_response')
                status = 'invalid_response'
                write_json(root / 'extract.invalid.json', {
                    'error': 'extractor returned an invalid ReasoningBank items object',
                    'response': read_json(response_path).get('content'),
                })
            if accepted:
                accepted, deduped = merge_memory_items(
                    scoped_items, accepted, threshold=float(settings['dedupe_threshold']),
                )
            if accepted:
                after_version = materialize_matts(run_dir, [*before_items, *accepted])
                status = 'completed'
            elif deduped:
                status = 'deduped'
            elif status != 'invalid_response':
                status = 'no_items'
    finally:
        usage = client.stats() if client is not None else usage
        write_json(root / 'usage.json', {'total': usage})
        after_items = load_matts_items(run_dir, after_version) if after_version else before_items
        outcome_counts: dict[str, int] = {}
        for item in after_items:
            key = str(item.get('outcome_type') or 'unknown')
            outcome_counts[key] = outcome_counts.get(key, 0) + 1
        write_json(root / 'items.json', {
            'task_id': task['id'],
            'scope': settings['scope'],
            'scope_key': scope_key,
            'status': status,
            'supervision_used': False,
            'ground_truth_used': False,
            'requested_items': max_items,
            'before_version': before_version,
            'after_version': after_version,
            'items': accepted,
            'deduped': deduped,
            'dropped': dropped,
            'reason': reason,
            'total_items': len(after_items),
            'outcome_counts': outcome_counts,
            'extractor_modes': modes,
            'seconds': time.monotonic() - started,
        })
        write_json(root / 'summary.json', {
            'method': 'matts',
            'status': status,
            'supervision_used': False,
            'ground_truth_used': False,
            'before_matts_version': before_version,
            'after_matts_version': after_version,
            'added_items': len(accepted),
            'deduped_items': len(deduped),
            'dropped_items': len(dropped),
            'total_items': len(after_items),
            'outcome_counts': outcome_counts,
            'extractor_modes': modes,
            'seconds': time.monotonic() - started,
            'usage': usage,
        })

    proposal = {
        'changes': {},
        'reason': (
            f"Appended {len(accepted)} ReasoningBank memory item(s) from MaTTS parallel "
            f"self-contrast for {task['id']}." if accepted else
            f"No new ReasoningBank memory item for {task['id']} ({status})."
        ),
        'evidence_rollouts': sorted(rollouts),
        'method': 'matts',
        'validation_scope': 'zero_gt_proxy_self_evolution',
        'effectiveness_evaluated': False,
        'matts_before_version': before_version,
        'matts_after_version': after_version,
        'matts_added': len(accepted),
        'matts_deduped': len(deduped),
        'matts_total': len(before_items) + len(accepted),
        'matts_supervision_used': False,
        'matts_ground_truth_used': False,
    }
    write_json(Path(folder) / 'proposal.json', proposal)
    return proposal


def _query_extraction_json(client: Any, payload: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Send the self-contrast request and archive request/response for auditing."""
    from rsi.core.model import object_messages

    messages = object_messages(EXTRACTION_INSTRUCTION, payload)
    write_json(folder / 'extract.request.json', {'messages': messages})
    previous_log = getattr(client, 'stream_log', None)
    client.stream_log = folder / 'extract.stream.jsonl'
    try:
        response = client.query(messages)
        write_json(folder / 'extract.response.json', response)
        return parse_object(response['content'])
    except Exception as exc:
        write_json(folder / 'extract.error.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        client.stream_log = previous_log
