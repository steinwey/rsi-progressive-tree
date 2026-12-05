"""Program-owned mechanism blocks. Editors may not rewrite them; callers splice the original text back."""
from __future__ import annotations

import re

from rsi.skills.markdown_units import parse_experience_units

MARK_RE = re.compile(r'<!-- rsi-protected-mark:([A-Za-z0-9_-]+) -->')
SECTION = '## Common Fix Pitfalls'


def format_protected_item(bullet: str, mechanism_id: str) -> str:
    """One experience item: the verified bullet plus a marker that stays inside that list item."""
    slug = re.sub(r'[^A-Za-z0-9_-]+', '-', mechanism_id or '').strip('-') or 'block'
    return f'{bullet.strip()}\n  <!-- rsi-protected-mark:{slug} -->\n'


def insert_block(skill_md_text: str, block: str, *, section_heading: str = SECTION) -> str:
    """Insert `block` under `section_heading` without rewriting any existing text."""
    body = (block or '').strip('\n')
    if not body:
        return skill_md_text or ''
    if not body.endswith('\n'):
        body += '\n'
    old = skill_md_text or ''
    if body.strip() in old:
        return old if old.endswith('\n') or not old else old + '\n'
    if section_heading in old:
        lines = old.splitlines()
        out_lines: list[str] = []
        inserted = False
        in_section = False
        for line in lines:
            if not inserted and line.strip() == section_heading:
                in_section = True
                out_lines.append(line)
                continue
            if in_section and line.startswith('## ') and line.strip() != section_heading:
                _append_block(out_lines, body)
                inserted = True
                in_section = False
            out_lines.append(line)
        if not inserted:
            _append_block(out_lines, body)
        text = '\n'.join(out_lines).rstrip() + '\n'
        return text
    return old.rstrip() + f'\n\n{section_heading}\n\n{body}'


def _append_block(lines: list[str], body: str) -> None:
    if lines and lines[-1].strip() != '':
        lines.append('')
    lines.append(body.rstrip('\n'))


def protected_items(text: str) -> list[tuple[str, str]]:
    """Return `(mechanism_id, exact item text)` for every marked experience item."""
    found = []
    for unit in parse_experience_units(text or ''):
        match = MARK_RE.search(unit.text)
        if not match:
            continue
        block = unit.text if unit.text.endswith('\n') else unit.text + '\n'
        found.append((match.group(1), block))
    return found


def restore_protected_blocks(before: str, after: str) -> str:
    """Put each marked item from `before` back into `after` verbatim.

    A still-correct copy is left untouched. A copy that kept the marker but changed
    the wording is replaced in place. A deleted item is appended under the experience section.
    """
    wanted = protected_items(before)
    if not wanted:
        return after or ''
    out = after or ''
    for mech_id, block in wanted:
        if block.strip() in out:
            continue
        replaced = False
        for unit in parse_experience_units(out):
            match = MARK_RE.search(unit.text)
            if match and match.group(1) == mech_id:
                out = out[:unit.start] + block + out[unit.end:]
                replaced = True
                break
        if not replaced:
            out = insert_block(out, block)
    return out
