"""Live per-turn step/time budget reminder injected before each solver call."""
from __future__ import annotations


def reminder(used: int, limit: int, solver: int, repairs: int, seconds: float | None = None) -> str:
    left = limit - used
    assert used == solver + repairs and left > 0
    time_part = f' | time left: {max(0, int(seconds))}s' if seconds is not None else ''
    line = (
        f'[Live budget] {left}/{limit} calls remaining before this response | '
        f'used: {solver} solver + {repairs} format repairs{time_part}. This response costs one call.'
    )
    if left <= 5:
        note = 'Finish now. Avoid new changes and submit before the limit.'
    elif left <= 15:
        note = 'Focus only on blocking errors. Verify the final patch and reserve a call for submission.'
    elif left <= 30:
        note = 'Stop expanding scope. Run regression tests and the public check, fix failures and submit.'
    elif left <= 50:
        note = 'Finish core changes soon and reserve calls for regression checks and submission.'
    else:
        note = ''
    return line + (' ' + note if note else '')
