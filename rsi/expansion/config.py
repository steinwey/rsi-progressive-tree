"""Configuration schema and strict validation for opt-in Skill expansion."""
from __future__ import annotations

EXPANSION_MODES = ('off', 'mech_direct', 'ordinary_practice', 'mech_practice')
ASYMMETRIC_MODES = ('legacy', 'A', 'B')
DEFAULTS = {
    'mode': 'off',
    'asymmetric': 'legacy',
    'max_diverge_turns': 36,
    'allow_same_file': False,
    'max_retests': 1,
    'max_variants_per_task': 1,
}


def skill_refine_settings(raw: dict) -> dict:
    if not isinstance(raw, dict) or raw.keys() - {'enabled', 'use_tree_context', 'use_expansion_hint'}:
        raise ValueError('Invalid progressive_tree.self_refine configuration')
    result = {'enabled': False, 'use_tree_context': True} | raw
    if any(type(value) is not bool for value in result.values()):
        raise ValueError('progressive_tree.self_refine flags must be booleans')
    return result


def expansion_settings(config: dict | None) -> dict:
    """Validate optional `expansion` config block; defaults to `mode='off'`."""
    raw = (config or {}).get('expansion')
    if raw is None:
        return dict(DEFAULTS)
    if not isinstance(raw, dict):
        raise ValueError('expansion must be a mapping')
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError('Invalid expansion configuration keys: ' + ', '.join(sorted(map(str, unknown))))
    value = DEFAULTS | raw
    if value['mode'] is False:
        value['mode'] = 'off'
    if value['mode'] not in EXPANSION_MODES:
        raise ValueError('expansion.mode must be one of: ' + ', '.join(EXPANSION_MODES))
    if value['asymmetric'] not in ASYMMETRIC_MODES:
        raise ValueError('expansion.asymmetric must be one of: ' + ', '.join(ASYMMETRIC_MODES))
    if type(value['allow_same_file']) is not bool:
        raise ValueError('expansion.allow_same_file must be boolean')
    for key, lo, hi in (
        ('max_diverge_turns', 1, 64),
        ('max_retests', 0, 3),
        ('max_variants_per_task', 1, 4),
    ):
        if type(value[key]) is not int or not lo <= value[key] <= hi:
            raise ValueError(f'expansion.{key} must be an integer in [{lo}, {hi}]')
    return value
