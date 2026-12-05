"""Runtime idle-loop session. Off mode never constructs one."""
import hashlib
from pathlib import Path

from rsi.core.common import write_json
from rsi.skills.trace2skill.pathology import (
    HARD_STOP_FALLBACK, PathologyTracker, hard_stop_for, normalize_command, pathology_settings, repeat_continues)


REPEAT_NOTE = ('[monitor] This command has returned identical output {count} times with no edits in between. '
               'Consider a different action.')
SKIP_NOTE = ('rsi-guard: this command was not executed because it produced identical output '
             '{count} times with no intervening edit; nothing in the repository changed. '
             'Last output: {summary}')
STALL_NOTE = ('[monitor] More than half the step budget has been used without an edit. '
              'Consider starting the minimal implementation.')


def hud_line(step, step_limit, since_last_edit, edits, last_output, identical):
    """One machine-computed state line; no advice and no interpretation.

    The model cannot see how long it has been reading, how many times the same
    observation repeated, or how much budget is left. This line states those facts
    without naming a cause, so it stays correct for every idle-loop shape.
    """
    limit = step_limit if type(step_limit) is int and step_limit > 0 else '-'
    return (f'[HUD] step {step}/{limit} | since last edit: {since_last_edit} | edits: {edits} | '
            f'last output: {last_output} | same command+output in a row: {identical}')


def open_pathology(config, folder):
    settings = config.get('pathology') or {}
    if not isinstance(settings, dict) or settings.get('mode', 'off') == 'off':
        return None
    return PathologySession(config, folder)


class PathologySession:
    def __init__(self, config, folder):
        settings = pathology_settings(config.get('pathology'))
        if settings['mode'] == 'off':
            raise ValueError('off mode does not open a pathology session')
        self.mode = settings['mode']
        self.k1 = settings['k1']
        self.configured_hard_stop = settings['hard_stop']
        self.resolved_hard_stop = hard_stop_for(config['model']['name'], settings['hard_stop'])
        self.hard_stop = self.resolved_hard_stop if self.mode == 'enforce' else None
        if self.hard_stop is HARD_STOP_FALLBACK:
            self.hard_stop = None
        self.tracker = PathologyTracker(k1=self.k1, k2=3, k3=3, step_limit=config.get('step_limit'))
        self.folder = Path(folder)
        self.events = []
        self.last_output = {}
        self.stall_advised = False
        self.hud_every = settings['hud_every']
        self.step_limit = config.get('step_limit')
        self.resample_after_skip = settings['resample_after_skip']
        self.resample_k = settings['resample_k']
        self.resample_temperature = settings['resample_temperature']
        self.resample_pending = False
        self.resample_events = []

    def _hud(self, command):
        if not self.hud_every:
            return None
        step = len(self.tracker.steps)
        if step == 0 or step % self.hud_every:
            return None
        edits = sum(1 for item in self.tracker.steps if item['edit'])
        last_edit = max((index for index, item in enumerate(self.tracker.steps, 1) if item['edit']), default=0)
        since = step - last_edit if last_edit else step
        text = self.last_output.get(normalize_command(command)) or ''
        state = 'empty' if not text.strip() else f'{len(text)} chars'
        identical = len(self.tracker.chains.get(normalize_command(command)) or [])
        return hud_line(step, self.step_limit, since, edits, state, identical)

    def will_skip(self, command):
        if self.mode != 'enforce' or not self.hard_stop:
            return False
        chain = self.tracker.chains.get(normalize_command(command)) or []
        if not chain:
            return False
        step = {'step': len(self.tracker.steps) + 1, 'sha': chain[0]['sha']}
        return repeat_continues(chain, step, self.tracker.steps) and len(chain) + 1 >= self.hard_stop

    def commit_skip(self, command):
        normalized = normalize_command(command)
        chain = self.tracker.chains.get(normalized) or []
        summary = (self.last_output.get(normalized) or '').replace('\n', ' ')[:200]
        note = SKIP_NOTE.format(count=len(chain), summary=summary)
        events = self.tracker.observe(command, chain[0]['sha'] if chain else None, False, False)
        extra = self._record(events, skipped=True)
        text = note if not extra else note + '\n' + extra
        hud = self._hud(command)
        if self.resample_after_skip:
            self.resample_pending = True
        return text + '\n' + hud if hud else text

    def take_resample(self):
        """Consume a pending resample request: (k, temperature) or None."""
        if not self.resample_pending:
            return None
        self.resample_pending = False
        return self.resample_k, self.resample_temperature

    def recent_commands(self, limit=20):
        """Normalized commands already issued, newest last. Used by the novelty filter."""
        seen = [step['normalized'] for step in self.tracker.steps if step['normalized']]
        return seen[-limit:]

    def note_resample(self, chosen, discarded):
        self.resample_events.append({'step': len(self.tracker.steps), 'chosen': chosen[:200],
                                     'discarded': [item[:200] for item in discarded]})
        self.write()

    def after_output(self, command, output):
        text = output.get('output') or ''
        if isinstance(text, bytes):
            text = text.decode('utf-8', errors='replace')
        self.last_output[normalize_command(command)] = text
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        note = self._record(self.tracker.observe(command, digest, False, False), skipped=False)
        hud = self._hud(command)
        return '\n'.join(part for part in (note, hud) if part) or None

    def observe_unexecuted(self, *, truncated, parse_failed):
        self._record(self.tracker.observe(None, None, truncated, parse_failed), skipped=False)
        return None

    def _record(self, events, *, skipped):
        lines = []
        for event in events:
            action = 'none'
            if event['type'] == 'repeated_command' and skipped:
                action = 'skip'
            elif event['type'] == 'repeated_command' and self.mode in ('advise', 'enforce'):
                action = 'advise'
                lines.append(REPEAT_NOTE.format(count=event['count']))
            elif event['type'] == 'zero_edit_stall' and self.mode in ('advise', 'enforce') and not self.stall_advised:
                action = 'advise'
                self.stall_advised = True
                lines.append(STALL_NOTE)
            self.events.append({'type': event['type'], 'step': event['step'], 'count': event['count'], 'action': action})
        self.write()
        return '\n'.join(lines)

    def write(self):
        write_json(self.folder / 'pathology-live.json', {
            'mode': self.mode,
            'thresholds': {'k1': self.k1, 'k2': 3, 'k3': 3, 'hard_stop': self.resolved_hard_stop,
                           'resample_k': self.resample_k,
                           'resample_temperature': self.resample_temperature},
            'events': self.events,
            'resamples': self.resample_events})
