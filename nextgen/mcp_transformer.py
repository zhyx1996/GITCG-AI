"""Checked MCP trajectories for the first online update only."""
import json
import math
import zlib
from pathlib import Path
from bridge import require
from .catalog import RULES
from .offline import split
from .mcp_archive import visible_observation

ARCHIVES = tuple(Path('runs/training-material') / ('mcp-dsh-online02-' + suffix)
                 for suffix in ('6321-6360', '6361-6400'))


def load(sha, archives=ARCHIVES):
    seen, seeds, train, held = set(), set(), [], []
    for path in archives:
        entries = json.loads((path/'manifest.json').read_bytes())['games']
        expected = {g['game']: g for g in entries}
        require(len(expected) == len(entries), 'duplicate manifest')
        for g in json.loads(zlib.decompress((path/'transformer.json.z').read_bytes())):
            name, seat = g['game'], g['seat']
            require(name not in seen and g['seed'] not in seeds, 'duplicate MCP game')
            seen.add(name)
            seeds.add(g['seed'])
            entry = expected.pop(name)
            require(all(g[k] == entry[k] for k in ('seed','winner','decks')), 'manifest mismatch')
            require(g['checkpoint_sha256'] == sha and g['rules'] == RULES, 'wrong behavior')
            require(seat in (0,1) and g['agents'][seat] == 'transformer' and
                    g['agents'][1-seat] == 'agent' and g['winner'] in (None,0,1), 'seat mismatch')
            outcome = .5 if g['winner'] is None else float(g['winner'] == seat)
            require(g['outcome'] == outcome and g['split'] == split(g['decks']), 'split or result mismatch')
            require(g['actions'] and len(g['actions']) == g['methods'][seat]['full-policy'], 'incomplete game')
            for r in g['actions']:
                visible_observation(r)
                require(r['phase'] == 'action' and r['outcome'] == outcome and
                        r['sampling_top_p'] == 1 and math.isfinite(r['old_logp']) and
                        r['old_logp'] <= 0 and len(r['legal_actions']) > 1 and
                        type(r['chosen']) is int and 0 <= r['chosen'] < len(r['legal_actions']), 'invalid decision')
            (train if g['split'] == 'train' else held).append(g)
        require(not expected, 'missing games')
    return train, held
