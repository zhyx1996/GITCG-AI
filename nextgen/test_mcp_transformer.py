import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib

from .mcp_transformer import load, RULES, split


class ReplayTest(unittest.TestCase):
    def test_replay(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            decks = ['raiden','moonbloom']
            row = dict(entities=[], chosen=0, legal_actions=[{},{}], outcome=1,
                       phase='action', sampling_top_p=1., old_logp=-1.)
            g = dict(game='a', seed=42, seat=1, decks=decks, agents=['agent','transformer'],
                     winner=1, outcome=1, methods=[{}, {'full-policy':1}], actions=[row],
                     checkpoint_sha256='sha', rules=RULES, split=split(decks))
            (p/'manifest.json').write_text(json.dumps(dict(games=[g])))

            def save():
                (p/'transformer.json.z').write_bytes(zlib.compress(json.dumps([g]).encode()))

            save()
            self.assertEqual(load('sha',[p]), ([g], []))
            with self.assertRaises(ValueError):
                load('sha',[p,p])
            with self.assertRaises(ValueError):
                load('stale',[p])
            for key, value in [('sampling_top_p',.8), ('old_logp',float('nan')), ('chosen',2),
                               ('entities',[dict(side='opponent',kind='hand_card')])]:
                with self.subTest(key=key):
                    g['actions'] = [dict(row, **{key:value})]
                    save()
                    with self.assertRaises(ValueError):
                        load('sha',[p])
