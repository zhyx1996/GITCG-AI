import unittest
from arena.visible_snapshot import snapshot


class Visibility(unittest.TestCase):
    def test_fields(self):
        row = dict(phase='action', entities=[dict(side=s, kind='team', features=dict(dice_count=5, dice_geo=3))
                                             for s in ('self', 'opponent')])
        row['global'] = dict(round=1)
        clean = snapshot(row)
        row['entities'].append(dict(kind='hand_card', side='opponent', card_id=555))
        row['entities'][1]['features']['dice_geo'] = 4
        row.update(outcome=1, preview_v1=[555], chosen=5)
        self.assertEqual(clean, snapshot(row))
        self.assertEqual(clean['opponent'][0]['features'], {'dice_count': 5})
        self.assertEqual(clean['self'][0]['features']['dice_geo'], 3)
        self.assertNotIn('opp_ended_round', clean['state'])
        with self.assertRaises(ValueError):
            snapshot(dict(row, player=[]))

    def test_nondecision_mode_is_opt_in(self):
        row = {'phase': 'start',
               'entities': [dict(side=s, kind='team', features={})
                            for s in ('self', 'opponent')],
               'global': dict(round=1)}
        with self.assertRaises(ValueError):
            snapshot(row)
        self.assertEqual(snapshot(row, allow_nondecision_phase=True)['phase'], 'start')
