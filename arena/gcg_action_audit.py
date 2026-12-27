"""Compare normal viewer actions with predictions made before the action packet."""
import json
from .gcg_service import Board
from .gcg_candidates import Rules, model_row, FACES

VERBS = {5:'switch', 8:'use_skill', 9:'play_card', 10:'end_round', 11:'tune'}


def match_action(board, row, pack):
    verb = VERBS[pack['action_type']]
    side = board.fields[board.raw['viewer']]
    hand = side['hand_zone']['card_list']
    chars = side['character_zone']['card_list']
    expected = dict(verb=verb)
    paid = None
    face = None
    for m in pack['messages']:
        kind = m['type']
        if kind == 'cost_dice' and m.get('controller_id') == board.raw['viewer']:
            paid = len(m['selected'])
        if kind == 'remove_cards' and verb in ('play_card','tune') and m.get('zone') == 2 and 'source' not in expected:
            if len(m['guids']) == 1 and m['guids'][0] in hand:
                expected['source'] = 'self/hand_card/'+str(hand.index(m['guids'][0]))
        if kind == 'use_skill' and verb == 'use_skill':
            expected.setdefault('action_id','skill/'+str(m['skill_id']))
        if kind == 'select_on_stage' and verb == 'switch' and m['card_guid'] in chars:
            expected['target'] = 'self/character/'+str(chars.index(m['card_guid']))
        if kind == 'modify_add' and verb == 'play_card' and m['owner_card_guid'] in chars:
            expected['target'] = 'self/character/'+str(chars.index(m['owner_card_guid']))
        if kind == 'add_dice' and verb == 'tune':
            old, new = m.get('before_dice_map',{}), m.get('dice_map',{})
            if len(old) == len(new) == 1 and old.keys() == new.keys():
                a,b = next(iter(old.values())), next(iter(new.values()))
                if 1 <= a <= 8 and 1 <= b <= 8:
                    face, expected['element'] = FACES[a-1], FACES[b-1]
    required = {'switch':'target','play_card':'source','use_skill':'action_id','tune':'source'}
    identifiable = required.get(verb,'verb') in expected and (verb!='tune' or face is not None)
    hits = [a for a in row['legal_actions'] if identifiable
            and all(a.get(k)==v for k,v in expected.items())
            and (face is None or a['features'].get('payment_'+face))]
    return dict(index=row["legal_actions"].index(hits[0]) if len(hits)==1 else None, before=board.seq, expected=expected, identifiable=identifiable,
                matches=len(hits), paid=paid, payment_match=None if paid is None else
                any(a['features']['payment_count']==paid for a in hits))


def audit(lines):
    board, last = Board(), None
    with Rules() as rules:
        for line in lines:
            event = json.loads(line)
            if last and 'duel' not in event and event['server_seq'] > board.seq and last['phase']=='action':
                for pack in event['msg_pack_list']:
                    if (pack.get('controller_id') == board.raw['viewer']
                            and pack.get('action_type') in VERBS):
                        yield match_action(board,last,pack)
            state = board.feed(event)
            if state:
                last = model_row(board,state,rules)


if __name__ == '__main__':
    import sys
    for path in sys.argv[1:]:
        with open(path, encoding='utf8') as fp:
            for result in audit(fp):
                print(json.dumps(result))
