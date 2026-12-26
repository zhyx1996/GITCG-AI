"""Compare observed payments against the preceding viewer quote, never infer legality."""
import json
from .gcg_service import Board


def audit(lines):
    board, before = Board(), None
    for line in lines:
        raw = json.loads(line)
        after = board.feed(raw)
        if not after:
            continue
        if before and 'duel' not in raw:
            quote = before['cost_revision'] or {}
            for pack in raw['msg_pack_list']:
                msgs = pack['messages']
                payments = [m for m in msgs if m['type']=='cost_dice'
                            and m['controller_id']==before['viewer']]
                for payment in payments:
                    matches = []
                    for group, key, event in [('skill_costs','skill_id','use_skill'),
                                              ('select_on_stage_cost_list','card_guid','select_on_stage'),
                                              ('play_card_cost_list','card_guid','remove_cards')]:
                        for item in quote.get(group, []):
                            if any(m['type']==event and (m.get(key)==item[key] if event!='remove_cards'
                                   else m.get('zone')==2 and item[key] in m.get('guids', []))
                                   for m in msgs):
                                matches.append(item)
                    item = matches[0] if len(matches)==1 else {}
                    costs = item.get('cost_list')
                    expected = None
                    if costs is not None and all(x['key'] in (1,3,10,*range(11,18),19,20) for x in costs):
                        expected = sum(x['value'] for x in costs if x['key'] not in (1,19,20))
                    yield dict(seq=after['seq'], before=before['seq'], quote=quote.get('seq'),
                               item=item, expected=expected, paid=len(payment['selected']))
        before = after


if __name__ == '__main__':
    import sys
    with open(sys.argv[1], encoding='utf8') as f:
        for row in audit(f):
            print(json.dumps(row))
