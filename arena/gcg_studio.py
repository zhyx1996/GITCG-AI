"""Render decoded player observations in arena.studio, without inventing a deck."""
import json
from pathlib import Path
from .gcg_service import Board

ELEMENTS = 'cryo hydro pyro electro anemo geo dendro omni'.split()
PHASES = dict(start='准备', select_card='换牌', draw='抽牌', dice='投骰', action='行动',
              die='角色倒下', choose_active='选择出战', fin='终局')


def player(rows, side):
    t = rows[0]['features']
    base = -10000 * (side + 1)

    def card(i, cid=0):
        return dict(id=base-i, definitionId=cid, definitionCost=[],
                    descriptionDictionary={}, tags=[], attachment=[])

    p = dict(character=[], support=[], summon=[], combatStatus=[], initiativeSkill=[],
             status=0, declaredEnd=False, legendUsed=False,
             pileCard=[card(100+i) for i in range(t['deck_count'])],
             handCard=[card(200+i) for i in range(t['hand_count'])],
             dice=[0]*t['dice_count'])
    if not side:
        faces = [i for i, name in enumerate(ELEMENTS, 1) for _ in range(t.get('dice_'+name, 0))]
        if len(faces) == len(p['dice']):
            p['dice'] = faces
    for j, row in enumerate(rows):
        f, k, cid = row['features'], row['kind'], row.get('card_id', 0)
        if k == 'character':
            uid = base-f['slot']
            aura = sum(i for i, name in enumerate(ELEMENTS, 1) if f.get('aura_'+name))
            if f.get('aura_cryo') and f.get('aura_dendro'):
                aura = 0x71
            p['character'].append(dict(id=uid, definitionId=cid, health=f['hp'],
                maxHealth=f['max_hp'], energy=f.get('energy', 0), maxEnergy=f['max_energy'],
                defeated=not f['alive'], entity=[], tags=0, aura=aura))
            if f.get('active'):
                p['activeCharacterId'] = uid
        elif k == 'hand_card' and not side:
            p['handCard'][f['slot']] = card(200+f['slot'], cid)
        elif k in ('support','summon','status') and cid:
            obj = card(300+j, cid)
            obj.update(tags=0, type=dict(support=5,summon=4,status=3)[k], hasUsagePerRound=False)
            p['combatStatus' if k == 'status' else k].append(obj)
    return p


def replay(lines):
    board = Board()
    frames = []
    for line in lines:
        out = board.feed(json.loads(line))
        if not out:
            continue
        v = out['visible']
        s = v['state']
        players = [player(v[key], i) for i,key in enumerate(('self','opponent'))]
        for i,p in enumerate(players):
            p['legendUsed'] = bool(board.card_ledger_snapshot()['legend'][i])
            seat = out['viewer'] if i == 0 else 3-out['viewer']
            ids = board.fields[seat]['character_zone']['card_list']
            for char, guid in zip(p['character'], ids):
                for child in board.attachments.get((seat,str(guid)), []):
                    cid = board.cards.get(child, {}).get('id',0)
                    if 312000 <= cid < 313000:
                        char['entity'].append(dict(id=-900000-child, definitionId=cid,
                            type=6, equipment=2, definitionCost=[], tags=0,
                            descriptionDictionary={}, attachment=[], hasUsagePerRound=False))
        players[1]['declaredEnd'] = bool(s.get('opp_ended_round'))
        label = PHASES.get(v['phase'], v['phase'])
        if out.get('winner'):
            label += ' · ' + ('胜利' if out['winner']==out['viewer'] else '失败')
        frames.append(dict(phase=3, roundNumber=s['round'], player=players,
            currentTurn=int(s.get('own_turn') is False),
            caption=dict(round=s['round'], seat=0, label=f"{label} · 记录 {out['seq']}")))
    return dict(agents=['我方','对方'],frames=frames)


if __name__ == '__main__':
    import sys
    source = Path(sys.argv[1])
    with source.open(encoding='utf8') as fp:
        data = replay(fp)
    Path(sys.argv[2]).write_text(json.dumps(data,ensure_ascii=False), encoding='utf8')
    print(len(data['frames']))
