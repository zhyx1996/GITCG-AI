"""Post-game export. No references to agents or decision rows."""
import json
from google.protobuf.json_format import MessageToDict


class Recorder:
    def __init__(self):
        self.streams = [[], []]
        self.marks = []
        self.rerolls = [[], []]

    def capture(self, seat, notification):
        initial = not self.streams[seat] and not notification.mutation
        if not notification.mutation and not initial:
            return
        msg = MessageToDict(notification, always_print_fields_with_no_presence=True,
                            use_integers_for_enums=True)
        changes = [m for m in msg['mutation'] if 'handleEvent' not in m]
        if not changes and not initial:
            return
        state = msg['state']
        for p in state['player']:
            p['pileCard'] = [dict(id=c['id'], definitionId=0, definitionCost=[],
                tags=0, attachment=[], type=0, descriptionDictionary={}) for c in p['pileCard']]
        if seat:
            state['player'][0] = {}
        self.streams[seat].append((state, changes))

    def mark(self):
        self.marks.append(len(self.streams[0]))

    def export(self, folder, names, frames):
        events = []
        dice = [iter(rolls) for rolls in self.rerolls]
        for (a, left), (b, right) in zip(*self.streams, strict=True):
            if any(a.get(k)!=b.get(k) for k in ('roundNumber','phase','currentTurn')):
                raise ValueError('spectator timeline mismatch')
            p, q = a['player'][1], b['player'][1]
            if [c['id'] for c in p['handCard']] != [c['id'] for c in q['handCard']]:
                raise ValueError('spectator hand mismatch')
            a['player'][1] = q
            mutations = []
            for x, y in zip(left, right, strict=True):
                if x.keys()!=y.keys():
                    raise ValueError('spectator mutation mismatch')
                kind, = x
                value = x[kind]
                if value.get('who')==1 or (kind=='moveEntity' and value.get('fromWho')==1):
                    value = y[kind]
                if kind == 'rerollDone':
                    selected = next(dice[value['who']], None)
                    if selected is not None and len(selected) == value['count']:
                        value['selectedDice'] = selected
                mutations.append({'mutation':{'$case':kind, 'value':value}})
            events.append(dict(state=a, mutation=mutations))
        self.mark()
        chapters = [dict(end=end, **f['caption']) for end,f in zip(self.marks,frames,strict=True)]
        data = dict(agents=names, chapters=chapters, events=events)
        (folder/'spectator-private.json').write_text(json.dumps(data,ensure_ascii=False,
            separators=(',',':')),encoding='utf8')

def spectator_timeline(data):
    """Interleave phase boundaries with existing pre-action bookmarks."""
    from agents.adapters import desc
    events = data['events']
    chapters = {c['end']: c for c in data['chapters']}
    stages = {}
    pending = {}
    labels = {'switchHandsDone':'更换手牌', 'chooseActiveDone':'选择出战角色',
              'rerollDone':'重投'}
    if not events[0]['mutation'] and not any(p['handCard'] for p in events[0]['state']['player']):
        stages[1] = dict(end=1, round=0, label='分发起始手牌')
    for index,event in enumerate(events):
        state = event['state']
        number = state['roundNumber']
        for item in event['mutation']:
            m = item['mutation']
            kind, v = m['$case'], m['value']
            if kind == 'stepRound':
                stages[index+1] = dict(end=index+1, round=number, label='投掷元素骰')
            if kind == 'changePhase' and v.get('newPhase') == 3 and index and events[index-1]['state']['phase']==2:
                stages[index] = dict(end=index, round=number, label='投掷结束')
            if kind not in labels or not index:
                continue
            if kind == 'chooseActiveDone':
                choice = desc(v['characterDefinitionId']).split()[0]
            elif kind == 'switchHandsDone':
                choice = str(v['count'])+' 张' if v['count'] else '全部保留'
            else:
                dice = v.get('selectedDice', [])
                choice = ''.join('·冰水火雷风岩草万'[d] for d in dice)
                choice = choice or (str(v['count'])+' 枚' if v['count'] else '全部保留')
            # Simultaneous responses share one stop. Never pair unrelated actions.
            key = (kind, number)
            previous, start = pending.get(key, (-2, index))
            if previous < index-1 or v['who'] in stages.get(start,{}).get('choices',{}):
                start = index
            pending[key] = (index, start)
            stage = stages.setdefault(start,dict(end=start, round=number, label=labels[kind]))
            stage.setdefault('choices',{})[v['who']] = choice
    for end,stage in stages.items():
        choices = stage.pop('choices',{})
        for seat in (1,0):
            if seat in choices:
                stage['label'] += ('　上方 ' if seat else '　下方 ')+choices[seat]
        chapters.setdefault(end,stage)
    return dict(data,chapters=[chapters[i] for i in sorted(chapters)])
