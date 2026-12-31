"""Offline arena. All agents receive only the acting seat's encoded view."""
import argparse
import os

if __name__ == "__main__":
    os.environ.setdefault("GITCG_RULES", "v7.3.0")
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import json
import random
from uuid import uuid4

from gitcg import Game, GameStatus, CreateParam, ChooseActiveResponse, SwitchHandsResponse, RerollDiceResponse, low_level
from baseline.baseline import RULES, ENGINE, player_view
from bridge import entities_for
from teacher.collect import Seat, Run, arguments, rule
from teacher.client import Chat
from teacher.view import compact
from agents.adapters import DECKS, EXPERT_DECKS, SELECTABLE_DECKS, Script, board, desc, key, EL
from agents.bettergi_catalog import load_strategies
from agents.bettergi_runtime import BetterGIStrategyBot, CHARACTER_IDS, ALIASES
from agents.bench import Bench
from agents.openshen import OpenShen
from agents.inference import Inference, VERSION
from .pool import DeckPool
from .spectator import Recorder

KINDS=('rule','openshen','expert','dstcg','bench','llm','transformer','bettergi')

def public_state(pb):
    from google.protobuf.json_format import MessageToDict
    state=MessageToDict(pb,always_print_fields_with_no_presence=True,use_integers_for_enums=True)
    for side,player in enumerate(state['player']):
        for zone in ('handCard','pileCard'):
            player[zone]=[dict(id=-100000-side*1000-i-(100 if zone=='pileCard' else 0),
                definitionId=0,definitionCost=[],descriptionDictionary={},tags=[],attachment=[])
                for i in range(len(player[zone]))]
        player['dice']=[0]*len(player['dice'])
        player['initiativeSkill']=[]
    return state

class Player(Seat):
    def __init__(self, seat, errors, run, game_id, enabled, pending):
        super().__init__(seat, errors, run, game_id, enabled, pending)
        from nextgen.ledger import CardLedger
        self.ledger = CardLedger(run.starting_cards[seat])

    def on_notify(self, notification):
        super().on_notify(notification)
        try:
            self.ledger.notify(notification, self.seat)
            if self.run.boundaries is not None and self.latest.phase in (2,4) and (
                    self.latest.phase == 4 or not self.run.generic_payments):
                from nextgen.settlement import snapshot
                turn = self.latest.round_number
                key = (self.seat, turn, "before") if self.latest.phase == 4 else (self.seat, turn-1, "after")
                if key not in self.run.boundaries and (self.latest.phase == 4 or
                        (self.seat,turn-1,"before") in self.run.boundaries):
                    self.run.boundaries[key] = snapshot(self.latest,self.seat)
        except Exception as exc:
            self.errors.append(("card ledger", type(exc).__name__))
        if self.run.recorder is None:return
        try:
            self.run.recorder.capture(self.seat, notification)
        except Exception as exc:
            self.errors.append(('spectator', type(exc).__name__))

    def add_visible_fields(self,row,own):
        flags = {name: bool(self.latest.player[index].legend_used)
                 for name, index in (("self", self.seat), ("opponent", 1-self.seat))}
        row["card_ledger"] = self.ledger.snapshot(flags)
        row['own_modifiers']=[[dict(id=x['definition_id'],count=x.get('variable_value',1))
            for x in h.get('attachment',[])] for h in own.get('hand_card',[])]

    def on_action(self,req):
        try:
            if self.run.recorder is not None:
                self.run.recorder.mark()
                self.run.snapshots.append(public_state(self.run.viewer.latest))
            if self.run.boundaries is not None and not self.run.generic_payments:
                from nextgen.settlement import identities
                self.run.boundaries["refs",len(self.pending)] = identities(self.latest,self.seat)
            reply = self.act(req)
            self.ledger.after_choice(self.pending[-1], self.pending[-1]["chosen"])
            if getattr(self.run, "preview_labels", False) and not self.run.generic_payments:
                from nextgen.preview import extract
                row = self.pending[-1]
                row["preview_v1"] = extract(req, player_view(self.latest, self.seat), self.seat)
                if len(row["preview_v1"]) != len(row["legal_actions"]):
                    raise ValueError("preview candidate mismatch")
            return reply
        except Exception as exc:
            self.errors.append(str(exc)[:380])
            from gitcg import ActionResponse
            return ActionResponse()

    def on_choose_active(self,req):
        bot=self.run.bots[self.seat]
        if isinstance(bot,Inference) and bot.preparation_enabled:
            from .preparation import decide
            from gitcg.proto.state_pb2 import PHASE_TYPE_INIT_ACTIVES
            phase = "choose_active" if self.latest.phase == PHASE_TYPE_INIT_ACTIVES else "forced_switch"
            return ChooseActiveResponse(active_character_id=decide(self,bot,phase,req.candidate_ids))
        if isinstance(bot,OpenShen):
            return ChooseActiveResponse(active_character_id=bot.active(self.latest.player[self.seat],req.candidate_ids))
        if self.run.decks[self.seat]=='consecrated' and not self.past:
            c=self.latest.player[self.seat].character[1]
            if c.id in req.candidate_ids:return ChooseActiveResponse(active_character_id=c.id)
        if isinstance(bot,Bench):
            wanted=bot.opening['chooseActive'][0]['characterDefId']
            for c in self.latest.player[self.seat].character:
                if c.definition_id==wanted and c.id in req.candidate_ids:
                    return ChooseActiveResponse(active_character_id=c.id)
        return super().on_choose_active(req)

    def on_switch_hands(self,req):
        b=self.run.bots[self.seat]
        if isinstance(b,Inference) and b.preparation_enabled:
            from .preparation import decide
            return SwitchHandsResponse(removed_hand_ids=decide(self,b,"mulligan"))
        if isinstance(b,OpenShen):return SwitchHandsResponse(removed_hand_ids=b.redraw(self.latest.player[self.seat].hand_card))
        if self.run.names[self.seat]=='expert':
            hand=self.latest.player[self.seat].hand_card
            if len(hand)==5:
                try:
                    mask=b.query(dict(opening=[desc(c.definition_id).split()[0] for c in hand]))['replace']
                    return SwitchHandsResponse(removed_hand_ids=[c.id for c,m in zip(hand,mask,strict=True) if m])
                except Exception as ex:self.errors.append(str(ex))
        if not isinstance(b,Bench):return super().on_switch_hands(req)
        cards=self.latest.player[self.seat].hand_card
        toss={t['toss']['cardDefId'] for t in b.opening['mulligan'] if 'cardDefId' in t.get('toss',{}) and not t.get('when')}
        return SwitchHandsResponse(removed_hand_ids=[c.id for c in cards if c.definition_id in toss])

    def choice_bot(self):
        bot = self.run.bots[self.seat]
        if isinstance(bot, Inference) and (bot.preparation_enabled or self.run.interactive):
            return bot

    def on_select_card(self, req):
        from gitcg import SelectCardResponse
        from .preparation import decide
        bot = self.choice_bot()
        if bot is None:
            return super().on_select_card(req)
        return SelectCardResponse(selected_definition_id=decide(
            self, bot, "select_card", req.candidate_definition_ids))

    def on_select_option(self, req):
        from gitcg import SelectOptionResponse
        from .preparation import decide
        bot = self.choice_bot()
        if bot is None:
            return super().on_select_option(req)
        return SelectOptionResponse(selected_index=decide(self, bot, "select_option", req))

    def on_reroll_dice(self,req):
        bot=self.run.bots[self.seat]
        if isinstance(bot,Inference) and bot.preparation_enabled:
            from .preparation import decide
            response=RerollDiceResponse(dice_to_reroll=decide(self,bot,"roll"))
        else:
            response=self.pick_dice(req)
        if self.run.recorder is not None:
            self.run.recorder.rerolls[self.seat].append(list(response.dice_to_reroll))
        return response

    def pick_dice(self,req):
        b=self.run.bots[self.seat]
        if isinstance(b,OpenShen) or (isinstance(b,Inference) and self.run.interactive):return RerollDiceResponse(dice_to_reroll=OpenShen.reroll(self.latest.player[self.seat]))
        if self.run.names[self.seat]=='expert':
            dice=self.latest.player[self.seat].dice
            try:
                indices=b.query(dict(reroll=[EL[d-1] for d in dice]))['indices']
                return RerollDiceResponse(dice_to_reroll=[d for i,d in enumerate(dice) if i not in indices])
            except Exception as ex:self.errors.append(str(ex))
        if not isinstance(b,Bench):return super().on_reroll_dice(req)
        dice=self.latest.player[self.seat].dice
        keep=b.opening['reroll'][0]['keepElements']
        return RerollDiceResponse(dice_to_reroll=[d for d in dice if EL[d-1].lower() not in keep])

class Match(Run):
    def decide(self,row,events,flags,meta,enabled):
        seat=meta['seat']
        kind,bot=self.names[seat],self.bots[seat]
        row['public_history']=list(events)
        moves=row['legal_actions']
        if kind == "transformer" and bot.payments_enabled:
            from nextgen.payments import generic_options, payment_options
            row["payment_version"] = bot.payment_version
            row["pay31"] = (generic_options if bot.payment_version == 32 else payment_options)(row)
        if len(row.get("pay31",moves))==1:i,reason=0,'forced'
        elif kind=='rule':i,reason=rule(moves),'rule'
        elif kind=='human':
            i,reason=bot.choice,'human'
        elif kind=='agent':
            i=bot(row,events,flags,meta,self.cards)
            reason='agent'
        elif kind=='transformer':
            i=bot.decide(dict(schema=VERSION,request_id=meta['step'],row=row))['action']
            if "pay31" in row:
                row["joint_chosen"] = i
                i, meta["payment31"], _, _ = row["pay31"][i]
            reason='checkpoint/top-p' if bot.trained else 'random-init/top-p'
            # Log the actual behavior probability after nucleus filtering.
            meta.update(sampling_top_p=bot.top_p, sampling_logp=bot.last_logp)
            if bot.top_p == 1.:
                reason='full-policy'
                meta['old_logp']=bot.last_logp
        elif kind=='llm':
            i,reason=super().decide(row,events,flags,meta,True)
            if reason!='teacher':raise RuntimeError('API decision unavailable: '+str(meta.get('error',reason)))
        else:i,reason=bot.choose(row)
        if type(i)!=int or not 0<=i<len(moves):raise ValueError('invalid action')
        meta.update(agent=kind,method=reason)
        self.counts[seat][reason]+=1
        if self.recorder is not None:self.frames.append(frame(row,meta,moves[i]))
        return i,kind

def frame(row,meta,move):
    s=board(row)
    seat=meta['seat']
    teams=[]
    for team,chars in [('self',s['characters']),('opponent',s['enemies'])]:
        entities=[e for e in row['entities'] if e['side']==team]
        f=next(e for e in entities if e['kind']=='team')['features']
        zones=[desc(e['card_id']).split()[0] for e in entities if e['kind'] in ('support','summon','status')]
        teams.append(dict(chars=chars,hand=f['hand_count'],dice=f['dice_count'],zones=zones))
    if seat:teams.reverse()
    verb=move['verb']
    label={'use_skill':'技能','end_round':'宣布结束','switch':'切换','play_card':'出牌','tune':'元素调和'}[verb]
    if verb in ('play_card','use_skill'):label+=' · '+desc(key(move)).split()[0]
    if verb=='switch':label+=' · '+s['characters'][int(move['target'].split('/')[-1])]['name']
    return dict(seat=seat,teams=teams,label=label,round=s['round'],step=meta['step'],cost=move['features']['dice_cost'])

def opening_game(cp, first_player):
    if first_player == 0:
        return Game(create_param=cp)
    if first_player != 1:
        raise ValueError("invalid first player")
    from gitcg import State
    snapshot = json.loads(State(create_param=cp).json())
    initial = snapshot["store"][snapshot["log"][0]["s"]["$"]]
    initial["currentTurn"] = first_player
    return Game(state=State(json=json.dumps(snapshot)))


def match(names,decks,seed,out,api=None,checkpoint=None,*,headless=False,selfplay=False,learner=None,rival=None,strategies=None,controller=None,no_shuffle=False,full_policy=False,preview_labels=False,duel_weights=None,human=None,preparation_out=None,record_order=False,eval_top_p=.8,first_player=0):
    if human is not None and (not headless or names != ["human", "transformer"] or not checkpoint):
        raise ValueError("human play requires a local Transformer checkpoint")
    if duel_weights is not None:
        if (names != ['transformer']*2 or not headless or learner is not None or selfplay
                or checkpoint or rival or len(duel_weights)!=2 or not all(duel_weights)):
            raise ValueError('duel requires two seat-ordered weights and evaluation mode')
    if 'agent' in names and (names.count('agent')!=1 or not callable(controller)):
        raise ValueError('one local controller required')
    if learner is not None:
        if not headless or learner not in (0,1) or names[learner]!='transformer' or not checkpoint or selfplay:
            raise ValueError('invalid learner')
    if selfplay and (not headless or names!=['transformer','transformer'] or not checkpoint):
        raise ValueError('selfplay requires two local checkpoint players')
    if headless and 'llm' in names:raise ValueError('local agents only')
    if low_level.version()!=ENGINE:raise ValueError('gitcg version')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    with ExitStack() as stack:
        if 'llm' in names:
            if not api:raise ValueError('explicit endpoint, model and budgets required')
            args=arguments(['--strategy','all','--prompt-version','teacher-7.2-r6']+api)
            if args.mode!='api' or args.strategy!='all' or args.rate!=1:
                raise ValueError('API must cover all multi-choice actions')
            client=Chat(args.endpoint,args.route,args.timeout)
            stack.callback(client.close)
        else:args,client=arguments([]),None
        args.exclude=[]
        run=Match(args,out,client)
        run.interactive = human is not None or controller is not None
        run.preview_labels = preview_labels
        run.starting_cards = [tuple(sorted(deck["cards"])) for deck in decks]
        if client and args.reference_budget:
            from teacher.flash import Meter
            run.send=Meter(client,limit=args.reference_budget*10_000_000)
        stack.callback(run.audit.close)
        run.decks=[d["id"] for d in decks]
        run.frames,run.names,run.bots,run.counts=[],names,[],[Counter(),Counter()]
        for n,d in zip(names,decks,strict=True):
            if n=='human' and human is not None:
                b=human
            elif n=='agent':
                b=controller
            elif n not in KINDS:raise ValueError(n)
            elif n in ('expert','dstcg'):
                if n=='expert' and d['id'] not in EXPERT_DECKS:raise ValueError('unsupported expert deck')
                b=Script(n,d['id'])
                stack.callback(b.close)
            elif n=='openshen':b=OpenShen()
            elif n=='bench':
                if d['id']!='bench':raise ValueError('bench deck required')
                b=Bench()
            elif n=='transformer':
                training = selfplay or learner==len(run.bots)
                weights = checkpoint if learner is None or training else rival
                if duel_weights is not None:
                    weights = duel_weights[len(run.bots)]
                b=Inference(seed+len(run.bots)*1000003 if training or duel_weights else seed,weights,
                            top_p=1. if training or full_policy else eval_top_p)
            elif n=='bettergi':
                if not strategies or not strategies[len(run.bots)]:
                    raise ValueError('bettergi requires a strategy for each seat')
                b=BetterGIStrategyBot(load_strategies()[strategies[len(run.bots)]])
            else:b=None
            run.bots.append(b)
        run.public_step = os.getenv("GITCG_PUBLIC_STEP") == "1" or any(
            hasattr(getattr(bot, "policy", None), "step_projection") for bot in run.bots)
        initial_order=None
        if record_order:
            shuffle=random.Random(seed)
            initial_order=[]
            for deck in decks:
                order=list(deck["cards"])
                if not no_shuffle:
                    shuffle.shuffle(order)
                initial_order.append(order)
            decks=[{**deck,"cards":order} for deck,order in zip(decks,initial_order)]
        cp=CreateParam(*(DeckPool.to_deck(d) for d in decks),version=RULES)
        # Piovium shuffles initial piles with Math.random instead of the seeded
        # state RNG. Disable that shuffle when reproducible order is requested.
        if no_shuffle or record_order:
            cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_0,1)
            cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_1,1)
        cp.set_attr(low_level.ATTR_STATE_CONFIG_RANDOM_SEED,seed)
        game=opening_game(cp, first_player)
        run.generic_payments = any(isinstance(bot,Inference) and bot.payment_version == 32
                                   for bot in (run.bots if learner is None else [run.bots[learner]]))
        run.boundaries = {} if preview_labels and any(
            isinstance(bot,Inference) and bot.payments_enabled for bot in run.bots) else None
        run.preparation=[]
        errors,pending=[],[]
        players=[Player(i,errors,run,'match',True,pending) for i in range(2)]
        if human is not None:
            human.recorder = players[0]
            players[0] = human
        for i,p in enumerate(players):game.set_player(i,p)
        run.recorder=None if headless else Recorder()
        run.viewer,run.snapshots=players[0],[]
        game.start()
        for _ in range(1024):
            if human is not None and human.closed.is_set():raise InterruptedError()
            if errors or not game.is_running():break
            game.step()
        if errors:raise RuntimeError(errors)
        if game.status()!=GameStatus.FINISHED:raise RuntimeError('game did not finish')
        report=dict(agents=names,decks=[d['id'] for d in decks],seed=seed,rules=RULES,
                    winner=game.winner(),rounds=game.round_number(),steps=len(pending),methods=run.counts)
        if initial_order is not None:
            report['initial_order']=initial_order
        if run.preparation:
            for item in run.preparation:
                item["outcome"] = .5 if game.winner() is None else float(item["provenance"]["seat"]==game.winner())
            if preparation_out is not None:
                preparation_out.extend(run.preparation)
            if not headless:
                (out/"preparation.jsonl").write_text("".join(compact(r)+"\n" for r in run.preparation),"utf8")
        if run.boundaries is not None:
            from nextgen.settlement import annotate
            annotate(pending, run.boundaries)
        if headless:return report,pending
        (out/'report.json').write_text(compact(report),'utf8')
        (out/'decisions.jsonl').write_text(''.join(compact(r)+'\n' for r in pending),'utf8')
        final=player_view(players[0].latest,0)
        entities,_=entities_for(*final['player'])
        finalrow=dict(entities=entities,**{'global':dict(round=game.round_number(),opp_ended_round=False)})
        finish=frame(finalrow,dict(seat=0,step=len(pending)),dict(verb='end_round',features=dict(dice_cost=0)))
        finish.update(seat=game.winner(),label='终局',finished=True)
        run.frames.append(finish)
        run.snapshots.append(public_state(players[0].latest))
        for f,state in zip(run.frames,run.snapshots,strict=True):
            state['caption']={k:f[k] for k in ('seat','label','round')}
        (out/'board.json').write_text(compact(dict(agents=names,frames=run.snapshots)),'utf8')
        template=Path(__file__).with_name('replay.html').read_text('utf-8-sig')
        (out/'index.html').write_text(template.replace('__DATA__',compact(dict(report=report,frames=run.frames)).replace('<','\\u003c')),'utf8')
        run.recorder.export(out,names,run.snapshots)
        return report

def main():
    p=argparse.ArgumentParser()
    for i in (1,2):
        p.add_argument('--p'+str(i),choices=KINDS,default='expert' if i==1 else 'bench')
        p.add_argument('--deck'+str(i),choices=SELECTABLE_DECKS)
        p.add_argument('--strategy'+str(i),choices=load_strategies())
    p.add_argument('--seed',type=int,default=1731)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs/matches'))
    p.add_argument('--api',nargs=argparse.REMAINDER)
    a=p.parse_args()
    names=[a.p1,a.p2]
    sampled=DeckPool().pair(random.Random(a.seed))
    strategy_ids=[a.strategy1,a.strategy2]
    for i,n in enumerate(names):
        if n=='bettergi' and not strategy_ids[i]:
            raise SystemExit(f'--strategy{i+1} is required for bettergi')
    def strategy_deck(name):
        strategy=load_strategies()[name]
        ids=[CHARACTER_IDS.get(ALIASES.get(c,c)) for c in strategy.characters]
        if any(x is None for x in ids):
            raise SystemExit(f'no character id for strategy {name}')
        # Keep a legal 30-card shell from the local benchmark deck while
        # replacing only the three character definitions.
        shell=dict(DECKS['bench'])
        shell['id']=f'bettergi:{name}'
        shell['characters']=ids
        return shell
    decks=[strategy_deck(strategy_ids[i]) if n=='bettergi' else SELECTABLE_DECKS[k] if k else DECKS['bench'] if n=='bench' else DECKS['raiden'] if n=='expert' else sampled[i]
           for i,(n,k) in enumerate(zip(names,[a.deck1,a.deck2]))]
    out=a.out/uuid4().hex[:10]
    print(out)
    print(match(names,decks,a.seed,out,a.api,a.checkpoint,strategies=strategy_ids))

if __name__=='__main__':main()
