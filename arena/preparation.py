"""Preparation decisions: never include deck order or opponent private zones."""
from collections import Counter
from itertools import product
from bridge import dice_features, entities_for
from baseline.baseline import player_view
from nextgen.features import visible_resources


def options(phase, own, allowed=()):
    if phase == 'mulligan':
        hand = own.get('hand_card', [])
        for mask in range(1 << len(hand)):
            indices = [i for i in range(len(hand)) if mask & (1 << i)]
            refs = [f'self/hand_card/{i}' for i in indices]
            action = dict(verb='mulligan', features=dict(choice_count=len(indices)))
            if refs:
                action.update(target=refs[0], extra_targets=refs[1:])
            yield action, [hand[i]['id'] for i in indices]
    elif phase == 'roll':
        counts = sorted(Counter(own.get('dice', [])).items())
        for numbers in product(*(range(count+1) for _, count in counts)):
            dice = [face for (face,_),n in zip(counts,numbers) for _ in range(n)]
            kept = [face for (face,total),n in zip(counts,numbers) for _ in range(total-n)]
            yield dict(verb='reroll', retained=list(dice_features("",kept).values()), features=dict(choice_count=len(dice),
                       **dice_features('payment_',dice))), dice
    elif phase in ('choose_active','forced_switch'):
        for i,c in enumerate(own['character']):
            if c['id'] in allowed:
                yield dict(verb='choose_active',target=f'self/character/{i}',features={}), c['id']
    elif phase == 'select_card':
        for card in dict.fromkeys(allowed):
            yield dict(verb='choose_option', action_id=f'card/{card}', features={}), card
    elif phase == 'select_option':
        for i, opt in enumerate(allowed.options):
            text = ' '.join((allowed.prompt, opt.title, opt.text, opt.key, opt.image)).strip()
            yield dict(verb='choose_option', option_text=text,
                       features=dict(choice_count=i+1)), i
    else:
        raise ValueError(phase)


def decide(player, bot, phase, allowed=()):
    from agents.inference import VERSION
    seat = player.seat
    obs = player_view(player.latest, seat)
    own = obs['player'][seat]
    entities,_ = entities_for(own, obs['player'][1-seat])
    actions,replies = zip(*options(phase, own, allowed))
    row = dict(phase="choice" if phase.startswith("select_") else phase, entities=entities, legal_actions=list(actions),
               resources=visible_resources(obs, seat), history=[],
               **{'global':dict(round=obs.get('round_number',0), own_turn=1)})
    player.add_visible_fields(row, own)
    records = player.run.preparation
    index = bot.decide(dict(schema=VERSION, request_id=len(records), row=row))['action']
    meta = dict(seat=seat, before_step=len(player.pending), sampling_top_p=bot.top_p,
                sampling_logp=bot.last_logp, method="forced" if len(actions)==1 else "transformer")
    if bot.top_p == 1.:
        meta['old_logp'] = bot.last_logp
    records.append(dict(row,chosen=index,provenance=meta))
    return replies[index]
