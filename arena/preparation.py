"""Preparation decisions: never include deck order or opponent private zones."""
from collections import Counter
from itertools import product
from bridge import dice_features, entities_for
from baseline.baseline import player_view
from nextgen.features import visible_resources, card_details, state_costs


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


def observation(player, phase, allowed=()):
    """Seat-only snapshot shared by the policy, browser and verified replays."""
    seat = player.seat
    obs = player_view(player.latest, seat)
    own = obs['player'][seat]
    entities,_ = entities_for(own, obs['player'][1-seat])
    actions,replies = zip(*options(phase, own, allowed))
    # own_turn historically means "this seat must reply". The engine's
    # current_turn may still be the attacker during a forced replacement.
    context = dict(engine_phase=obs.get("phase", 0),
                   turn_is_self=obs.get("current_turn", 0) == seat,
                   self_ended=bool(own.get("declared_end")))
    row = dict(phase="choice" if phase.startswith("select_") else phase, entities=entities, legal_actions=list(actions),
               decision_context=context, state_costs=state_costs(own),
               resources=visible_resources(obs, seat), card_details=card_details(obs, seat), history=[],
               **{'global':dict(round=obs.get('round_number',0), own_turn=1,
                                opp_ended_round=int(bool(obs['player'][1-seat].get('declared_end'))))})
    player.add_visible_fields(row, own)
    return row, replies


def request_options(player, request):
    from gitcg.proto.state_pb2 import PHASE_TYPE_INIT_ACTIVES
    case = request.WhichOneof("request")
    if case == "switch_hands":
        return observation(player, "mulligan")
    if case == "reroll_dice":
        return observation(player, "roll")
    if case == "choose_active":
        phase = "choose_active" if player.latest.phase == PHASE_TYPE_INIT_ACTIVES else "forced_switch"
        return observation(player, phase, request.choose_active.candidate_ids)
    if case == "select_card":
        return observation(player, "select_card", request.select_card.candidate_definition_ids)
    if case == "select_option":
        return observation(player, "select_option", request.select_option)
    raise ValueError("not a preparation request")


REPLY_FIELDS = {"switch_hands": "removed_hand_ids", "reroll_dice": "dice_to_reroll",
                "choose_active": "active_character_id", "select_card": "selected_definition_id",
                "select_option": "selected_index"}


def human_choice(player, request, reply):
    """Find the reply by instance/face, retaining multiplicity but not UI order."""
    case = request.WhichOneof("request")
    if case not in REPLY_FIELDS or reply.WhichOneof("response") != case:
        raise ValueError("unexpected preparation reply")
    row, replies = request_options(player, request)
    chosen = getattr(getattr(reply, case), REPLY_FIELDS[case])
    if case in ("switch_hands", "reroll_dice"):
        chosen = sorted(chosen)
        replies = [sorted(r) for r in replies]
    index = replies.index(chosen)
    method = "human" if len(replies) > 1 else "forced"
    return dict(row, chosen=index, provenance=dict(
        seat=player.seat, before_step=len(player.pending), method=method))


def decide(player, bot, phase, allowed=()):
    from agents.inference import VERSION
    row, replies = observation(player, phase, allowed)
    records = player.run.preparation
    index = bot.decide(dict(schema=VERSION, request_id=len(records), row=row))['action']
    meta = dict(seat=player.seat, before_step=len(player.pending), sampling_top_p=bot.top_p,
                sampling_logp=bot.last_logp, method="forced" if len(replies)==1 else "transformer")
    if bot.top_p == 1.:
        meta['old_logp'] = bot.last_logp
    records.append(dict(row,chosen=index,provenance=meta))
    return replies[index]
