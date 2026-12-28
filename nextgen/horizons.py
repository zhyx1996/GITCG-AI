"""Labels only. Never pass future observations or private opponent fields to inference."""
VERBS = ('use_skill','switch','play_card','tune','end_round','other')
TEAM_WIDTH = 10
# Per-character hp, alive, energy, active and seven visible elemental auras.
AURAS = ("cryo","hydro","pyro","electro","anemo","geo","dendro")
WIDTH = TEAM_WIDTH + 6*(4+len(AURAS))

def public_board(row, seat):
    values, detail = [], []
    for side in (('self','opponent') if seat == row['provenance']['seat'] else ('opponent','self')):
        entities = [e for e in row['entities'] if e['side']==side]
        team = next(e['features'] for e in entities if e['kind']=='team')
        chars = [e['features'] for e in entities if e['kind']=='character']
        values.extend([sum(c['hp'] for c in chars)/30, sum(c['alive'] for c in chars)/3,
                       sum(c['energy'] for c in chars)/9, team['dice_count']/8,team['hand_count']/10])
        for c in sorted(chars,key=lambda x:x["slot"]):
            detail.extend([c["hp"]/10,c["alive"],c["energy"]/3,c["active"]])
            detail.extend(c.get("aura_"+k,0) for k in AURAS)
    if len(detail)!=WIDTH-TEAM_WIDTH:
        raise ValueError("expected both teams of three")
    return values+detail

def targets(rows, *, complete=False, detailed=True):
    if not rows:
        return []
    game = rows[0]['provenance']['game']
    for i,r in enumerate(rows):
        p = r['provenance']
        if p['game'] != game or p['step'] != i or p['seat'] not in (0,1):
            raise ValueError('non-contiguous game')
    # Only regular decisions signal a handoff. Forced replacements and card choices do not.
    regular = [i for i,r in enumerate(rows) if r['phase']=='action']
    out = [{} for _ in rows]
    cache = {}
    def board(i, seat):
        if (i,seat) not in cache:
            data = public_board(rows[i],seat)
            cache[i,seat] = data if detailed else data[:TEAM_WIDTH]
        return cache[i,seat]
    for pos,i in enumerate(regular):
        seat = rows[i]['provenance']['seat']
        turn = rows[i]['global']['round']
        label = out[i]
        for j in regular[pos+1:]:
            r = rows[j]
            own = r['provenance']['seat']==seat
            if r['global']['round'] != turn:
                if r['global']['round']==turn+1:
                    label['round'] = board(j,seat)
                    label['first'] = int(own)
                break
            if not own and 'chain' not in label:
                label['chain'] = board(j,seat)
                verb = r['legal_actions'][r['chosen']]['verb']
                label['reply'] = VERBS.index(verb) if verb in VERBS else len(VERBS)-1
            if detailed and not own and "return" not in label and "combat" not in label:
                act = r["legal_actions"][r["chosen"]]
                if not act["features"].get("fast"):
                    label["combat"] = VERBS.index(act["verb"]) if act["verb"] in VERBS else 5
                if "pay31" in rows[i] and rows[i].get("payment_version") != 32 and act["verb"] == "use_skill" and act.get("action_id"):
                    label["skill"] = act["action_id"]
            if own and 'chain' in label and 'return' not in label:
                label['return'] = board(j,seat)
        if "settlement31" in rows[i]:
            boundary = dict(rows[i]["settlement31"])
            end_board = boundary.pop("end_board", None)
            if end_board is not None:
                label.setdefault("chain", end_board)
            label.update(boundary)
        if detailed and (complete or "round" in label):
            label["reach"] = [int(k in label) for k in ("chain","return","round")]
    return out
