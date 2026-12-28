"""Order-free card counts from the acting seat's own notifications."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import re
import json
import tarfile

import torch
from gitcg.proto import mutation_pb2 as mutation

from .features import batch
from .history import ENEMY, PLAY, public_events
from .catalog import ASSETS, definitions, HASH73


@lru_cache(maxsize=1)
def card_categories():
    from arena.import_decks import ASSET_HASH, SOURCE
    path = SOURCE / "registry.npmmirror.com.tgz"
    if sha256(path.read_bytes()).hexdigest() != ASSET_HASH:
        raise ValueError("deck rules checksum mismatch")
    with tarfile.open(path) as archive:
        rules = json.load(archive.extractfile("package/dist/data/deck.json"))
    special = {}
    for key, card in rules["actionCards"].items():
        tags = card["tags"]
        tag = card["relatedCharacterTag"]
        categories = [int("GCG_TAG_"+name in tags) for name in ("LEGEND","RESONANCE","TALENT")]
        categories.append(int(bool(tag and tag.startswith(("GCG_TAG_NATION_", "GCG_TAG_CAMP_")))))
        if any(categories):
            special[int(key)] = categories
    return special


def card_records(snapshot):
    special = card_categories()
    records = {}
    for side, key, initial, played, tuned, discarded in snapshot["cards"]:
        if side not in (0, 1) or (side and (initial or tuned or discarded or not played)):
            raise ValueError("invalid public card count")
        records[side,key] = [initial, played, tuned, discarded]
    for (side,key), numbers in sorted(records.items()):
        yield key, [side, *numbers, *special.get(key, [0]*4)]


@lru_cache(maxsize=2)
def skill_effects(v73=False):
    entries = definitions(ASSETS / ("piovium-7.3.tar.gz" if v73 else "piovium.tar.gz"))
    if sha256(repr(sorted(entries.items())).encode()).hexdigest() != (HASH73 if v73 else "0f4755dd662d4c1746deb4554a7369b78906ad00975a87594c872403bbf5ac0c"):
        raise ValueError("V2 expects the pinned card definitions")
    effects = {}
    for code, (text, numbers) in entries.items():
        if not numbers[2]:
            continue
        match = re.match(r"^.+? skill (?:\d+\*\w+(?:, )?)* (.*)", text)
        if not match:
            continue
        description = match[1].split("。")[0]
        hit = re.match(r"造成(\d+)点(?:物理|[冰水火雷风岩草]元素)伤害", description)
        heal = re.match(r"(?:造成\d+点[^，]+伤害，)?治疗(?:所有我方角色|我方受伤最多的角色|自身)(\d+)点", description)
        piercing = re.match(r"(?:造成\d+点[^，]+伤害，)?对所有敌方后台角色造成(\d+)点穿透伤害", description)
        effects[f"skill/{code}"] = [value for field in (hit, heal, piercing)
                                    for value in (int(field is not None), int(field[1]) if field else 0)]
    return effects


class CardLedger:
    def __init__(self, deck=None):
        self.initial = Counter(deck or ())
        self.known = deck is not None
        self.played = [Counter(), Counter()]
        self.tuned = Counter()
        self.discarded = Counter()
        self.complete = [True, True]
        self.discard_known = True

    def notify(self, notification, seat):
        for _, side, verb, key in public_events(notification, seat):
            if verb == PLAY:
                self.played[int(side == ENEMY)][key] += 1
        for change in notification.mutation:
            if change.WhichOneof("mutation") != "remove_entity":
                continue
            event = change.remove_entity
            if event.who != seat or event.where != mutation.ENTITY_AREA_HAND:
                continue
            if event.reason == mutation.REMOVE_ENTITY_REASON_DISCARDED:
                if event.entity.definition_id > 0:
                    self.discarded[event.entity.definition_id] += 1
                else:
                    self.discard_known = False

    def after_choice(self, row, chosen):
        action = row["legal_actions"][chosen]
        if action["verb"] == "tune":
            source = next(entity for entity in row["entities"] if entity["ref"] == action["source"])
            self.tuned[source["card_id"]] += 1

    def snapshot(self, flags):
        own = self.initial.keys() | self.played[0].keys() | self.tuned.keys() | self.discarded.keys()
        return dict(legend=[flags.get("self"), flags.get("opponent")],
                    known=[self.known, *self.complete, self.discard_known],
                    cards=[[0, key, self.initial[key], self.played[0][key],
                            self.tuned[key], self.discarded[key]] for key in sorted(own)]
                    + [[1, key, 0, count, 0, 0] for key, count in sorted(self.played[1].items())])


def legacy_snapshot(row):
    ledger = CardLedger()
    ledger.complete = [False, False]
    ledger.discard_known = False
    for event in row.get("history") or ():
        if event["verb"] == "play_card" and event.get("action"):
            ledger.played[0][int(str(event["action"]).split("/")[-1])] += 1
        if event["verb"] == "tune" and event.get("source"):
            ledger.tuned[int(event["source"])] += 1
    meta = row.get("provenance", {})
    for _, side, verb, key in row.get("public_history", meta.get("public_history")) or ():
        if side == ENEMY and verb == PLAY and key:
            ledger.played[1][key] += 1
    return ledger.snapshot(meta.get("legend_used") or {})


@lru_cache(maxsize=1)
def _option_encoder():
    from transformers import AutoModel, AutoTokenizer
    from .catalog import ASSETS
    path = ASSETS / "bge"
    return (AutoTokenizer.from_pretrained(path, local_files_only=True),
            AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval())


@lru_cache(maxsize=256)
@torch.no_grad()
def option_embedding(text):
    tokenizer, model = _option_encoder()
    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    return torch.nn.functional.normalize(model(**tokens).last_hidden_state[:,0], dim=-1)[0]


def ledger_batch(rows, catalog, *, state_only=False, indexed=False):
    snapshots = [row.get("card_ledger") or legacy_snapshot(row) for row in rows]
    clean = [dict(row, history=[], public_history=None) for row in rows]
    inputs = batch(clean, catalog, state_only=state_only, indexed=indexed)
    for key in ("hist_verb", "hist_cards", "hist_num", "opp_kind", "opp_card"):
        del inputs[key]
    records = [list(card_records(item)) for item in snapshots]
    size = max(1, max(map(len,records)))
    indices = torch.zeros(len(rows), size, dtype=torch.long)
    counts = torch.zeros(len(rows), size, 9)
    keep = torch.zeros(len(rows), size, dtype=torch.bool)
    flags = []
    effects = torch.zeros(len(rows), inputs["act"].size(1), 6)
    table = skill_effects(getattr(catalog,"rules",None) == "v7.3.0")
    for index, item in enumerate(snapshots):
        for position, action in enumerate(rows[index]["legal_actions"]):
            if "retained" in action and not state_only:
                if "retained" not in inputs:
                    inputs["retained"] = torch.zeros(*effects.shape[:2],8)
                inputs["retained"][index,position] = torch.tensor(action["retained"])
            if action.get("option_text") and not state_only:
                if "option_vectors" not in inputs:
                    inputs["option_vectors"] = torch.zeros(*effects.shape[:2], 512)
                inputs["option_vectors"][index, position] = option_embedding(action["option_text"])
            effect = table.get(action.get("action_id"))
            if effect is not None:
                effects[index, position] = torch.tensor(effect)
        flags.append([(-1 if value is None else int(value)) for value in item["legend"]] + item["known"])
        for slot, (key, values) in enumerate(records[index]):
            indices[index, slot] = catalog.position(key)
            counts[index, slot] = torch.tensor(values)
            keep[index, slot] = True
    inputs.update(base_effect=effects, ledger_card=indices.unsqueeze(-1) if indexed else catalog.features[indices], ledger_counts=counts,
                  ledger_keep=keep, ledger_flags=torch.tensor(flags, dtype=torch.float))
    if not state_only and any("pay31" in row for row in rows):
        from .v31 import add_payments
        add_payments(rows, inputs)
    return inputs
