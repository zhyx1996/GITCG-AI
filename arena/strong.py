"""Interactive deck whitelist. Training, replay and historical definitions stay intact."""
import json
from pathlib import Path
from agents.adapters import SELECTABLE_DECKS

PRESETS = ("kaveh", "linnea_arle", "wolflord_arle", "frost_kirara",
           "moonbloom", "raiden", "iansan", "mona_escoffier")
CREATORS = ("bili-30888506-linea-dragon", "bili-30888506-flins", "bili-30888506-varka-1")
source = Path(__file__).resolve().parents[1] / "data/arena/creators/bilibili-30888506.json"
creator_decks = {d["id"]: d for d in json.loads(source.read_bytes())["decks"]}
DECKS = {**{k: SELECTABLE_DECKS[k] for k in PRESETS},
         **{k: creator_decks[k] for k in CREATORS}}
