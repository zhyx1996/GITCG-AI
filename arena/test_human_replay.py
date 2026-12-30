import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from .human_replay import recover, RULES
from .play import Table, PRESETS
from nextgen.local_bc import human_preparation


class ReplayTest(unittest.TestCase):
    def test_filter_forced_other_seat_and_privileged_fields(self):
        row = dict(phase="roll", entities=[], legal_actions=[{"verb":"reroll"}] * 2,
                   chosen=1, outcome=1., next_public_count=4, initial_order=[1, 2],
                   provenance=dict(seat=0, method="human"))
        other = dict(row, provenance=dict(seat=1, method="transformer"))
        forced = dict(row, chosen=0, legal_actions=[{"verb":"reroll"}],
                      provenance=dict(seat=0, method="forced"))
        sample, = human_preparation([other, forced, row])
        self.assertEqual(set(sample), {"phase", "chosen", "legal_actions", "entities"})
        with self.assertRaises(ValueError):
            human_preparation([dict(row, phase="action")])
        with self.assertRaises(ValueError):
            human_preparation([dict(row, chosen=-1)])

    @unittest.skipUnless(RULES == "v7.3.0" and Path("runs/v33-ppo-02/policy-16.pt").exists(),
                         "requires local V3.3 and game version 7.3")
    def test_full_record_and_replay(self):
        with TemporaryDirectory() as tmp, patch("arena.play.randbelow", return_value=123456):
            table = Table(output=Path(tmp))
            table.save = True
            worker = Thread(target=table.run, args=([PRESETS["moonbloom"], PRESETS["kaveh"]],
                                                     Path("runs/v33-ppo-02/policy-16.pt")))
            worker.start()
            after = 0
            try:
                for _ in range(3000):
                    event = table.poll(after)
                    self.assertTrue(event)
                    self.assertNotIn("error", event)
                    self.assertEqual(table.poll(after), event)
                    after = event["cursor"]
                    if "end" in event:
                        self.assertTrue(event["saved"])
                        break
                    if "rpc" not in event:
                        continue
                    req = event["rpc"]["request"]
                    case, payload = req["$case"], req["value"]
                    state = table.last_state["player"][0]
                    if case == "switchHands":
                        value = dict(removedHandIds=[e["id"] for e in state["handCard"][:2]][::-1])
                    elif case == "rerollDice":
                        value = dict(diceToReroll=state["dice"][:2][::-1])
                    elif case == "chooseActive":
                        value = dict(activeCharacterId=payload["candidateIds"][0])
                    elif case == "selectCard":
                        value = dict(selectedDefinitionId=payload["candidateDefinitionIds"][0])
                    elif case == "selectOption":
                        value = dict(selectedIndex=0)
                    else:
                        self.assertEqual(case, "action")
                        i = next(i for i, a in enumerate(payload["action"])
                                 if a["validity"] == 0 and a["action"]["$case"] == "declareEnd")
                        value = dict(chosenActionIndex=i, usedDice=[])
                    data = dict(serial=event["serial"], response={"$case": case, "value": value})
                    table.submit(data)
                    table.submit(data)
                else:
                    self.fail("browser game did not terminate")
            finally:
                table.close()
                worker.join(20)
            self.assertFalse(worker.is_alive())
            root = Path(tmp)/table.id
            rows = [json.loads(line) for line in (root/"preparation.jsonl").read_bytes().splitlines()]
            direct = human_preparation(rows)
            self.assertTrue({"roll","mulligan","choose_active"} <= {r["phase"] for r in direct})
            self.assertEqual(direct, human_preparation(recover(root)))
            decisions = root/"decisions.jsonl"
            raw = decisions.read_text("utf8").splitlines()
            first = json.loads(raw[0])
            first["provenance"]["used_dice"] = [8] * 24
            raw[0] = json.dumps(first)
            decisions.write_text("\n".join(raw), encoding="utf8")
            with self.assertRaises(ValueError):
                recover(root)
