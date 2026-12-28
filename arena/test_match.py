import json
from pathlib import Path
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import unittest
from agents.adapters import DATA,DECKS
from agents.inference import Inference,VERSION
from nextgen.features import fixture,from_game
from .match import match
from .spectator import spectator_timeline

class ArenaTest(unittest.TestCase):
    def test_no_shuffle_evaluation_is_reproducible(self):
        runs = []
        with tempfile.TemporaryDirectory() as tmp:
            for number in range(2):
                with self.subTest(run=number):
                    result, rows = match(["rule", "rule"], [DECKS["bench"]] * 2,
                                         1024, Path(tmp) / str(number), headless=True,
                                         no_shuffle=True)
                    runs.append((result, rows))
        self.assertEqual(runs[0], runs[1])

    def test_recorded_order_replays_shuffle(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, rows = match(["rule", "rule"], [DECKS["bench"]] * 2, 2026,
                                Path(tmp) / "recorded", headless=True, record_order=True)
            self.assertEqual(len(first["initial_order"]), 2)
            ordered = [{**DECKS["bench"], "cards": cards} for cards in first["initial_order"]]
            replay, same_rows = match(["rule", "rule"], ordered, 2026,
                                      Path(tmp) / "replay", headless=True, no_shuffle=True)
            self.assertEqual(rows, same_rows)
            self.assertEqual((first["winner"], first["steps"]), (replay["winner"], replay["steps"]))
            recorded, again = match(["rule", "rule"], ordered, 2026,
                                    Path(tmp) / "again", headless=True,
                                    no_shuffle=True, record_order=True)
            self.assertEqual(recorded["initial_order"], first["initial_order"])
            self.assertEqual(again, rows)

    def test_headless(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"game"
            result, rows = match(["rule","rule"], [DECKS["bench"]]*2, 1024, folder, headless=True)
            self.assertEqual(result["steps"], len(rows))
            self.assertEqual([p.name for p in folder.iterdir()], ["actions.jsonl"])
            for row in rows:
                for entity in row["entities"]:
                    if entity["side"] == "opponent":
                        self.assertNotEqual(entity["kind"], "hand_card")
                        self.assertFalse(any(k.startswith("dice_") and k!="dice_count" for k in entity["features"]))

    def test_api_vs_rule(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                msg=json.loads(body['messages'][-1]['content'])
                assert '骰子' not in msg['队伍']['opponent']
                assert all(e[1]!='opponent' or e[2]!='hand_card' for e in msg['实体[编号,方,类型,定义,属性]'])
                choices=next(v for k,v in msg.items() if k.startswith('候选'))
                i=next((c[0] for c in choices if c[1]=='use_skill'),0)
                response=dict(choices=[dict(message=dict(content=json.dumps(dict(action=i,reason='测试接口',strategy='测试',round_plan='进攻'))),
                                            finish_reason='stop')],usage=dict(prompt_tokens=99,completion_tokens=10,total_tokens=109))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
        with tempfile.TemporaryDirectory() as tmp,HTTPServer(('127.0.0.1',0),Handler) as server:
            th=Thread(target=server.serve_forever,daemon=True)
            th.start()
            out=Path(tmp)/'match'
            try:
                result=match(['llm','rule'],[DECKS['bench'],DECKS['raiden']],123,out,
                    ['--mode','api','--endpoint',f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                     '--model','local-stub','--max-calls','300','--token-budget','2000000'])
            finally:
                server.shutdown()
                th.join()
            self.assertGreater(result['methods'][0]['teacher'],0)
            from teacher.archive import build
            archive = Path(tmp)/"archive"
            build([out, out], archive)
            rows = [json.loads(line) for line in (archive/"candidates.jsonl").read_bytes().splitlines()]
            self.assertEqual(len(rows), result["methods"][0]["teacher"])
            self.assertTrue(all(r["provenance"]["seat"] == 0 and len(r["legal_actions"]) > 1 for r in rows))
            self.assertNotIn("测试接口", (archive/"candidates.jsonl").read_text("utf8"))
            frames=(out/'index.html').read_text('utf8').split('const {frames,report}=')[1].split(', $=')[0]
            self.assertEqual(len(json.loads(frames)['frames']),result['steps']+1)
            for word in ['hand_card','测试接口','dice_omni','used_dice','legal_actions']:
                self.assertNotIn(word,frames)

    def test_inference(self):
        r=from_game(fixture(1729))[0]
        for k in ['chosen','outcome','next_public_count','imitation_weight']:r.pop(k,None)
        m=Inference()
        payload=dict(schema=VERSION,row=r,request_id='one')
        out=m.decide(payload)
        self.assertIn(out['action'],range(len(r['legal_actions'])))
        self.assertTrue(all(not p.requires_grad for p in m.policy.parameters()))
        r['entities'].append(dict(side='opponent',kind='hand_card',features={}))
        with self.assertRaises(ValueError):m.decide(payload)

    def test_checkpoint(self):
        import torch
        original = Inference(71)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"weights.pt"
            torch.save(original.policy.state_dict(), path)
            loaded = Inference(72, path)
            self.assertTrue(loaded.trained)
            self.assertFalse(original.trained)
            for left, right in zip(original.policy.parameters(), loaded.policy.parameters(), strict=True):
                self.assertTrue(torch.equal(left, right))

    @unittest.skipUnless((DATA/'plan.json').exists(),'run python -m agents.prepare first')
    def test_original_strategies(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=match(['expert','bench'],[DECKS['raiden'],DECKS['bench']],1731,Path(tmp)/'first')
            frames=json.loads((Path(tmp)/'first/board.json').read_bytes())['frames']
            self.assertEqual(len(frames),result['steps']+1)
            for frame in frames:
                for player in frame['player']:
                    self.assertFalse(any(player['dice']))
                    self.assertFalse(player['initiativeSkill'])
                    for card in player['handCard']+player['pileCard']:
                        self.assertEqual(card['definitionId'],0)
                        self.assertFalse(card['attachment'])
            replay=json.loads((Path(tmp)/'first/spectator-private.json').read_bytes())
            self.assertEqual(len(replay['chapters']),len(frames))
            self.assertEqual(replay['chapters'][-1]['end'],len(replay['events']))
            start=replay['events'][0]
            self.assertEqual(start['mutation'],[])
            for side in start['state']['player']:
                self.assertEqual(len(side['pileCard']),30)
                self.assertFalse(side['handCard'] or side['dice'])
            timeline=spectator_timeline(replay)['chapters']
            stops=[c['end'] for c in timeline]
            self.assertEqual(stops,sorted(set(stops)))
            self.assertEqual(stops[0],1)
            self.assertEqual([c for c in timeline if 'seat' in c],replay['chapters'])
            self.assertEqual([c['round'] for c in timeline[:6]],[0,0,0,1,1,1])
            for i in (3,4,5):
                state=replay['events'][stops[i]-1]['state']
                for side in state['player']:
                    self.assertEqual(len(side['dice']),0 if i==3 else 8)
            rolls=[m['mutation']['value'] for e in replay['events'] for m in e['mutation']
                   if m['mutation']['$case']=='rerollDone']
            self.assertGreaterEqual(len(rolls),2)
            for roll in rolls:
                self.assertEqual(len(roll['selectedDice']),roll['count'])
            first=replay['events'][replay['chapters'][0]['end']-1]['state']
            for side in first['player']:
                self.assertTrue(any(side['dice']))
                self.assertTrue(any(c['definitionId'] for c in side['handCard']))
                self.assertFalse(any(c['definitionId'] for c in side['pileCard']))
            kinds={m['mutation']['$case'] for n in replay['events'] for m in n['mutation']}
            self.assertTrue({'skillUsed','damage','setWinner'} <= kinds)
            for side,prefix in enumerate(['deck/','priority/']):
                self.assertTrue(any(k.startswith(prefix) for k in result['methods'][side]))
            result=match(['dstcg','rule'],[DECKS['bench'],DECKS['raiden']],1731,Path(tmp)/'second')
            self.assertTrue(any(k.startswith('model') for k in result['methods'][0]))
