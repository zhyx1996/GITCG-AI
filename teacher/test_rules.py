import unittest
from .view import load_cards
from .rules import enrich, RULES

class RulesTest(unittest.TestCase):
    def test_linked_definitions(self):
        cards = load_cards()
        content = {"定义":{k:cards[k] for k in ("1202","1303","1101")}}
        enrich(content,cards)
        self.assertIn("未装备天赋",content["关联说明"]["112021"])
        self.assertIn("重帘留香",content["关联说明"]["112023"])
        self.assertIn("普通攻击",content["技能类别"]["11013"])
        self.assertNotIn("205",content["关联说明"])
        self.assertIn("冰雷超导",RULES)

    def test_lunar(self):
        cards=load_cards()
        content={"定义":{"1418":cards["1418"]}}
        enrich(content,cards)
        self.assertIn("205",content["关联说明"])
        self.assertTrue(any("月感电" in word for word in content["术语"]))

    def test_reason_format(self):
        from .client import parse_choice
        log={}
        self.assertEqual(parse_choice('{"action":0,"reason":"留骰下步开大。"}',1,log),0)
        self.assertEqual(log["reason_source"],"decision")
        for bad in ('{"action":0}', '{"action":0,"reason":""}', '{"action":1,"reason":"切换"}',
                    '{"action":0,"reason":"打牌","reason":"切换"}'):
            with self.assertRaises(ValueError):
                parse_choice(bad,1,{})
