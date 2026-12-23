import unittest
from .v2_online import advantages, schedule, DeckPool, weights, SIZE


class OnlineTest(unittest.TestCase):
    def test_boundaries(self):
        games = [dict(actions=[{},{}],outcome=1.),dict(actions=[{}],outcome=0.)]
        a = advantages(games,[.5,.5,.5])
        self.assertAlmostEqual(sum(a),0.,places=5)
        self.assertAlmostEqual(sum(v*v for v in a)/3,1.,places=5)
        self.assertAlmostEqual((a[0]-a[2])/(a[1]-a[2]),.975,places=5)
        self.assertEqual(advantages([games[1]],[0.]),[0.])

    def test_schedule(self):
        pool = DeckPool()
        seeds = set()
        for n in (0,1,10,31):
            jobs = list(schedule(n,pool))
            self.assertEqual(len(jobs),SIZE)
            self.assertEqual(sum(j['seat'] for j in jobs),SIZE//2)
            for j in jobs:
                self.assertEqual(j['learner'],str(weights(n)))
                self.assertNotIn(j['seed'],seeds)
                seeds.add(j['seed'])
                if j['label']=='recent':
                    self.assertIn(j['rival'],[str(weights(i)) for i in range(max(0,n-3),n+1)])
