import unittest
from pathlib import Path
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


    def test_retry_uses_fresh_seed_and_discards_failed_trajectory(self):
        from unittest.mock import patch
        from . import v2_online as v
        job = dict(index=9, seed=100, learner="old", rival="r")
        seen = []
        def play(j):
            seen.append((j["seed"], j["retry"]))
            if j["retry"] == 0:
                return dict(index=9, engine_error=True, seed=j["seed"], actions=[dict(bad=True)])
            return dict(index=9, seed=j["seed"], retry=j["retry"], actions=[dict(good=True)])
        with patch.object(v.collect, "play", play):
            result = v.rollout(job)
        self.assertEqual(seen, [(100, 0), (1000003 + 100, 1)])
        self.assertEqual(result["actions"], [dict(good=True)])
        self.assertNotIn("engine_error", result)

    def test_rollout_gives_up_after_five_retryable_failures(self):
        from unittest.mock import patch
        from . import v2_online as v
        job = dict(index=9, seed=100, learner="old", rival="r")
        with patch.object(v.collect, "play", return_value=dict(engine_error=True, error="timeout")) as play:
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                v.rollout(job)
        self.assertEqual(play.call_count, 5)

    def test_completed_batch_resumes_without_resampling_and_only_fills_missing(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from . import v2_online as v
        for existing in ([0,1], [0], []):
            with self.subTest(existing=existing), TemporaryDirectory() as tmp:
                root, patches = _batch_harness(tmp, existing)
                with __import__("contextlib").ExitStack() as stack:
                    for patch_ in patches: stack.enter_context(patch_)
                    pool = _Pool()
                    # The stub pool returns no trajectory; only submitted indices matter.
                    with patch.object(v.collect, "write_compressed", lambda p,r: p.write_bytes(b"{}")), \
                         patch.object(v.train, "load_game", lambda p: dict(index=int(p.stem.split(".")[0]), seat=int(p.stem.split(".")[0])&1, actions=[{}])):
                        v.collect_batch(pool, None, 0)
                submitted = sorted(call[0]["index"] for call in pool.calls)
                self.assertEqual(submitted, [i for i in range(2) if i not in existing])
                manifest=root/"batch-01"/"manifest.json"
                self.assertTrue(manifest.exists())


class _Pool:
    def __init__(self): self.calls=[]
    def submit(self, fn, *args):
        from concurrent.futures import Future
        self.calls.append(args)
        f=Future();f.set_result({});return f


def _batch_harness(tmp, existing=()):
    from unittest.mock import patch
    from nextgen import v2_online as v
    from nextgen import v2_ppo_collect as c
    import zlib, json
    root=Path(tmp)/'run';root.mkdir()
    jobs=[dict(index=i,seat=i&1,learner='x') for i in range(2)]
    paths=[root/'batch-01'/f'{i:03}.json.z' for i in range(2)]
    for i in existing:
        paths[i].parent.mkdir(parents=True,exist_ok=True)
        paths[i].write_bytes(zlib.compress(json.dumps(dict(index=i,seat=i&1,actions=[{}],rival=None)).encode()))
    def compress(path,value):
        path.write_bytes(zlib.compress(json.dumps(value).encode()))
    def load(path): return json.loads(zlib.decompress(path.read_bytes()))
    patches=[patch.object(v,'ROOT',root),patch.object(v,'SIZE',2),patch.object(v,'schedule',lambda n,a:jobs),
             patch.object(c,'write_compressed',compress),patch.object(v.train,'load_game',load)]
    return root,patches
