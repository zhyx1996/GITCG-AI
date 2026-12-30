import json
import tempfile
import unittest
from unittest.mock import patch
from hashlib import sha256
from pathlib import Path
from .opponent import completed, vectors, STAGES, publish, verified


class DeploymentTest(unittest.TestCase):
    def test_only_verified_finals(self):
        with tempfile.TemporaryDirectory() as tmp, patch("nextgen.v33_catalog.PATCH", Path(tmp)/"supplement.pt"):
            runs = Path(tmp)
            (runs/"supplement.pt").write_bytes(b"patch")
            selected = None
            for name, n in reversed(STAGES):
                root = runs/name
                (root/"heldout").mkdir(parents=True)
                vectors(root).parent.mkdir(parents=True, exist_ok=True)
                vectors(root).write_bytes(b"cards")
                policy = root/f"policy-{n:02}.pt"
                policy.write_bytes(b"model")
                sha = sha256(b"model").hexdigest()
                extra = {"v33_patch":sha256(b"patch").hexdigest()} if name.startswith("v33-") else {}
                (root/"environment.json").write_text(json.dumps(dict(**extra,
                    rules="v7.3.0", rounds=n, arm=vectors(root).parent.name,
                    cards=sha256(b"cards").hexdigest())))
                (root/"summary.json").write_text(json.dumps(dict(
                    metrics=[dict(batch=n, games=n*256, sha=sha)])))
                (root/"acceptance.json").write_text(json.dumps({str(n): {}}))
                self.assertEqual(completed(runs), selected)
                (root/f"heldout/{n:02}.json").write_text(json.dumps(dict(sha=sha)))
                self.assertEqual(completed(runs), selected or policy)
                publish(root, n)
                self.assertEqual(completed(runs), policy)
                selected = policy
            import shutil
            newer = runs/"v33-ppo-03"
            shutil.copytree(root, newer)
            (runs/"latest-opponent.json").write_text("invalid")
            self.assertEqual(completed(runs), newer/policy.name)
            self.assertEqual(verified(newer,n), newer/policy.name)
            (newer/policy.name).write_bytes(b"wrong")
            self.assertIsNone(verified(newer,n))
            self.assertEqual(completed(runs), policy)
            with self.assertRaises(ValueError):
                publish(newer,n)
            (runs/"supplement.pt").write_bytes(b"wrong-encoder")
            self.assertEqual(completed(runs), runs/"v32-c2-01"/"policy-64.pt")
            with self.assertRaises(ValueError):
                publish(root,n)
            vectors(root).unlink()
            self.assertEqual(completed(runs), runs/"v32-b-01"/"policy-64.pt")
            vectors(runs/"v32-b-01").unlink()
            self.assertIsNone(completed(runs))
