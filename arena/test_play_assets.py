import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import play_assets as a


class LocalAssets(unittest.TestCase):
    def test_local_category_and_card_offline(self):
        with TemporaryDirectory() as tmp, patch.object(a, "CACHE", Path(tmp)), patch.object(
                a, "SOURCES", ()), patch.dict(a.os.environ, PLAY_OFFLINE="1"), patch.object(
                a.requests, "get", side_effect=AssertionError("network")):
            a.skill_index.cache_clear()
            self.addCleanup(a.skill_index.cache_clear)
            a.category.cache_clear()
            self.addCleanup(a.category.cache_clear)
            for name, data in (("entities", []), ("characters", [{"id":1614,"skills":[{"id":16142,"name":"test"}]}])):
                url = a.HOSTS["data"] + "api/v5/data/latest/CHS/" + name
                (Path(tmp) / a.sha256(url.encode()).hexdigest()).write_text(json.dumps(dict(data=data)))
            prefix = "/assets/data/api/v5/"
            self.assertEqual(json.loads(a.metadata(prefix+"datum/latest/CHS/1614")[1])["id"], 1614)
            skill = json.loads(a.metadata(prefix+"datum/latest/CHS/16142")[1])
            self.assertEqual(skill, dict(success=True, id=16142, name="test"))
            self.assertIsNone(a.metadata(prefix+"data/latest/CHS/../../secret"))
            self.assertIsNone(a.image(prefix+"image/123"))
