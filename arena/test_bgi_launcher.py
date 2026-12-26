from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json
import shutil

from .bgi_launcher import detect, deploy, inspect_install, GROUP, SCRIPT, PACKAGE


class InstallTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.exe = base/"BetterGI.exe"
        self.exe.touch()
        self.pkg = base/"package"
        shutil.copytree(PACKAGE/SCRIPT, self.pkg/SCRIPT)
        shutil.copyfile(PACKAGE/(GROUP+".json"), self.pkg/(GROUP+".json"))
        self.groups = base/"User"/"ScriptGroup"

    def test_detection_readonly(self):
        self.assertEqual(detect(self.exe.parent), self.exe)
        self.assertEqual(inspect_install(self.exe)[3], "install")
        self.assertFalse(self.groups.parent.exists())

    def test_repeat_and_update(self):
        self.groups.mkdir(parents=True)
        other = self.groups/"other.json"
        other.write_bytes(b'{"index":9}')
        deploy(self.exe, self.pkg)
        folder, group, _, status, permission = inspect_install(self.exe)
        self.assertEqual((status,permission), ("ready",False))
        data = json.loads(group.read_bytes())
        self.assertEqual(data["index"],10)
        data["projects"][0]["allowJsHTTPHash"] = "existing"
        group.write_text(json.dumps(data))
        before = group.read_bytes()
        deploy(self.exe, self.pkg)
        (self.pkg/SCRIPT/"main.js").write_bytes(b"// updated")
        self.assertEqual(inspect_install(self.exe,self.pkg)[3],"update")
        deploy(self.exe,self.pkg)
        self.assertEqual((folder/"main.js").read_bytes(),b"// updated")
        self.assertEqual(group.read_bytes(),before)
        self.assertEqual(other.read_bytes(),b'{"index":9}')

    def test_user_edit(self):
        deploy(self.exe,self.pkg)
        folder = inspect_install(self.exe)[0]
        (folder/"main.js").write_bytes(b"// custom")
        with self.assertRaises(ValueError):
            deploy(self.exe,self.pkg)
        self.assertEqual((folder/"main.js").read_bytes(),b"// custom")

    def test_group_collision(self):
        self.groups.mkdir(parents=True)
        (self.groups/"custom.json").write_text(json.dumps({"name":GROUP}))
        with self.assertRaises(ValueError):
            deploy(self.exe,self.pkg)
        self.assertFalse((self.groups.parent/"JsScript").exists())

    def test_unmanaged(self):
        folder=inspect_install(self.exe)[0]
        folder.mkdir(parents=True)
        with self.assertRaises(ValueError):
            deploy(self.exe,self.pkg)
