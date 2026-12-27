"""Local BetterGI integration. Discovery and checks never write user files."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "bettergi"
GROUP = "七圣召唤AI"
SCRIPT = "GITCGAdvisor"
FILES = ("main.js", "manifest.json")
RECEIPT = ".gitcg-ai.json"


def powershell(code):
    return subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + code],
        encoding="utf8", creationflags=subprocess.CREATE_NO_WINDOW, timeout=10).strip()


def detect(explicit=None):
    supplied = explicit or os.getenv("BETTERGI_EXE")
    if supplied:
        options = [Path(supplied)]
    else:
        active = powershell("(Get-Process BetterGI -ErrorAction SilentlyContinue | Select-Object -First 1).Path; exit 0")
        options = [Path(active)] if active else []
        options += [Path(ROOT.anchor)/"Software"/"BetterGI", ROOT.parent/"BetterGI"]
        options += [Path(os.environ[k])/"BetterGI" for k in ("ProgramFiles", "LOCALAPPDATA") if k in os.environ]
    for path in options:
        exe = path / "BetterGI.exe" if path.is_dir() else path
        if exe.name.lower() == "bettergi.exe" and exe.is_file():
            return exe.resolve()
    raise ValueError("没有找到 BetterGI，请用 --bettergi 指定 BetterGI.exe 或安装目录")


def running():
    return powershell("if (Get-Process BetterGI -ErrorAction SilentlyContinue) { 'yes' } else { 'no' }") != "no"


def hashes(folder):
    return {name: sha256((folder/name).read_bytes()).hexdigest() for name in FILES}


def inspect_install(exe, package=PACKAGE):
    user = exe.parent / "User"
    scripts, groups = user / "JsScript", user / "ScriptGroup"
    folder, group = scripts / SCRIPT, groups / (GROUP + ".json")
    for p in (user, scripts, groups, folder, group):
        if p.resolve() != p or p.is_symlink():
            raise ValueError(f"拒绝写入重定向路径 {p}")
    highest = 0
    for path in groups.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        highest = max(highest, int(data.get("index", 0)))
        if path != group and data.get("name") == GROUP:
            raise ValueError(f"已有同名组 {path}，保留原状")
    permission = False
    if group.exists():
        data = json.loads(group.read_text(encoding="utf-8-sig"))
        projects = data.get("projects", [])
        if (data.get("name") != GROUP or len(projects) != 1
                or projects[0].get("type") != "Javascript"
                or projects[0].get("folderName") != SCRIPT
                or projects[0].get("status") != "Enabled"):
            raise ValueError("同名组已被占用或禁用，保留原状")
        permission = bool(projects[0].get("allowJsHTTPHash"))
    state = "install"
    if folder.exists():
        receipt = folder / RECEIPT
        if not receipt.is_file() or any(p.is_symlink() or p.resolve()!=p for p in folder.iterdir()):
            raise ValueError("已有非托管脚本目录，保留原状")
        if hashes(folder) != json.loads(receipt.read_bytes()):
            raise ValueError("配套脚本有本地修改，保留原状")
        state = "ready" if hashes(folder) == hashes(package / SCRIPT) else "update"
    return folder, group, highest + 1, state, permission


def deploy(exe, package=PACKAGE):
    folder, group, index, state, _ = inspect_install(exe, package)
    if state == "ready" and group.exists():
        return
    data = json.loads((package / (GROUP + ".json")).read_bytes())
    data["index"] = index
    folder.parent.mkdir(parents=True, exist_ok=True)
    group.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=exe.parent) as tmp:
        new, backup = Path(tmp)/SCRIPT, Path(tmp)/"previous"
        new.mkdir()
        for name in FILES:
            shutil.copyfile(package/SCRIPT/name, new/name)
        (new/RECEIPT).write_text(json.dumps(hashes(new)), encoding="utf8")
        if state == "update":
            # Never remove user-added files during a script update.
            if {p.name for p in folder.iterdir()} != {*FILES, RECEIPT}:
                raise ValueError("脚本目录包含额外文件，已跳过更新")
            folder.rename(backup)
        try:
            if state != "ready":
                new.rename(folder)
            if not group.exists():
                temp = Path(tmp)/group.name
                temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
                temp.rename(group)
        except Exception:
            if not new.exists():
                folder.rename(new)
            if backup.exists():
                backup.rename(folder)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "install", "start", "local"], nargs="?", default="start")
    parser.add_argument("--bettergi")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--execute-pve", action="store_true")
    args = parser.parse_args()
    command = [sys.executable, "-u", "-m", "arena.bgi_advisor"]
    if args.execute_pve:
        if args.source or args.mode not in ("local","start"):
            parser.error("execution requires a live default input")
        command.append("--execute-pve")
    for key in ("source", "checkpoint"):
        value = getattr(args, key)
        if value:
            command.extend(["--"+key, str(value.resolve())])
    if args.mode != "local":
        exe = detect(args.bettergi)
        version = powershell("(Get-Item -LiteralPath '" + str(exe).replace("'", "''") + "').VersionInfo.ProductVersion")
        folder, group, _, state, permission = inspect_install(exe)
        opened = running()
        print(f"BetterGI {version}  {exe}\n运行中 {opened}  脚本 {state}  专用组 {group.exists()}  HTTP 授权记录 {permission}", flush=True)
        if args.mode == "check":
            return
        if args.mode == "install":
            if opened:
                raise ValueError("请先正常退出 BetterGI，再运行安装命令")
            deploy(exe)
            print("已部署。请在 BetterGI 调度器为七圣召唤AI建议启用 JS HTTP 权限。")
            return
        if state != "ready" or not group.exists():
            print("尚未部署或需要更新，当前只运行本地建议。安装命令见 bettergi/README.md。")
        elif not permission:
            print("未检测到 JS HTTP 授权记录，仅运行本地建议。")
        else:
            command.extend(["--bettergi", str(exe)])
    raise SystemExit(subprocess.call(command, cwd=ROOT))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        pass
