"""Use only evaluated final snapshots, never a live training file."""
import json
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

STAGES = (("v33-hand-01", 16), ("v32-c2-01", 64), ("v32-b-01", 64), ("v32-adapt-01-last2", 16))


def read(path):
    return json.loads(path.read_bytes())


def vectors(root):
    arm = "full" if root.name == "v32-c2-01" or root.name.startswith("v33-") else "last2"
    if (root/"environment.json").is_file():
        arm = read(root/"environment.json").get("arm", arm)
    if arm not in ("full", "last2"):
        raise ValueError("unsupported BGE")
    return root.parent / "bge-formal01" / arm / "pilot.pt"


def _verify(root, n, stamps):
    final = read(root/"summary.json")["metrics"][-1]
    checkpoint = root/f"policy-{n:02}.pt"
    env = read(root/"environment.json")
    if root.name.startswith("v33-") or "v33_patch" in env:
        from .v33_catalog import PATCH
        if env.get("arm") != "full" or env.get("v33_patch") != sha256(PATCH.read_bytes()).hexdigest():
            return None
    if (type(n) is int and n > 0 and env["rounds"] == n
            and final["batch"] == n and final["games"] == n*256
            and env["rules"] == "v7.3.0"
            and str(n) in read(root/"acceptance.json")
            and final["sha"] == read(root/f"heldout/{n:02}.json")["sha"]
            == sha256(checkpoint.read_bytes()).hexdigest()
            and env["cards"] == sha256(vectors(root).read_bytes()).hexdigest()):
        return checkpoint


_cached_verify = lru_cache(maxsize=4)(_verify)


def verified(root, n, stamps=None):
    # Publication and parent verification must never reuse a cached result
    # with an empty key. New games use a key covering every input file.
    return (_verify if stamps is None else _cached_verify)(root, n, stamps)


def publish(root, n):
    root = Path(root)
    env = read(root/"environment.json")
    if env["rounds"] != n or env["arm"] not in ("full","last2"):
        raise ValueError("not a completed adaptation")
    if not verified(root, n, None):
        raise ValueError("unverified final model")
    dest = root.parent/"latest-opponent.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps([root.name, n]), "utf8")
    tmp.replace(dest)


def _candidates(runs):
    try:
        name, n = read(runs/"latest-opponent.json")
        if (isinstance(name,str) and name.startswith("v") and Path(name).name == name
                and type(n) is int and n > 0):
            yield name, n
    except (OSError, ValueError, TypeError):
        pass
    # Only search on missing/failed publication. Never use a live last.pt.
    ppo = [p for p in runs.glob("v33-ppo-*") if re.fullmatch(r"v33-ppo-[0-9]{2,4}", p.name)]
    for root in sorted(ppo, key=lambda p: int(p.name.rsplit("-", 1)[1]), reverse=True):
        yield root.name, 16
    yield from STAGES


def completed(runs=Path("runs")):
    for name, n in _candidates(runs):
        root = runs/name
        try:
            paths = [
                root/"summary.json", root/"acceptance.json", root/"environment.json",
                root/f"heldout/{n:02}.json", root/f"policy-{n:02}.pt", vectors(root)]
            if name.startswith("v33-") or "v33_patch" in read(root/"environment.json"):
                from .v33_catalog import PATCH
                paths.append(PATCH)
            stamps = tuple((p, st.st_mtime_ns, st.st_size, st.st_ino)
                           for p in paths for st in (p.stat(),))
            result = verified(root, n, stamps)
            if result:
                return result
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
