"""Publish the verified Multi-01 Last and its untrained V3 transfer atomically."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import json
import shutil

SOURCE = Path("runs/v2-multi-01")
RELEASE = Path("runs/v2-multi-01-last")


def verify(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    last = read("summary.json")["metrics"][-1]
    held = read("heldout/64.json")
    if (last["games"] != 16384 or last["batch"] != 64 or
            "64" not in read("acceptance.json") or len(held["rows"]) != 2280 or
            held["sha"] != last["sha"] or read("environment.json")["rules"] != "v7.3.0"):
        raise ValueError("Incomplete Multi-01 training or evaluation")
    if sha256((root/"last.pt").read_bytes()).hexdigest() != last["sha"]:
        raise ValueError("Last digest mismatch")
    return last["sha"]


def main():
    digest = verify(SOURCE)
    import torch
    from .v3 import V3Policy
    torch.set_num_threads(2)
    torch.manual_seed(42)
    with TemporaryDirectory(dir=RELEASE.parent) as temp:
        stage = Path(temp)/"release"
        stage.mkdir()
        shutil.copyfile(SOURCE/"last.pt",stage/"last.pt")
        if sha256((stage/"last.pt").read_bytes()).hexdigest()!=digest:
            raise ValueError("Source changed")
        state = torch.load(stage/"last.pt",weights_only=True,map_location="cpu")
        model = V3Policy.from_v2(state)
        dest = stage/"v3-initial.pt"
        torch.save(model.state_dict(),dest)
        restored = torch.load(dest,weights_only=True,map_location="cpu")
        model.load_state_dict(restored,strict=True)
        if not all(torch.equal(v,restored[k]) for k,v in state.items()):
            raise ValueError("Transfer mismatch")
        info=dict(source=digest, v3=sha256(dest.read_bytes()).hexdigest(),seed=42)
        (stage/"manifest.json").write_text(json.dumps(info),encoding="utf8")
        stage.rename(RELEASE)
        print("published",info,flush=True)


if __name__=="__main__":
    main()
