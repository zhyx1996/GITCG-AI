"""Optional V3.3 append-only definition repair for the pinned 7.3 cache."""
from hashlib import sha256
from pathlib import Path
import torch
from .catalog import ASSETS, CACHE73, TEXT, WEIGHTS, definitions

PATCH = ASSETS / "cards-7.3-v33-additions.pt"


def build():
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(2)
    archive = ASSETS / "piovium-7.3.tar.gz"
    data = torch.load(CACHE73, map_location="cpu", weights_only=True)
    if sha256(archive.read_bytes()).hexdigest() != data["archive_sha256"]:
        raise ValueError("wrong rules source")
    entries = definitions(archive, extended=True)
    ids = sorted(set(entries) - set(data["ids"]))
    if len(ids) != 21:
        raise ValueError("unexpected change in supplemental definitions")
    folder = Path("runs/bge-formal01/full")
    tuned = torch.load(folder/"pilot.pt", map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(ASSETS/"bge", local_files_only=True)
    inputs = tok([entries[k][0] for k in ids], padding=True, truncation=True, max_length=512, return_tensors="pt")
    patch = dict(ids=ids, structured=torch.tensor([entries[k][1] for k in ids]).float(),
                 encoder=tuned["encoder"], archive=data["archive_sha256"])
    for key, root in (("stock", ASSETS/"bge"), ("full", folder/"encoder")):
        digest = sha256((root/"model.safetensors").read_bytes()).hexdigest()
        if digest != (WEIGHTS if key=="stock" else tuned["encoder"].removeprefix("gitcg-bge-")):
            raise ValueError("wrong encoder")
        model = AutoModel.from_pretrained(root, local_files_only=True, use_safetensors=True).eval()
        with torch.inference_mode():
            vec = torch.nn.functional.normalize(model(**inputs).last_hidden_state[:,0],dim=-1)
            patch[key] = (vec @ tuned["rotation"] if key=="full" else vec).contiguous()
    torch.save(patch,PATCH.with_suffix(".tmp"))
    PATCH.with_suffix(".tmp").replace(PATCH)
    print(ids)


def extend(catalog, encoder=None):
    if catalog.rules != "v7.3.0":
        return
    raw = PATCH.read_bytes()
    import io
    data = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    if encoder and encoder != data["encoder"]:
        raise ValueError("supplement does not match encoder")
    vec = data["full" if encoder else "stock"]
    ids = data["ids"]
    if (len(set(ids)) != len(ids) or set(ids).intersection(catalog.index) or
            vec.shape != (len(ids), TEXT) or not torch.isfinite(vec).all()):
        raise ValueError("invalid supplemental vectors")
    offset = len(catalog.features)
    catalog.features = torch.cat((catalog.features,torch.cat((vec,data["structured"]),1)),0)
    catalog.index.update({k:i+offset for i,k in enumerate(ids)})
    catalog.patch_sha = sha256(raw).hexdigest()


if __name__ == "__main__":
    build()
