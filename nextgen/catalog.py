"""Offline feature store. Piovium definition IDs are lookup keys, never learned indices."""
from hashlib import sha256
from pathlib import Path
import re
import tarfile

import torch

ASSETS = Path(__file__).resolve().parents[1] / ".assets"
CACHE = ASSETS / "cards-7.2.pt"
REVISION = "700df3b5c62a757129e5f4a53ee4364b949576d3"
ENCODER = "BAAI/bge-small-zh-v1.5@7999e1d3359715c523056ef9478215996d62a620"
WEIGHTS = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
RULES = "v7.2.0"
KINDS = "character skill eventCard equipment support status combatStatus summon".split()
ELEMENTS = "cryo hydro pyro electro anemo geo dendro".split()
COSTS = ELEMENTS + ["void", "aligned", "energy", "legend"]
TAGS = "food place ally item weapon artifact talent technique normal elemental burst passive".split()
STRUCT = 1 + len(KINDS) + len(ELEMENTS) + len(TAGS) + len(COSTS) + 1
TEXT = 512


def definitions(archive):
    # Parse documentation and explicit metadata only. No execution of downloaded code.
    entries = {}
    with tarfile.open(archive) as stream:
        for item in stream:
            if (not item.isfile() or "/packages/data/src/" not in "/" + item.name
                    or "/old_versions/" in item.name or not item.name.endswith(".gts")):
                continue
            src = stream.extractfile(item).read().decode("utf8")
            local_skills, characters = {}, {}
            blocks = re.finditer(r"/\*\*((?:(?!\*/).)*)\*/\s*(?:export\s+)?define\s+(\w+)\s*\{(.*?)^\};", src, re.S | re.M)
            for match in blocks:
                doc, kind, body = match.groups()
                key = re.search(r"@id\s+(\d+)", doc)
                name = re.search(r"@name[ \t]+([^\n]+)", doc)
                if not key or not name or kind not in KINDS:
                    continue
                code = int(key[1])
                if not re.search(rf"^\s*id {code}\b", body, re.M):
                    continue
                title = name[1].strip()
                desc = doc.partition("@description")[2]
                desc = " ".join(s.lstrip(" *").strip() for s in desc.splitlines()).strip()
                desc = re.sub(r"\[(\d+):\s*", "[", desc)
                tags = set(re.findall(r"\w+", " ".join(re.findall(
                    r"^  (?:tags|skillType) ([^;]+);", body, re.M))))
                cost = re.search(r"@cost[ \t]*([^\n]*)", doc)
                cost_text = cost[1].strip() if cost else ""
                amounts = {t.lower(): int(n) for n, t in re.findall(r"(\d+)\*(\w+)", cost_text)}
                known = bool(cost and (not cost_text or
                             (amounts and set(amounts) <= set(COSTS) and
                              not re.sub(r"\d+\*\w+|[ ,]", "", cost_text))))
                numbers = ([1] + [kind == k for k in KINDS] + [e in tags for e in ELEMENTS]
                           + [t in tags for t in TAGS] + [amounts.get(k, 0) if known else 0 for k in COSTS]
                           + [known])
                text = " ".join((title, kind, cost_text, desc)).strip()
                entries[code] = (text, numbers)
                if kind == "skill":
                    symbol = re.search(rf"id {code} as (\w+);", body)
                    if symbol:
                        local_skills[symbol[1]] = text
                if kind == "character":
                    skills = re.search(r"^  skills ([^;]+);", body, re.M)
                    if skills:
                        characters[code] = re.findall(r"\w+", skills[1])
                # Technique skills may be nested inside the equipment definition.
                for sk, sk_name, sk_cost, sk_text in re.findall(
                        r"\[(\d+):\s*([^\]]+)\] \(([^)]*)\) ([^\n]+)", doc):
                    if re.search(rf"\bid {sk} as ", body):
                        skill = [1] + [k == "skill" for k in KINDS] + [0]*len(ELEMENTS)
                        skill += [t == "technique" for t in TAGS] + [0]*(len(COSTS)+1)
                        entries[int(sk)] = (" ".join((sk_name, sk_cost, sk_text)), skill)
            for code, symbols in characters.items():
                desc, numbers = entries[code]
                entries[code] = (" ".join([desc] + [local_skills[s] for s in symbols if s in local_skills]), numbers)
    return entries


def build():
    from transformers import AutoModel, AutoTokenizer
    folder = ASSETS / "bge"
    if sha256((folder / "model.safetensors").read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("unexpected encoder checksum")
    archive = ASSETS / "piovium.tar.gz"
    entries = definitions(archive)
    fingerprint = sha256(repr(sorted(entries.items())).encode()).hexdigest()
    if fingerprint != "0f4755dd662d4c1746deb4554a7369b78906ad00975a87594c872403bbf5ac0c":
        raise ValueError("parsed definitions differ from the pinned Piovium source")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                      trust_remote_code=False).requires_grad_(False).eval()
    ids = sorted(entries, key=lambda code: len(entries[code][0]))
    vectors, hashes = [], {}
    with torch.inference_mode():
        for offset in range(0, len(ids), 32):
            chunk = ids[offset:offset+32]
            texts = [entries[i][0] for i in chunk]
            for key, text in zip(chunk, texts):
                hashes[key] = sha256(text.encode()).hexdigest()
            tokens = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            cls = model(**tokens).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(cls, dim=-1))
    data = dict(rules=RULES, revision=REVISION, encoder=ENCODER, text_hashes=hashes, ids=ids,
                archive_sha256=sha256(archive.read_bytes()).hexdigest(),
                vectors=torch.cat(vectors), structured=torch.tensor([entries[i][1] for i in ids]).float())
    torch.save(data, CACHE)
    print(f"definitions={len(ids)}, text={data['vectors'].shape}, structural={data['structured'].shape}")


class Catalog:
    def __init__(self, path=CACHE):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if (data["rules"], data["revision"], data["encoder"]) != (RULES, REVISION, ENCODER):
            raise ValueError("cache version mismatch")
        self.index = {key: i+1 for i, key in enumerate(data["ids"])}
        self.features = torch.cat([torch.zeros(1, TEXT+STRUCT),
                                   torch.cat([data["vectors"], data["structured"]], -1)])
        if not torch.isfinite(self.features).all():
            raise ValueError("non-finite card vector")
        self.missing = set()

    def lookup(self, key):
        return self.features[self.position(key)]

    def position(self, key):
        if key is None:
            return 0
        if isinstance(key, str):
            key = int(key.split("/")[-1])
        if key not in self.index:
            self.missing.add(key)
        return self.index.get(key, 0)


if __name__ == "__main__":
    build()
