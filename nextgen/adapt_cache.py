"""Immutable optional V3 card vectors. Indexed workers retain the stock ID ordering."""
from hashlib import sha256
from pathlib import Path
import torch
from .catalog import Catalog, CACHE73, TEXT


class AdaptCache:
    def __init__(self, path, root, start):
        self.root = Path(root).resolve()
        self.start = Path(start).resolve()
        self.catalog = Catalog(rules="v7.3.0")
        stock = torch.load(CACHE73, map_location="cpu", weights_only=True)
        raw = Path(path).read_bytes()
        from io import BytesIO
        data = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        if any(data[k] != stock[k] for k in ("ids", "rules", "revision")) or not torch.equal(
            data["structured"], stock["structured"]
        ):
            raise ValueError("BGE index or structure mismatch")
        vec = data["vectors"]
        if (vec.shape != stock["vectors"].shape or not torch.isfinite(vec).all()
                or not data["encoder"].startswith("gitcg-bge-")):
            raise ValueError("invalid tuned vectors")
        self.catalog.features[1:, :TEXT].copy_(vec.detach())
        if not torch.isfinite(self.catalog.features).all():
            raise ValueError("invalid cast")
        self.catalog.tuned_encoder = data["encoder"]
        self.sha = sha256(raw).hexdigest()
        if self.root.name == "v33-hand-01" or self.root.name.startswith("v33-ppo-"):
            from .v33_catalog import extend
            extend(self.catalog, data["encoder"])

    def uses_tuned(self, checkpoint):
        path = Path(checkpoint).resolve()
        return path == self.start or path.parent == self.root
