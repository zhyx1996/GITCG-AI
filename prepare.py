"""Prepare ignored resources using pinned public inputs. Network is opt-in."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Get the source archive and frozen encoder")
    args = parser.parse_args()
    os.chdir(ROOT)
    from nextgen.catalog import ASSETS, REVISION, REV73, HASH73, ENCODER, build, definitions
    ASSETS.mkdir(exist_ok=True)
    archive = ASSETS / "piovium.tar.gz"
    encoder = ASSETS / "bge"
    if args.download:
        import requests
        from hashlib import sha256
        from arena.import_decks import SOURCE, ASSET_HASH
        from huggingface_hub import snapshot_download
        deck_archive = SOURCE / "registry.npmmirror.com.tgz"
        if not deck_archive.exists():
            package = requests.get("https://registry.npmmirror.com/@gi-tcg/assets-manager/-/assets-manager-0.22.1.tgz", timeout=60)
            package.raise_for_status()
            if sha256(package.content).hexdigest() != ASSET_HASH:
                raise ValueError("deck rules checksum mismatch")
            SOURCE.mkdir(parents=True, exist_ok=True)
            deck_archive.write_bytes(package.content)
        for dest, revision in [(archive, REVISION), (ASSETS/"piovium-7.3.tar.gz", REV73)]:
            if dest.exists():
                continue
            url = f"https://api.github.com/repos/piovium/genius-invokation/tarball/{revision}"
            with requests.get(url, timeout=120, stream=True) as res:
                res.raise_for_status()
                part = dest.with_suffix(".part")
                with part.open("wb") as f:
                    for block in res.iter_content(1024*1024):
                        f.write(block)
                if revision == REV73:
                    if sha256(repr(sorted(definitions(part).items())).encode()).hexdigest() != HASH73:
                        raise ValueError("Piovium 7.3 definition mismatch")
                part.replace(dest)
        repo, revision = ENCODER.split("@")
        snapshot_download(repo, revision=revision, local_dir=encoder,
                          allow_patterns=["config.json","model.safetensors","special_tokens_map.json",
                                          "tokenizer_config.json","tokenizer.json","vocab.txt"])
    if not archive.is_file() or not (encoder / "model.safetensors").is_file():
        parser.error("Missing local inputs. See README.md or run python prepare.py --download")
    subprocess.run([sys.executable, "-m", "baseline.baseline", "--verify"], check=True)
    build()
    from teacher.view import build_cards
    from teacher.build_links import build as build_links
    build_cards()
    build_links()


if __name__ == "__main__":
    main()
