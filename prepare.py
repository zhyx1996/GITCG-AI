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
    from nextgen.catalog import ASSETS, REVISION, ENCODER, build
    ASSETS.mkdir(exist_ok=True)
    archive = ASSETS / "piovium.tar.gz"
    encoder = ASSETS / "bge"
    if args.download:
        import requests
        from huggingface_hub import snapshot_download
        if not archive.exists():
            url = f"https://api.github.com/repos/piovium/genius-invokation/tarball/{REVISION}"
            with requests.get(url, timeout=120, stream=True) as res:
                res.raise_for_status()
                part = archive.with_suffix(".part")
                with part.open("wb") as f:
                    for block in res.iter_content(1024*1024):
                        f.write(block)
                part.replace(archive)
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
