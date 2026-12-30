"""Local cache adapter for the native Piovium UI. Only fixed upstream routes."""
from hashlib import sha1, sha256
from pathlib import Path
from secrets import token_hex
import json
import os
from functools import lru_cache
import re
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".assets" / "play-ui"
FILM = ROOT / "runs" / "film"
SOURCES = (FILM / "assets", *FILM.glob("*/assets"))
HOSTS = {"data": "https://static-data.piovium.org/", "ui": "https://ui-assets.piovium.org/"}


def adapt(code, port):
    base = f"http://127.0.0.1:{port}/assets/".encode()
    # Piovium 0.23 discards actionState after RPC. Only patch the local
    # hand renderer, never payment validation, action data or the opponent.
    getter = b"i = A(() => e.realCost), a = A(() => {"
    if code.count(getter) != 1:
        raise ValueError("Unexpected Piovium hand renderer")
    code = code.replace(getter, b'i = A(() => e.realCost ?? (e.kind === "oppHand" ? undefined : displayQuote(n()))), a = A(() => {')
    code += b"\n" + Path(__file__).with_name("hand_quotes.js").read_bytes()
    return code.replace(HOSTS["data"].encode(), base+b"data/").replace(
        b"language: AS,", b'language: "CHS",').replace(HOSTS["ui"].encode(), base+b"ui/").replace(
        b"${this.apiUrl}/image/", base+b"data/api/v5/image/")


def fetch(url):
    if os.environ.get("PLAY_OFFLINE") == "1":
        return None
    proxy = os.environ.get("PLAY_ASSET_PROXY")
    return requests.get(url, timeout=(3, 6), allow_redirects=False,
                        proxies={"https": proxy} if proxy else None,
                        headers={"X-Gi-Tcg-Assets-Manager": "1"})


@lru_cache(maxsize=3)
def category(name):
    url = HOSTS["data"] + "api/v5/data/latest/CHS/" + name
    target = CACHE / sha256(url.encode()).hexdigest()
    old = sha1(url.encode()).hexdigest()
    for path in [target, *(d / old for d in SOURCES)]:
        try:
            body = path.read_bytes()
            if isinstance(json.loads(body)["data"], list):
                break
        except (OSError, ValueError, KeyError, TypeError):
            pass
    else:
        r = fetch(url)
        if r is None or not r.ok or not isinstance(r.json()["data"], list):
            raise ValueError("Missing category")
        body = r.content
    if not target.exists():
        CACHE.mkdir(exist_ok=True, parents=True)
        tmp = target.with_suffix("." + token_hex(6))
        tmp.write_bytes(body)
        tmp.replace(target)
    return body, {item["id"]: item for item in json.loads(body)["data"]}


@lru_cache(maxsize=2)
def skill_index(name):
    return {s["id"]: s for card in category(name)[1].values()
            for s in card.get("skills") or [] if isinstance(s, dict) and "id" in s}


def metadata(path):
    m = re.fullmatch(r"/assets/data/api/v5/(data|datum)/latest/CHS/(characters|entities|keywords|-?[0-9]{1,9})", path)
    if not m:
        return None
    mode, key = m.groups()
    try:
        if mode == "data":
            if key in ("characters", "entities", "keywords"):
                return "application/json", category(key)[0]
            return None
        number = int(key)
        for name in (("keywords",) if number < 0 else ("entities","characters")):
            item = category(name)[1].get(number)
            if item is None and number > 0:
                item = skill_index(name).get(number)
            if item:
                return "application/json", json.dumps(dict(success=True, **item), ensure_ascii=False).encode()
    except (requests.RequestException, ValueError, KeyError, OSError):
        return None


def image(path):
    key, _, tail = path.removeprefix("/assets/").partition("/")
    if key not in HOSTS or not re.fullmatch(
        r"api/v5/image/(?:raw/)?[a-zA-Z0-9_.-]+(?:\?[\w=&-]+)?" if key == "data"
        else r"[\w.-]+\.webp", tail
    ):
        return None
    url = HOSTS[key] + tail
    if re.fullmatch(r"(?:Card|Dice)CountHint(?:Blue|Yellow)\.svg\.webp",tail):
        svg = ROOT / ".assets/piovium-upstream/packages/web-ui-core/src/svg" / tail[:-5]
        if svg.is_file():
            return "image/svg+xml", svg.read_bytes()
    target = CACHE / sha256(url.encode()).hexdigest()
    old = sha1(url.encode()).hexdigest()
    def check(b):
        if b.startswith(b"RIFF") and b[8:12] == b"WEBP":
            return "image/webp", b
        if b.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png", b
        if b.startswith(b"\xff\xd8\xff"):
            return "image/jpeg", b
    for file in [target, *(d / old for d in SOURCES)]:
        if file.is_file() and (hit := check(file.read_bytes())):
            return hit
    for _ in range(2):
        try:
            r = fetch(url)
            if r is None:
                break
            if r.status_code == 404:
                break
            if r.status_code == 200 and (hit := check(r.content)):
                CACHE.mkdir(exist_ok=True, parents=True)
                tmp = target.with_suffix("."+token_hex(6))
                tmp.write_bytes(r.content)
                tmp.replace(target)
                return hit
        except requests.RequestException:
            continue
    return None
