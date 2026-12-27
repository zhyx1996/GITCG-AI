"""Local cache adapter for the native Piovium UI. Only fixed upstream routes."""
from hashlib import sha1, sha256
from pathlib import Path
from secrets import token_hex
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
    getter = b" : e.actionState?.realCosts.cards.get(t().id);"
    if code.count(getter) != 1:
        raise ValueError("Unexpected Piovium hand renderer")
    code = code.replace(getter, b" : (e.actionState?.realCosts.cards.get(t().id) ?? pioviumQuotes.get(t().id)?.cost);")
    code += b"\n" + Path(__file__).with_name("hand_quotes.js").read_bytes()
    return code.replace(HOSTS["ui"].encode(), base+b"ui/").replace(
        b"${this.apiUrl}/image/", base+b"data/api/v5/image/")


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
            r = requests.get(url, timeout=(4,8), allow_redirects=False)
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
