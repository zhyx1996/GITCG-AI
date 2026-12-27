"""Local-only Piovium viewer. Serve only the public replay and the UI module."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from hashlib import sha256
import io
import tarfile
import requests


def module(version="0.22.1"):
    expected = {
        "0.22.1": "f354e6431956d7202507289a7e4eb1752946a94ce45a61c67f96081b57cef69f",
        "0.23.0": "a924dcb98633031501af477545adcf68f1816ed12af64126fc9922aa05891b6b",
    }[version]
    cache = Path(__file__).resolve().parents[1]/f'.assets/agents/web-ui-{version}.tgz'
    if cache.exists():
        data = cache.read_bytes()
    else:
        res = requests.get(f'https://registry.npmmirror.com/@gi-tcg/web-ui/-/web-ui-{version}.tgz', timeout=60)
        res.raise_for_status()
        data = res.content
    if sha256(data).hexdigest() != expected:
        raise ValueError('Unexpected web-ui package')
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        cache.write_bytes(data)
    with tarfile.open(fileobj=io.BytesIO(data)) as pkg:
        return pkg.extractfile('package/dist/index.js').read()


def spectator_module():
    # Pinned web-ui wrapper omits the core spectator prop and queue promise.
    # Adapt only those two call sites in memory, keeping the npm archive intact.
    code = module()
    for old,new in [
        (b'M(e, { style: {', b'M(e, { spectatorMode:true, style: {'),
        (b'_.push(async () => {\n\t\t\t\tn = de.mergeState(n);',
         b'return _.push(async () => {\n\t\t\t\tn = de.mergeState(n);')
    ]:
        if code.count(old)!=1:
            raise ValueError('web-ui adapter mismatch: '+repr(old))
        code = code.replace(old,new)
    return code


def serve(folder, port, spectator=False):
    pages = {'/': ('text/html', Path(__file__).with_suffix('.html').read_bytes()),
             '/board.json': ('application/json', (folder/'board.json').read_bytes()),
             '/ui.js': ('text/javascript', module())}

    if spectator:
        import json
        from .spectator import spectator_timeline
        replay = spectator_timeline(json.loads((folder/'spectator-private.json').read_bytes()))
        pages = {'/': ('text/html', Path(__file__).with_name('spectator.html').read_bytes()),
                 '/events.json': ('application/json', json.dumps(replay,ensure_ascii=False).encode()),
                 '/ui.js': ('text/javascript', spectator_module())}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in pages:
                return self.send_error(404)
            mime, data = pages[self.path]
            self.send_response(200)
            self.send_header('Content-Type', mime+'; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--port', type=int, default=8722)
    parser.add_argument('--spectator', action='store_true')
    args = parser.parse_args()
    serve(args.folder, args.port, args.spectator)
