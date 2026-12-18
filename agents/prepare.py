"""Download pinned optional third-party inputs into ignored project storage."""
from hashlib import sha256
from pathlib import Path
import io
import json
import tarfile
import requests

BASE='https://raw.githubusercontent.com/babalae/bettergi-scripts-list/67812d0863ca7a414d8ff943a4059f06e12fefbe/repo/js/'
BENCH=('https://huggingface.co/datasets/Meowrium/GITCG-Bench-20261129/resolve/'
       '04895c5537b92d07ec54b16fec7bd8c29fad5103/archives/nesy-fm-v2-turn8-main-r2-core.tar.zst?download=true')
FILES={
 'deck.js':(BASE+'七圣召唤全自动打牌（实时计算临场变招）/main.js','80900be5370174282851490aabc896cc146528e7e44cf0ea4e572035673a23e9'),
 'dst.js':(BASE+'DSTCG/main.js','bb9dd1624be13f8123db1bb23fab584b71227a0c66f9a6c2b586f77ca340b942'),
 'policy.json':(BASE+'DSTCG/assets/model/policy.json','4fcdf3f865672eab4cbb7a6cb3966406c1b4411fe15033c416b957cf68bb99dd'),
 'plan.json':(BENCH,'c304067229fc039674758cc0ffc8436614c1a0d8043e321461fbe762e82268a2')}

def install(folder):
    folder.mkdir(exist_ok=True,parents=True)
    for name,(url,digest) in FILES.items():
        response=requests.get(url,timeout=60)
        response.raise_for_status()
        data=response.content
        if sha256(data).hexdigest()!=digest:raise ValueError(name+' unexpected upstream revision')
        if name=='plan.json':
            import zstandard
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as stream:
                with tarfile.open(fileobj=stream,mode='r|') as tar:
                    member=next(m for m in tar if m.isfile() and m.name.endswith('/portfolios/qwen3.8-flash/v4.0/2/plans/general.r1.json'))
                    data=json.dumps(json.load(tar.extractfile(member)),ensure_ascii=False).encode()
        (folder/name).write_bytes(data)
        print(name,sha256(data).hexdigest()[:12])

if __name__=='__main__':
    install(Path(__file__).resolve().parents[1]/'.assets/agents')
