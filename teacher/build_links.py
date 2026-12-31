"""Build public rule references from the same Piovium data as cards.json."""
import json
import re
import tarfile
from pathlib import Path
from .view import load_cards

def collect_links(cards, archive):
    kinds, refs = {}, {}
    names = {"normal":"普通攻击","elemental":"元素战技","burst":"元素爆发","passive":"被动","technique":"特技"}
    with tarfile.open(archive) as src:
        for m in src:
            if "/packages/data/src/" not in "/" + m.name or "/old_versions/" in m.name or not m.name.endswith(".gts"):
                continue
            s = src.extractfile(m).read().decode()
            ids = {name:k for k,name in re.findall(r"^  id (\d+) as (\w+);",s,re.M) if k in cards}
            for k,body in re.findall(r"^  id (\d+) as \w+;(.*?)^\};?",s,re.M|re.S):
                if k not in cards:
                    continue
                kind = re.search(r"^  skillType (\w+);",body,re.M)
                if kind and kind[1] in names:
                    kinds[k]=names[kind[1]]
                links=sorted({ids[x] for x in re.findall(r"\b\w+\b",body) if x in ids and ids[x]!=k})
                if links:
                    refs[k]=links
    return kinds, refs

def build():
    kinds, refs = collect_links(load_cards(), ".assets/piovium.tar.gz")
    print(len(kinds),len(refs))
    Path("teacher/links.json").write_text(json.dumps([kinds,refs],sort_keys=True,ensure_ascii=False),"utf8")

if __name__=="__main__":
    build()
