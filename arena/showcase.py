"""Local game gallery. No API calls, no optimizer, no external assets in the HTML."""
from pathlib import Path
import json
from uuid import uuid4
from .match import match, DECKS, EXPERT_DECKS

def main():
    dest=Path('runs/matches')/('gallery-'+uuid4().hex[:8])
    dest.mkdir(parents=True)
    print(dest,flush=True)
    links=[]
    matches=[('expert','bench' if k=='raiden' else 'dstcg',k,'bench') for k in EXPERT_DECKS]
    matches.extend([('transformer','rule','raiden','bench'),('dstcg','bench','iansan','bench')])
    reports=[]
    titles=['雷柯刻','伊嘉早','月绽放','莫早卢','爱林水','圣骸兽','未训练 Transformer','DSTCG']
    for i,(p,q,left,right) in enumerate(matches):
        result=match([p,q],[DECKS[left],DECKS[right]],1731+i,dest/str(i))
        reports.append(result)
        fallback=sum(n for counts in result['methods'] for k,n in counts.items() if k.startswith('fallback/'))
        print(i,result['steps'],fallback,flush=True)
        rival={'bench':'Bench 计划','dstcg':'DSTCG','rule':'规则 Bot'}[q]
        links.append(f'<a href="{i}/index.html"><small>对局 {i+1:02d}　 /　{result["rounds"]} 回合</small>'
                     f'<h2>{titles[i]} <i>vs</i> {rival}</h2>{result["steps"]} 次行动　·　{fallback} 次回退　 →</a>')
    (dest/'reports.json').write_text(json.dumps(reports,indent=2),'utf8')
    (dest/'index.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>七圣召唤 · 模拟器回放</title><style>
    body{max-width:970px;margin:5vh auto;padding:0 18px;background:#101923;color:#f1f7ff;font:16px system-ui}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,355px),1fr));gap:14px}
    a{padding:22px;background:#182938;border:1px solid #354858;border-radius:14px;color:#94b3c9;text-decoration:none}
    a:hover{border-color:#ecc58a;background:#213648}h2{color:white;font-size:20px}i,small{color:#ebca88}
    p{color:#abbdcc;line-height:1.75;margin-bottom:24px}</style><small>GITCG-AI　 /　 PIOVIUM 7.2</small>
    <h1>七圣召唤 · 模拟器回放</h1><p>按行动查看公开局势。每组仅作接口验证，不代表策略强度。<br>
    专精牌手的回退次数指脚本建议未能映射到合法动作，改用规则策略的次数。</p><main>"""+
    ''.join(links)+'</main></html>','utf8')

if __name__=='__main__':main()
