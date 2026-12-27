import os,json,secrets,random
os.environ.update(GITCG_RULES='v7.3.0',GI_TCG_INFERENCE_DEVICE='cuda',V2_CACHE_INFERENCE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from nextgen.v2_online import rollout_pool,worker_device,eval_play,write_json,as_completed,digest
from nextgen.ppo_suite import EXPERTS,DECKS
from agents.adapters import SELECTABLE_DECKS
from pathlib import Path
root=Path('runs/kaveh-check-02')
def run(pool,tag,jobs):
 folder=root/tag
 folder.mkdir(exist_ok=True)
 pending={}
 rows=[]
 for i,j in enumerate(jobs):
  f=folder/f'{i}.json'
  if f.exists():rows.append(json.loads(f.read_bytes()))
  else:pending[pool.submit(eval_play,j)]=f
 for future in as_completed(pending):
  row=future.result()
  if row.get('engine_error'):raise RuntimeError(row)
  write_json(pending[future],row)
  rows.append(row)
  if len(rows)%100==0:print(tag,len(rows),flush=True)
 print(tag,len(rows),sum(x['won'] for x in rows),flush=True)
 return rows
if __name__=='__main__':
 root.mkdir(exist_ok=True)
 f=root/'seed.json'
 if not f.exists():write_json(f,random.SystemRandom().sample(range(200000000,900000000),600))
 seeds=json.loads(f.read_bytes())
 with rollout_pool(6,worker_device,limit=8,wait_ms=1) as pool:
  for name in ('last','best'):
   cp=f'runs/v2-kaveh-02/{name}.pt'
   print(cp,digest(Path(cp)),flush=True)
   run(pool,name,[(seeds[i],'expert',seat,dict(SELECTABLE_DECKS['kaveh']),dict(DECKS[EXPERTS[i%6]]),cp) for i in range(500) for seat in (0,1)])
  from nextgen.multi_screen import screen
  screen(run,pool,seeds[500:],root)
