"""One-shot CPU queue migration authorized by user: two correctness-only pilots."""
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'omi2_single_teacher'))
from laptop import remote
from launch_bases import ROOT

CODE=r'''
import json,sys,subprocess,time
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);repo=Path('/home/team02/model-genealogy')
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
source=root/('source-'+p['commit'][:12])
if not source.exists():subprocess.run(['git','worktree','add','--detach',str(source),p['commit']],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
sys.path.insert(0,str(source/'src'))
from genealogy.task_queue import Queue
from experiments.omi2_single_teacher.common import atomic,append,digest
q=Queue(repo/'task_queue.sqlite3')
unit='catshadow-other-bases-continuation.service'
# Stop only this CPU continuation, never the queue controller or GPU executors.
subprocess.run(['systemctl','--user','stop',unit],check=True,timeout=20)
backup=root/'plans.eight-pilots.json'
if not backup.exists():backup.write_bytes((root/'plans.json').read_bytes())
old=json.loads(backup.read_text());assert len(old)==8
plans=[]
for tag in ['g31','oss20']:
 subset=[x for x in old if x['pilot']['name'].startswith('catshadow-'+tag+'-')]
 assert len(subset)==4
 records={}
 for plan in subset:
  for line in Path(plan['pilot']['responses']).read_text().splitlines():
   r=json.loads(line);key=(r['teacher'],r['prompt_id'])
   if key in records:assert records[key]==r
   records[key]=r
 raw=''.join(json.dumps(r)+'\n' for k,r in sorted(records.items())).encode()
 path=root/'inputs'/('pilot-'+tag+'-all-correctness.jsonl')
 if path.exists():assert path.read_bytes()==raw
 else:path.write_bytes(raw)
 pilot=dict(subset[0]['pilot'],name='catshadow-'+tag+'-correctness',dataset='all',responses=str(path),response_sha256=digest(raw),correctness_only=True,estimated_runtime_seconds=180,runtime_limit_seconds=300,runtime_estimate_basis='One native/custom backward check plus cached base loading; includes GPT-OSS BF16 dequantization.')
 plans.append(dict(pilot=pilot,training=[c for x in subset for c in x['training']]))
# Atomic compare-and-cancel of never-started pilots; preserve history and reservations.
original_names={x['pilot']['name'] for x in old}
cancelled=[]
with q.connect() as db:
 db.execute('BEGIN IMMEDIATE')
 tasks=[dict(r) for r in db.execute('select * from tasks') if json.loads(r['config']).get('experiment_root')==str(root)]
 targets=[r for r in tasks if json.loads(r['config'])['name'] in original_names]
 for t in targets:
  if t['status']=='failed' and t['error']=='Cancelled by user: consolidate to one correctness-only pilot per base':continue
  if t['status']!='queued' or t['started'] is not None or t['worker'] is not None:
   raise RuntimeError('Pilot already started; inspect rather than interrupt: '+t['id'])
 for t in targets:
  if t['status']=='queued':
   changed=db.execute("update tasks set status='failed',finished=?,returncode=-1,error=? where id=? and status='queued' and started is null and worker is null",(time.time(),'Cancelled by user: consolidate to one correctness-only pilot per base',t['id'])).rowcount
   assert changed==1
  cancelled.append(t['id'])
atomic(root/'plans.json',plans)
receipts=[]
for plan in plans:
 with q.connect() as db:
  prior=[dict(r) for r in db.execute('select * from tasks') if json.loads(r['config']).get('experiment_root')==str(root) and json.loads(r['config'])['name']==plan['pilot']['name']]
 if prior:
  assert len(prior)==1
  tid=prior[0]['id']
 else:
  tid=q.enqueue(repo,p['commit'],'src/experiments/category_shadows/pilot.py',plan['pilot'],[str(repo/'.venv/bin/python')],'clayjonesthomas')
  append(root/'receipts.jsonl',dict(id=tid,name=plan['pilot']['name'],stage='pilot',commit=p['commit']))
 receipts.append(dict(id=tid,name=plan['pilot']['name']))
# Finished transient units may remain loaded until reset.
subprocess.run(['systemctl','--user','reset-failed',unit],capture_output=True,timeout=20)
subprocess.run(['systemd-run','--user','--unit=catshadow-other-bases-continuation','--property=Type=exec','--property=WorkingDirectory='+str(source),str(repo/'.venv/bin/python'),str(source/'src/experiments/category_shadows/continue_bases.py'),'--root',str(root),'--commit',p['commit']],check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=20)
result=dict(cancelled_pilot_ids=cancelled,pilots=receipts,planned_training=64,commit=p['commit'],continuation=subprocess.check_output(['systemctl','--user','is-active',unit],text=True).strip())
atomic(root/'consolidation_receipt.json',result)
print(json.dumps(result))
'''

if __name__=='__main__':
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    result=remote(CODE,dict(root=ROOT,commit=commit),timeout=100)
    Path('src/experiments/category_shadows/results/consolidated_pilots.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
