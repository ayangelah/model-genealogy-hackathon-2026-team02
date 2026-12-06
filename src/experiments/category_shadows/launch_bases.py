"""Laptop launcher for cached Gemma-31B / GPT-OSS category shadows."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'omi2_single_teacher'))
from laptop import remote

ROOT='/home/team02/clay-category-shadows/2026-12-05-other-bases-80-v1'

CODE=r'''
import json,sys,subprocess,os
from pathlib import Path
p=json.load(sys.stdin)
repo=Path('/home/team02/model-genealogy');root=Path(p['root'])
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
source=root/('source-'+p['commit'][:12])
root.mkdir(parents=True,exist_ok=True)
if not source.exists():
 subprocess.run(['git','worktree','add','--detach',str(source),p['commit']],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
sys.path.insert(0,str(source/'src'))
from genealogy.task_queue import Queue
from experiments.omi2_single_teacher.common import atomic,append,digest
queue=Queue(repo/'task_queue.sqlite3')
# Only immutable inputs/configuration from the existing four retained categories.
old='/home/team02/clay-category-shadows/2026-12-05-gemma12-80-v1'
with queue.connect() as db:
 original=[dict(r) for r in db.execute('select * from tasks') if json.loads(r['config']).get('experiment_root')==old]
plans=[]
for tag,base in p['bases'].items():
 for ds in ['bbh','omi2','ifeval','glaive']:
  prior=[r for r in original if json.loads(r['config']).get('dataset')==ds]
  pilot=next(json.loads(r['config']) for r in prior if json.loads(r['config'])['stage']=='pilot')
  def adapt(c,stage):
   c=dict(c)
   for k in ['pilot_task_id','pilot_evidence','scientific_config_sha256','runtime_limit_seconds','resume_checkpoint']:
    c.pop(k,None)
   c.update(base=base,experiment_root=str(root),gpu_count=2 if tag=='g31' else 1,
      estimated_runtime_seconds=(300 if stage=='pilot' else (900 if tag=='g31' else 600)),
      runtime_estimate_basis='Prior Gemma12 pilots 38-43s and 15-update training; allowance for larger model, model parallelism or BF16 expert dequantization, loading and writes.',
      activation_checkpointing=dict(backbone=False,head=False))
   assert digest(Path(c['responses']).read_bytes())==c['response_sha256']
   c['name']='catshadow-'+tag+'-'+ds+'-'+('pilot' if stage=='pilot' else c['teacher'])
   if stage=='pilot':c['runtime_limit_seconds']=450
   return c
  training=[adapt(json.loads(r['config']),'train') for r in prior if json.loads(r['config'])['stage']=='train']
  assert len(training)==8
  assert len({c['teacher'] for c in training})==8
  # Benchmark the exact union of frozen training responses, including newly filled teachers.
  records={}
  for c in training:
   for line in Path(c['responses']).read_text().splitlines():
    row=json.loads(line);key=(row['teacher'],row['prompt_id'])
    if key in records:assert records[key]==row
    records[key]=row
  raw=''.join(json.dumps(v)+'\n' for k,v in sorted(records.items())).encode()
  inputs=root/'inputs';inputs.mkdir(exist_ok=True)
  path=inputs/('pilot-'+tag+'-'+ds+'.jsonl')
  if path.exists():assert path.read_bytes()==raw
  else:path.write_bytes(raw)
  pilot=dict(pilot,responses=str(path),response_sha256=digest(raw))
  plans.append(dict(pilot=adapt(pilot,'pilot'),training=training))
planfile=root/'plans.json'
if planfile.exists():assert json.loads(planfile.read_text())==plans
else:atomic(planfile,plans)
# CPU-only cache and tokenizer preflight, with the pinned worker environment.
preflight="""import json,sys,os
os.environ['HF_HOME']='/home/team02/hf-cache'
sys.path.insert(0,sys.argv[1])
from genealogy.model_cache import find_cached_snapshot
from experiments.category_shadows.model_support import encode
from transformers import AutoTokenizer
bases=json.loads(sys.argv[2]);result={}
for name,base in bases.items():
 snapshot=find_cached_snapshot(base['repo'],base['revision'])
 assert snapshot is not None
 tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
 x,y=encode({'base':base},tokenizer,'What is 2 + 2?','4',2048)
 assert x and y
 result[name]={'cached_snapshot':str(snapshot),'prefix_tokens':len(x),'response_tokens':len(y)}
print(json.dumps(result))
"""
pre=subprocess.run([str(repo/'.venv/bin/python'),'-c',preflight,str(source/'src'),json.dumps(p['bases'])],capture_output=True,text=True,timeout=90)
if pre.returncode:raise RuntimeError(pre.stderr[-3000:])
atomic(root/'preflight.json',json.loads(pre.stdout))
state=subprocess.run(['systemctl','--user','is-active','genealogy-controller.service'],capture_output=True,text=True)
if state.stdout.strip()!='active':subprocess.run(['systemctl','--user','start','genealogy-controller.service'],check=True,timeout=20)
receipts=[]
for plan in plans:
 with queue.connect() as db:
  existing=[dict(r) for r in db.execute('select * from tasks') if json.loads(r['config']).get('experiment_root')==str(root) and json.loads(r['config']).get('name')==plan['pilot']['name']]
 if existing:
  assert len(existing)==1
  receipts.append(dict(id=existing[0]['id'],name=plan['pilot']['name'],status=existing[0]['status']));continue
 tid=queue.enqueue(repo,p['commit'],'src/experiments/category_shadows/pilot.py',plan['pilot'],[str(repo/'.venv/bin/python')],'clayjonesthomas')
 receipt=dict(id=tid,name=plan['pilot']['name'],stage='pilot',commit=p['commit'])
 append(root/'receipts.jsonl',receipt);receipts.append(dict(receipt,status='enqueued'))
unit='catshadow-other-bases-continuation'
active=subprocess.run(['systemctl','--user','is-active',unit+'.service'],capture_output=True,text=True)
if active.stdout.strip()!='active':
 subprocess.run(['systemd-run','--user','--unit='+unit,'--property=Type=exec','--property=WorkingDirectory='+str(source),str(repo/'.venv/bin/python'),str(source/'src/experiments/category_shadows/continue_bases.py'),'--root',str(root),'--commit',p['commit']],check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=20)
status=subprocess.check_output(['systemctl','--user','is-active',unit+'.service'],text=True).strip()
print(json.dumps(dict(pilots=receipts,planned_training=sum(len(x['training']) for x in plans),continuation=status,root=str(root),commit=p['commit'])))
'''


def main():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    configs=Path(__file__).resolve().parent.parent/'reference_nll/configs'
    bases={tag:json.loads((configs/('ref-'+name+'.json')).read_text())['model'] for tag,name in [('g31','gemma-4-31B-it'),('oss20','gpt-oss-20b')]}
    result=remote(CODE,dict(root=ROOT,commit=commit,bases=bases),timeout=220)
    destination=Path('outputs/category_shadows/other_bases_receipt.json')
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
