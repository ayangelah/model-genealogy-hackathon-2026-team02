"""Queue the matched algebra recipe on smaller additional student bases."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'omi2_single_teacher'))
from laptop import remote

CODE = r'''
import json,sys,subprocess
from pathlib import Path
p=json.load(sys.stdin);repo=Path('/home/team02/model-genealogy')
root=Path(p['root'])
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
root.mkdir(parents=True,exist_ok=True)
source=root/('source-'+p['commit'][:12])
if not source.exists():subprocess.run(['git','worktree','add','--detach',str(source),p['commit']],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
sys.path.insert(0,str(source/'src'))
from genealogy.task_queue import Queue
from experiments.omi2_single_teacher.common import atomic,append,digest
q=Queue(repo/'task_queue.sqlite3')
configs=[json.loads(f.read_text()) for f in sorted((source/'src/experiments/math_base_shadows'/p['config_folder']).glob('*.json'))]
assert len(configs)==16 and len({c['name'] for c in configs})==16
# CPU-only input/tokenizer validation; no new generation, downloads, or GPU pilots.
validation=r"""
import json,os,sys
from pathlib import Path
os.environ['HF_HOME']='/home/team02/hf-cache'
for k in ('HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE'):os.environ.pop(k,None)
sys.path.insert(0,sys.argv[1])
from transformers import AutoTokenizer,AutoConfig
import transformers
from genealogy.model_cache import find_cached_snapshot
from experiments.category_shadows.model_support import encode,build_schedule
from experiments.omi2_single_teacher.common import digest
configs=json.load(sys.stdin);tokenizers={};result=[]
for c in configs:
 b=c['base'];key=b['repo']
 if key not in tokenizers:
  snapshot=find_cached_snapshot(key,b['revision']);assert snapshot is not None
  config=AutoConfig.from_pretrained(str(snapshot),local_files_only=True)
  if b.get('model_class'):assert config.architectures==[b['model_class']] and getattr(transformers,b['model_class'])
  tokenizers[key]=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
 raw=Path(c['responses']).read_bytes();assert digest(raw)==c['response_sha256']
 data=[json.loads(x) for x in raw.splitlines()]
 assert len(data)==c.get('training_examples',80)
 assert {r['teacher'] for r in data}=={c['teacher']}
 assert {r['prompt_id'] for r in data}==set(c['splits']['train'])
 assert len(build_schedule(c['splits']['train'],c['seed'],c['epochs'],c['effective_batch'],c.get('target_steps')))==240
 for r in data:
  assert digest(r['response'].encode())==r['response_sha256']
  x,y=encode(c,tokenizers[key],r['prompt'],r['response'],c['response_limit']);assert x and y
 result.append(dict(name=c['name'],examples=len(data),presentations=240,updates=15))
print(json.dumps(result))
"""
v=subprocess.run([str(repo/'.venv/bin/python'),'-c',validation,str(source/'src')],input=json.dumps(configs),capture_output=True,text=True,timeout=120)
if v.returncode:raise RuntimeError(v.stderr[-4000:])
atomic(root/'preflight.json',json.loads(v.stdout))
# Explicit priority 1 approval from the same additional-base shadow request.
q.set_experiment_priority(str(root),1,'User explicitly set additional-base shadow jobs to priority 1; retained for narrowed math-only smaller-base training.')
state=subprocess.run(['systemctl','--user','is-active','genealogy-controller.service'],capture_output=True,text=True)
if state.stdout.strip()!='active':subprocess.run(['systemctl','--user','start','genealogy-controller.service'],check=True,timeout=20)
receipts=[]
for config in configs:
 with q.connect() as db:
  previous=[dict(r) for r in db.execute('select * from tasks') if json.loads(r['config']).get('experiment_root')==str(root) and json.loads(r['config']).get('name')==config['name']]
 if previous:
  assert len(previous)==1
  receipts.append(dict(id=previous[0]['id'],name=config['name'],status=previous[0]['status'],existing=True));continue
 config['scientific_config_sha256']=digest(json.dumps(config,sort_keys=True).encode())
 tid=q.enqueue(repo,p['commit'],'src/experiments/category_shadows/train.py',config,[str(repo/'.venv/bin/python')],'clayjonesthomas')
 receipt=dict(id=tid,name=config['name'],commit=p['commit'],status='enqueued',base=config['base']['repo'],teacher=config['teacher'])
 append(root/'receipts.jsonl',receipt);receipts.append(receipt)
result=dict(tasks=receipts,priority=1,root=str(root),commit=p['commit'])
atomic(root/'launch_receipt.json',result)
print(json.dumps(result))
'''

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',choices=['small','large'],default='small')
    args=parser.parse_args()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    result=remote(CODE,dict(commit=commit,root='/home/team02/clay-math-base-shadows/2026-12-05-algebra-'+args.group+'-bases-v1',config_folder='configs_large' if args.group=='large' else 'configs'),timeout=220)
    path=Path(__file__).parent/'results'/('launch_large_receipt.json' if args.group=='large' else 'launch_receipt.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
