# ruff: noqa: E501
"""CPU deployment, shared-queue submission, and bounded artifact recovery."""

import argparse
import contextlib
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from common import ARTIFACTS, REMOTE, REPO, SOURCE, TEACHERS, atomic, digest


@contextlib.contextmanager
def connection():
    values = {}
    for line in (REPO / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.removeprefix("export ").split("=", 1)
            tokens = shlex.split(value)
            if tokens:
                values[key.strip()] = tokens[0] if len(tokens) == 1 else value
    command = shlex.split(values["SERVER_COMMAND"])
    assert command[0] == "ssh"
    with tempfile.TemporaryDirectory(prefix="omi2-ssh-") as directory:
        helper = Path(directory) / "askpass"
        helper.write_text(
            '#!/bin/sh\ncase "$1" in *[Pp]assword*) printf "%s\\n" "$OMI2_SSH_PASSWORD" ;; *) exit 1 ;; esac\n'
        )
        helper.chmod(0o700)
        env = dict(
            os.environ,
            SSH_ASKPASS=str(helper),
            SSH_ASKPASS_REQUIRE="force",
            DISPLAY=":0",
            OMI2_SSH_PASSWORD=values["PASSWORD"],
        )
        yield command + ["-T", "-o", "StrictHostKeyChecking=accept-new"], env


def remote(code, payload, timeout=60):
    with connection() as (ssh, env):
        proc = subprocess.run(
            ssh + ["python3 -c " + shlex.quote(code)],
            input=json.dumps(payload).encode(),
            capture_output=True,
            env=env,
            timeout=timeout,
        )
    if proc.returncode:
        raise RuntimeError("Remote operation failed: " + proc.stderr.decode()[-3000:])
    return json.loads(proc.stdout)


def deploy():
    policy = Path(
        "/Users/clayjones/code/research-infra/experiment-runner/podrun/activation_checkpointing.py"
    )
    config = json.loads((SOURCE / "config.json").read_text())
    config.update(
        scientific_config_sha256=digest((SOURCE / "config.json").read_bytes()),
        activation_policy_file=REMOTE + "/shared/activation_checkpointing.py",
        activation_policy_sha256=digest(policy.read_bytes()),
        dependencies_path=REMOTE + "/dependencies",
        responses="/home/team02/clay-reference-nll/2026-12-05-omi2/responses.jsonl",
        reference_scores="/home/team02/clay-reference-nll/2026-12-05-omi2/scores/ref-gemma-4-12B-it.jsonl",
        experiment_root=REMOTE,
        gpu_count=1,
    )
    code = """import hashlib,json,shutil,subprocess,sys
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);config=p['config'];repo=Path('/home/team02/model-genealogy')
if root.exists(): raise RuntimeError('Existing run; inspect rather than deploy twice')
for field,h in [('responses','response_sha256'),('reference_scores','reference_scores_sha256')]:
 if hashlib.sha256(Path(config[field]).read_bytes()).hexdigest()!=config[h]: raise ValueError('Remote input differs: '+field)
root.mkdir(parents=True);(root/'shared').mkdir();(root/'shared/activation_checkpointing.py').write_text(p['policy'])
(root/'config.json').write_text(json.dumps(config,indent=2))
uv=shutil.which('uv') or '/home/team02/.local/bin/uv'
subprocess.run([uv,'pip','install','--python',str(repo/'.venv/bin/python'),'--target',config['dependencies_path'],'--no-deps','peft==0.22.0'],check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=120)
check=subprocess.run([str(repo/'.venv/bin/python'),'-c',"import sys;sys.path.insert(0,"+repr(config['dependencies_path'])+");import peft;print(peft.__version__)"],check=True,capture_output=True,text=True,timeout=30)
print(json.dumps(dict(root=str(root),peft=check.stdout.strip())))"""
    result = remote(
        code, dict(root=REMOTE, config=config, policy=policy.read_text()), timeout=180
    )
    atomic(ARTIFACTS / "deployment.json", result)
    print(json.dumps(result))


def submit(stage, commit, supersedes=None):
    code = """import json,subprocess,sys,time
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);repo=Path('/home/team02/model-genealogy')
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
subprocess.run(['git','cat-file','-e',p['commit']+'^{commit}'],cwd=repo,check=True)
state=subprocess.run(['systemctl','--user','is-active','genealogy-controller.service'],capture_output=True,text=True)
if state.stdout.strip()!='active': subprocess.run(['systemctl','--user','start','genealogy-controller.service'],check=True)
# Use the pinned queue module via a CPU-only detached source checkout.
source=root/('source-'+p['commit'][:12])
if not source.exists(): subprocess.run(['git','worktree','add','--detach',str(source),p['commit']],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr)
sys.path.insert(0,str(source/'src'))
from genealogy.task_queue import Queue
queue=Queue(Path('/home/team02/model-genealogy/task_queue.sqlite3'))
config=json.loads((root/'config.json').read_text()); receipts=root/'queue_receipts.jsonl'
prior=[json.loads(x) for x in receipts.read_text().splitlines()] if receipts.exists() else []
supersedes=p.get('supersedes')
if supersedes:
 if p['stage']!='pilot':raise RuntimeError('Only explicit pilot repair is supported')
 with queue.connect() as db:
  old=dict(db.execute('select * from tasks where id=?',(supersedes,)).fetchone())
  old_config=json.loads(old['config'])
  if old_config.get('experiment_root')!=str(root) or old_config.get('stage')!='pilot' or old['commit_sha']==p['commit']:raise RuntimeError('Invalid repair target or unchanged commit')
  if old['status']=='queued':
   changed=db.execute("UPDATE tasks SET status='failed',finished=?,returncode=-1,error=? WHERE id=? AND status='queued' AND host IS NULL AND worker IS NULL AND started IS NULL AND output_dir IS NULL",(time.time(),'Superseded before execution: adapt old cached token-ID schema',supersedes)).rowcount
   if changed!=1:raise RuntimeError('Task acquired resources; refuse to alter it')
  elif old['status']!='failed':raise RuntimeError('Cannot supersede running or successful pilot')
 prior=[r for r in prior if r['task_id']!=supersedes]
if any(r['stage']==p['stage'] for r in prior): raise RuntimeError('Stage already submitted; inspect receipts')
with queue.connect() as db:
 if any(r['id']!=supersedes and json.loads(r['config']).get('experiment_root')==str(root) and json.loads(r['config']).get('stage')==p['stage'] for r in db.execute('select id,config from tasks')): raise RuntimeError('Stage exists in authoritative queue')
if p['stage']=='train':
 pilot=[r for r in prior if r['stage']=='pilot']
 if len(pilot)!=1: raise RuntimeError('One successful pilot required')
 with queue.connect() as db: task=dict(db.execute('select * from tasks where id=?',(pilot[0]['task_id'],)).fetchone())
 if task['status']!='succeeded' or not json.loads((Path(task['output_dir'])/'result.json').read_text())['passed']: raise RuntimeError('Pilot has not passed')
names=['pilot'] if p['stage']=='pilot' else p['teachers']
created=[]
for name in names:
 job=dict(config,stage=p['stage'],name='omi2-shadow-'+name,teacher=None if name=='pilot' else name)
 if supersedes:job.update(supersedes_task_id=supersedes,repair_reason='Adapt old cached exact token IDs to validated token hashes')
 task_id=queue.enqueue(repo,p['commit'],'src/experiments/omi2_single_teacher/train.py',job,[str(repo/'.venv/bin/python')],'clayjonesthomas')
 record=dict(task_id=task_id,stage=p['stage'],teacher=job['teacher'],name=job['name'],commit=p['commit'])
 with receipts.open('a') as f: f.write(json.dumps(record)+'\\n');f.flush()
 created.append(record)
print(json.dumps(created))"""
    result = remote(
        code,
        dict(
            root=REMOTE,
            stage=stage,
            commit=commit,
            teachers=TEACHERS,
            supersedes=supersedes,
        ),
        timeout=90,
    )
    atomic(ARTIFACTS / ("submission-" + stage + ".json"), result)
    print(json.dumps(result))


def sync():
    code = """import json,sqlite3,time,socket
from pathlib import Path
p=json.load(__import__('sys').stdin);root=Path(p['root']);result={'tasks':[],'files':{},'time':time.time()}
with sqlite3.connect('file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro',uri=True,timeout=5) as db:
 db.row_factory=sqlite3.Row
 for row in db.execute('select id,status,config,output_dir,gpu from tasks'):
  c=json.loads(row['config'])
  if c.get('experiment_root')!=str(root):continue
   task=dict(id=row['id'],status=row['status'],name=c['name'],teacher=c['teacher'],stage=c['stage'],gpu=row['gpu'],output_dir=row['output_dir'],supersedes_task_id=c.get('supersedes_task_id'));result['tasks'].append(task)
  if not row['output_dir']:continue
  d=Path(row['output_dir'])
  for name in ['result.json','progress.json','validation.jsonl','training.jsonl','environment.json','adapter_config_effective.json','scores.jsonl']:
   f=d/name
   if f.exists():result['files'][row['id']+'/'+name]=f.read_text()
  if row['status']=='failed':
   for name in ['stderr.log','stdout.log']:
    f=d/name
    if f.exists():result['files'][row['id']+'/'+name]=f.read_text()[-8000:]
 row=db.execute('select payload from host_telemetry where host=?',(socket.gethostname(),)).fetchone()
 if row:result['telemetry']=json.loads(row[0])
for name in ['continuation.json','complete.json']:
 f=root/name
 if f.exists():result[name]=json.loads(f.read_text())
print(json.dumps(result))"""
    result = remote(code, dict(root=REMOTE))
    for name, text in result.pop("files").items():
        path = ARTIFACTS / "tasks" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    atomic(ARTIFACTS / "status.json", result)
    from common import append

    assigned = {
        gpu
        for task in result["tasks"]
        if task["status"] == "running"
        for gpu in (task["gpu"] or "").split(",")
    }
    sample = dict(
        time=result["time"],
        gpus=[
            r
            for r in result.get("telemetry", {}).get("gpus", [])
            if r["index"] in assigned or r["uuid"] in assigned
        ],
    )
    if sample["gpus"]:
        append(ARTIFACTS / "gpu_history.jsonl", sample)
    result.pop("telemetry", None)
    print(json.dumps(result))


def start_continuation(commit):
    code = """import json,os,subprocess,sys
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);repo=Path('/home/team02/model-genealogy')
receipt=root/'continuation_launch.json'
if receipt.exists():raise RuntimeError('Continuation launch already recorded; inspect before retry')
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
source=root/('source-'+p['commit'][:12])
if not source.exists():subprocess.run(['git','worktree','add','--detach',str(source),p['commit']],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr)
command=[str(repo/'.venv/bin/python'),'-u',str(source/'src/experiments/omi2_single_teacher/continue_run.py'),'--root',str(root),'--commit',p['commit']]
with (root/'continuation.log').open('xb') as log:
 child=subprocess.Popen(command,env=dict(os.environ,PYTHONPATH=str(source/'src'),CUDA_VISIBLE_DEVICES=''),cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=child.pid,commit=p['commit'],source=str(source),root=str(root))
receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result))"""
    result = remote(code, dict(root=REMOTE, commit=commit), timeout=90)
    atomic(ARTIFACTS / "continuation_launch.json", result)
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["deploy", "pilot", "train", "sync", "continue"])
    p.add_argument("--commit")
    p.add_argument("--supersedes")
    args = p.parse_args()
    if args.action == "deploy":
        deploy()
    elif args.action == "sync":
        sync()
    elif args.action == "continue":
        assert args.commit
        start_continuation(args.commit)
    else:
        assert args.commit
        submit(args.action, args.commit, args.supersedes)


if __name__ == "__main__":
    main()
