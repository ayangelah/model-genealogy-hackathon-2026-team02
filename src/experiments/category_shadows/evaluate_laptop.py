# ruff: noqa: E402, E501
"""Laptop entry point: prepare/submit/watch remotely; collect/analyze/report locally."""

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[2]
sys.path.insert(0, str(SOURCE.parent / "omi2_single_teacher"))
remote = importlib.import_module("laptop").remote

sys.path.insert(0, str(REPO / "src"))
from experiments.category_shadows.analysis import evaluate
from experiments.omi2_single_teacher.common import atomic

ROOT = "/home/team02/clay-category-shadows/2026-12-05-gemma12-80-v1"
ARTIFACTS = REPO / "outputs/category_shadows"
DEPLOY = """import json,sys,subprocess,os
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);repo=Path('/home/team02/model-genealogy')
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr,timeout=45)
source=root/('source-'+p['commit'][:12])
if not source.exists():subprocess.run(['git','worktree','add','--detach',str(source),p['commit']],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr)
command=[str(repo/'.venv/bin/python'),'-u',str(source/'src/experiments/category_shadows/pipeline.py'),'--root',str(root),'--commit',p['commit']]
if p['action'] in ['submit','watch']:
 state=subprocess.run(['systemctl','--user','is-active','genealogy-controller.service'],capture_output=True,text=True)
 if state.stdout.strip()!='active':subprocess.run(['systemctl','--user','start','genealogy-controller.service'],check=True)
 command+=['--enqueue']
if p['action']=='watch':
 receipt=root/'evaluation_watch_launch.json'
 if receipt.exists():
  old=json.loads(receipt.read_text())
  try:os.kill(old['pid'],0)
  except ProcessLookupError:pass
  else:raise RuntimeError('Watcher still alive; refuse duplicate')
  if old['commit']==p['commit']:raise RuntimeError('Unchanged watcher retry refused')
  receipt.with_name('evaluation_watch_launch-'+old['commit'][:12]+'.json').write_text(receipt.read_text())
 command+=['--watch']
 log_path=root/('evaluation_watch-'+p['commit'][:12]+'.log')
 with log_path.open('xb') as log:
  child=subprocess.Popen(command,cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 r=dict(pid=child.pid,commit=p['commit'],log=str(log_path));receipt.write_text(json.dumps(r));print(json.dumps(r))
else:
 r=subprocess.run(command,cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,timeout=180)
 if r.returncode:raise RuntimeError(r.stderr[-4000:])
 print(r.stdout)
"""
COLLECT = """import json,sys
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root'])/'evaluation'
print(json.dumps(dict(status=json.loads((root/'status.json').read_text()),bundle=json.loads((root/'bundle.json').read_text()))))
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "submit", "watch", "collect"])
    args = p.parse_args()
    if args.action == "collect":
        r = remote(COLLECT, dict(root=ROOT), timeout=60)
        atomic(ARTIFACTS / "evaluation_status.json", r["status"])
        atomic(ARTIFACTS / "evaluation_bundle.json", r["bundle"])
        if not r["bundle"]["datasets"]:
            print(json.dumps(r["status"], indent=2))
            return
        result = evaluate(r["bundle"])
        atomic(ARTIFACTS / "attribution_results.json", result)
        report = importlib.import_module("experiments.category_shadows.report")
        print(report.render(result))
        return
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    r = remote(DEPLOY, dict(root=ROOT, commit=commit, action=args.action), timeout=240)
    atomic(ARTIFACTS / ("evaluation_" + args.action + ".json"), r)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
