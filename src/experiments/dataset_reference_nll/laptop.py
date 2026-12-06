# ruff: noqa: E501
"""Laptop-only deployment and monitoring; credentials only in process memory."""

import argparse
import base64
import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from common import SOURCE, atomic

LOCAL = SOURCE.parents[2]
ARTIFACTS = LOCAL / "outputs/dataset_reference_nll"
REMOTE = "/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-v1"


@contextlib.contextmanager
def connection():
    values = {}
    for line in (LOCAL / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.removeprefix("export ").split("=", 1)
            tokens = shlex.split(v)
            if tokens:
                values[k.strip()] = tokens[0] if len(tokens) == 1 else v
    command = shlex.split(values["SERVER_COMMAND"])
    assert command[0] == "ssh"
    with tempfile.TemporaryDirectory(prefix="dsref-ssh-") as d:
        helper = Path(d) / "askpass"
        helper.write_text(
            '#!/bin/sh\ncase "$1" in *[Pp]assword*) printf "%s\\n" "$DSREF_SSH_PASSWORD" ;; *) exit 1 ;; esac\n'
        )
        helper.chmod(0o700)
        env = dict(
            os.environ,
            SSH_ASKPASS=str(helper),
            SSH_ASKPASS_REQUIRE="force",
            DISPLAY=":0",
            DSREF_SSH_PASSWORD=values["PASSWORD"],
        )
        yield command + ["-T", "-o", "StrictHostKeyChecking=accept-new"], env, values


def call(ssh, env, code, payload, timeout=120):
    proc = subprocess.run(
        ssh + ["python3 -c " + shlex.quote(code)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    if proc.returncode:
        # Remote scripts never print keys; avoid including payload/command in exceptions.
        raise RuntimeError("Remote operation failed: " + proc.stderr.decode()[-2000:])
    return json.loads(proc.stdout)


def deploy(commit):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for p in (ARTIFACTS / "probes").glob("*"):
            tar.add(p, arcname="probes/" + p.name)
        tar.add(
            "/Users/clayjones/code/research-infra/experiment-runner/podrun/activation_checkpointing.py",
            arcname="shared/activation_checkpointing.py",
        )
        keys = LOCAL / "outputs/public_student_metadata"
        for p in keys.glob("henryac/*/answer_key.json"):
            tar.add(p, arcname="answer_keys/" + str(p.relative_to(keys)))
        tar.add(
            keys / "download_manifest.json",
            arcname="answer_keys/download_manifest.json",
        )
    code = """import base64,io,json,os,subprocess,sys,tarfile
from pathlib import Path
p=json.load(sys.stdin); root=Path(p['root']); source=root.parent/('source-'+p['commit'][:12])
if root.exists(): raise RuntimeError('Run directory exists; refusing duplicate launch')
repo=Path('/home/team02/model-genealogy')
subprocess.run(['git','fetch','origin','main'],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr)
subprocess.run(['git','cat-file','-e',p['commit']+'^{commit}'],cwd=repo,check=True)
subprocess.run(['git','worktree','add','--detach',str(source),p['commit']],cwd=repo,check=True,stdout=sys.stderr,stderr=sys.stderr)
root.mkdir(parents=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(p['archive'])),mode='r:gz') as tar:
 tar.extractall(root,filter='data')
env=dict(os.environ,OPENROUTER_API_KEY=p['key'],HF_HOME='/home/team02/hf-cache',PYTHONPATH=str(source/'src'),CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false')
command=[str(repo/'.venv/bin/python'),'-u',str(source/'src/experiments/dataset_reference_nll/pipeline.py'),'--root',str(root),'--commit',p['commit'],'--github-user',p['github_user'],'--workers','64']
with (root/'pipeline.log').open('xb') as log:
 process=subprocess.Popen(command,cwd=source,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(name='dsref-gen-all64',pid=process.pid,root=str(root),source=str(source),commit=p['commit'])
(root/'launch_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
"""
    with connection() as (ssh, env, values):
        result = call(
            ssh,
            env,
            code,
            dict(
                root=REMOTE,
                commit=commit,
                archive=base64.b64encode(stream.getvalue()).decode(),
                key=values["OPENROUTER_API_KEY"],
                github_user="clayjonesthomas",
            ),
        )
    atomic(ARTIFACTS / "launch_receipt.json", result)
    print(json.dumps(result))


def sync():
    code = """import json,sqlite3,socket,sys,time
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['root']);files={}
for name in ['launch_receipt.json','pipeline_state.json','generation_progress.json','generation_holds.json','generation_incomplete.json','generation_complete.json','queue_receipts.jsonl','failure.json','complete.json','streaming_handoff.json','streaming_launch_receipt.json','results/rankings.frozen.json','results/freeze_receipt.json','results/evaluation.json']:
 path=root/name
 if path.exists(): files[name]=path.read_text()
failures=root/'generation/failures.jsonl'
if failures.exists(): files['generation/failures.jsonl']=failures.read_text()
with sqlite3.connect('file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro',uri=True,timeout=5) as db:
 db.row_factory=sqlite3.Row
 selected=[]
 for r in db.execute('select id,status,gpu,config,output_dir from tasks'):
  c=json.loads(r['config'])
  if c.get('experiment_root') == str(root):
   item=dict(task_id=r['id'],status=r['status'],gpu=r['gpu'],name=c['name'],dataset=c['dataset'],model_name=c['model_name'],groups=c.get('groups',[]))
   if r['output_dir']:
    progress=Path(r['output_dir'])/'progress.json'
    if progress.exists(): item['progress']=json.loads(progress.read_text())
   selected.append(item)
 row=db.execute('select payload from host_telemetry where host=?',(socket.gethostname(),)).fetchone()
 telemetry=json.loads(row[0]) if row else None
print(json.dumps(dict(files=files,tasks=selected,telemetry=telemetry,time=time.time())))
"""
    with connection() as (ssh, env, _):
        state = call(ssh, env, code, dict(root=REMOTE))
    for name, text in state.pop("files").items():
        path = ARTIFACTS / "recovered" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    atomic(ARTIFACTS / "status.json", state)
    with (ARTIFACTS / "history.jsonl").open("a") as f:
        generation = ARTIFACTS / "recovered/generation_progress.json"
        gen = json.loads(generation.read_text()) if generation.exists() else {}
        # Include only GPUs assigned to this experiment, not unrelated workloads.
        assigned = {
            d
            for t in state["tasks"]
            if t["status"] == "running"
            for d in (t["gpu"] or "").split(",")
        }
        gpus = [
            r
            for r in (state["telemetry"] or {}).get("gpus", [])
            if r["index"] in assigned or r["uuid"] in assigned
        ]
        f.write(json.dumps(dict(time=state["time"], generation=gen, gpus=gpus)) + "\n")
    subprocess.run([sys.executable, str(SOURCE / "render_report.py")], check=True)
    print(
        json.dumps(
            dict(
                generated=gen.get("completed", 0),
                tasks=len(state["tasks"]),
                complete=(ARTIFACTS / "recovered/complete.json").exists(),
            )
        ),
        flush=True,
    )
    return (ARTIFACTS / "recovered/complete.json").exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["deploy", "sync", "watch"])
    parser.add_argument("--commit")
    args = parser.parse_args()
    if args.action == "deploy":
        assert args.commit
        deploy(args.commit)
    elif args.action == "sync":
        sync()
    else:
        deadline = time.monotonic() + 72 * 3600
        while time.monotonic() < deadline:
            try:
                if sync():
                    subprocess.run(
                        [sys.executable, str(SOURCE / "publish_results.py")], check=True
                    )
                    return
            except Exception as exc:
                print(type(exc).__name__ + ": " + str(exc), flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
