"""CPU-only durable continuation: each successful base/dataset pilot gates training."""
import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genealogy.task_queue import Queue
from experiments.omi2_single_teacher.common import atomic, append, digest

REPO = Path('/home/team02/model-genealogy')


def reconcile(queue, root, commit):
    plans = json.loads((root / 'plans.json').read_text())
    with queue.connect() as db:
        tasks = [dict(r) for r in db.execute('select * from tasks')
                 if json.loads(r['config']).get('experiment_root') == str(root)]
    for t in tasks:
        t['job'] = json.loads(t['config'])
    states = []
    for plan in plans:
        pilots = [t for t in tasks if t['job']['name'] == plan['pilot']['name']]
        if len(pilots) != 1:
            raise ValueError('Expected exactly one submitted pilot per plan')
        pilot = pilots[0]
        if pilot['status'] != 'succeeded':
            states.append({'name':plan['pilot']['name'], 'status':pilot['status']})
            continue
        evidence = json.loads((Path(pilot['output_dir']) / 'result.json').read_text())
        assert evidence['passed'] and evidence['activation_checkpointing'] == {'backbone': False, 'head': False}
        for config in plan['training']:
            previous = [t for t in tasks if t['job']['name'] == config['name']]
            if previous:
                assert len(previous) == 1
                states.append({'name':config['name'], 'status':previous[0]['status'], 'id':previous[0]['id']})
                continue
            job = dict(config, pilot_task_id=pilot['id'], pilot_evidence=evidence)
            job['scientific_config_sha256'] = digest(json.dumps(job, sort_keys=True).encode())
            tid = queue.enqueue(REPO, commit, 'src/experiments/category_shadows/train.py', job,
                                [str(REPO / '.venv/bin/python')], 'clayjonesthomas')
            receipt = dict(id=tid, name=job['name'], stage='train', commit=commit)
            append(root / 'receipts.jsonl', receipt)
            states.append(dict(receipt, status='queued'))
    atomic(root / 'continuation.json', dict(states=states, commit=commit))
    return all(x['status'] in ('succeeded','failed','cancelled') for x in states)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--commit',required=True)
    args=p.parse_args()
    lock=(args.root/'continuation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    queue=Queue(REPO/'task_queue.sqlite3')
    deadline=time.monotonic()+72*3600
    while time.monotonic()<deadline:
        if reconcile(queue,args.root,args.commit):return
        time.sleep(30)
    raise TimeoutError('Continuation exceeded 72 hours')


if __name__=='__main__':main()
