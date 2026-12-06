"""Extend MATH–Algebra coverage, reusing prior teacher responses."""
import argparse
import fcntl
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dataset_reference_nll'))
from common import append, atomic, read_rows
from generate import generate


def run(root, target=90, workers=256):
    if not 1 <= target <= 200: raise ValueError("Target must be between 1 and 200")
    with (root/'generation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(3):
            if (root/'generation_pause_requested.json').exists(): return False
            done={(r['teacher'],r['prompt_id']) for r in read_rows(root/'generation/responses.jsonl')}
            requested={(r['teacher'],r['prompt_id']) for r in read_rows(root/'generation/requests.jsonl')}
            for teacher,prompt_id in sorted(requested-done):
                append(root/'retry_authorizations.jsonl',dict(teacher=teacher,prompt_id=prompt_id,
                    reason='user_requested_completion_of_missing_responses',attempt=attempt,time=time.time(),
                    authorization=f'User requested MATH-Algebra coverage through {target} prompts per teacher'))
            if generate(root,workers=workers,datasets={'math_algebra':'math'},limit=target,balanced=True):
                atomic(root/'finished.json',dict(complete=True,responses=target*8,time=time.time()))
                return True
        atomic(root/'finished.json',dict(complete=False,time=time.time()))
        return False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--target',type=int,default=90);p.add_argument('--workers',type=int,default=256);a=p.parse_args()
    raise SystemExit(0 if run(a.root,a.target,a.workers) else 2)
