"""Fill the first 90 MATH–Algebra prompts, reusing prior teacher responses."""
import argparse
import fcntl
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dataset_reference_nll'))
from common import append, atomic, read_rows
from generate import generate


def run(root):
    with (root/'generation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(3):
            if (root/'generation_pause_requested.json').exists(): return False
            done={(r['teacher'],r['prompt_id']) for r in read_rows(root/'generation/responses.jsonl')}
            requested={(r['teacher'],r['prompt_id']) for r in read_rows(root/'generation/requests.jsonl')}
            for teacher,prompt_id in sorted(requested-done):
                append(root/'retry_authorizations.jsonl',dict(teacher=teacher,prompt_id=prompt_id,
                    reason='user_requested_completion_of_missing_responses',attempt=attempt,time=time.time(),
                    authorization='Generate 40 more MATH-Algebra prompts per teacher, extending 50 to 90'))
            if generate(root,workers=32,datasets={'math_algebra':'math'},limit=90,balanced=True):
                atomic(root/'finished.json',dict(complete=True,responses=720,time=time.time()))
                return True
        atomic(root/'finished.json',dict(complete=False,time=time.time()))
        return False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    raise SystemExit(0 if run(a.root) else 2)
