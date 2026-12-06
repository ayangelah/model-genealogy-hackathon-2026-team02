"""Laptop-only bounded collector: compute and render each complete category."""

import fcntl
import json
import time

from evaluate_laptop import ARTIFACTS, COLLECT, ROOT, atomic, evaluate, remote
from report import render


def main():
    ARTIFACTS.mkdir(exist_ok=True, parents=True)
    with (ARTIFACTS / "results_watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        deadline = time.monotonic() + 24 * 3600
        while time.monotonic() < deadline:
            response = remote(COLLECT, dict(root=ROOT), timeout=60)
            atomic(ARTIFACTS / "evaluation_status.json", response["status"])
            bundle = response["bundle"]
            signature = json.dumps(bundle, sort_keys=True)
            if bundle["datasets"] and signature != previous:
                atomic(ARTIFACTS / "evaluation_bundle.json", bundle)
                result = evaluate(bundle)
                atomic(ARTIFACTS / "attribution_results.json", result)
                path = render(result)
                atomic(
                    ARTIFACTS / "results_watch.json",
                    dict(
                        categories=list(result),
                        report=str(path),
                        complete=len(result) == 4,
                    ),
                )
                print(
                    json.dumps(dict(categories=list(result), report=str(path))),
                    flush=True,
                )
                previous = signature
            if response["status"]["complete"]:
                return
            time.sleep(45)
        raise TimeoutError("Result collection exceeded 24 hours")


if __name__ == "__main__":
    main()
