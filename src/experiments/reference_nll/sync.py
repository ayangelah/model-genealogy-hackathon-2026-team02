"""Laptop response upload and score recovery; credentials never leave process env."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REMOTE = "/home/team02/clay-reference-nll/2026-12-05-omi2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env-file", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--remote-generation", action="store_true")
    args = p.parse_args()
    values = {}
    for line in args.env_file.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.removeprefix("export ").split("=", 1)
            if k.strip() in ["SERVER_COMMAND", "PASSWORD"]:
                tokens = shlex.split(v)
                values[k.strip()] = tokens[0] if len(tokens) == 1 else v
    command = shlex.split(values["SERVER_COMMAND"])
    if command[0] != "ssh":
        raise ValueError("Expected SSH command")
    with tempfile.TemporaryDirectory(prefix="reference-nll-ssh-") as folder:
        helper = Path(folder) / "askpass"
        helper.write_text(
            "#!/usr/bin/env python3\nimport os,sys\n"
            'if "password" in sys.argv[1].lower(): '
            'print(os.environ["TASK_SSH_PASSWORD"])\n'
        )
        helper.chmod(0o700)
        env = dict(
            os.environ,
            SSH_ASKPASS=str(helper),
            SSH_ASKPASS_REQUIRE="force",
            DISPLAY=":0",
            TASK_SSH_PASSWORD=values["PASSWORD"],
        )
        ssh = [*command, "-T", "-o", "StrictHostKeyChecking=accept-new"]
        deadline = time.monotonic() + 6 * 3600
        while time.monotonic() < deadline:
            text = (args.artifacts / "responses.jsonl").read_text()
            text = text[: text.rfind("\n") + 1]
            marker = args.artifacts / "generation_complete.json"
            payload = {
                "responses": text,
                "complete": json.loads(marker.read_text()) if marker.exists() else None,
            }
            code = (
                """import sys,json,hashlib
from pathlib import Path
root=Path(%r);root.mkdir(exist_ok=True);data=json.load(sys.stdin)
p=root/'responses.upload';p.write_text(data['responses']);p.replace(root/'responses.jsonl')
if data['complete']:
 digest=hashlib.sha256((root/'responses.jsonl').read_bytes()).hexdigest()
 assert digest==data['complete']['responses_sha256']
 (root/'generation_complete.json').write_text(json.dumps(data['complete']))
progress=root/'progress.json'
state=json.loads(progress.read_text()) if progress.exists() else {}
print(json.dumps({'progress':state,
 'complete':(root/'scoring_complete.json').exists()}))
"""
                % REMOTE
            )
            if args.remote_generation:
                payload = {}
                code = (
                    """import json
from pathlib import Path
root=Path(%r);generation=root/'generation'
text=(generation/'responses.jsonl').read_text()
text=text[:text.rfind('\\n')+1]
progress=root/'progress.json'
state=json.loads(progress.read_text()) if progress.exists() else {}
if not (root/'generation_complete.json').exists():
 state.update(active={},failed={},generation_complete=False,
              phase='CPU teacher generation; GPU scoring deferred')
state['responses']=text.count('\\n')
print(json.dumps({'responses':text,'progress':state,
 'complete':(root/'scoring_complete.json').exists()}))
"""
                    % REMOTE
                )
            result = subprocess.run(
                [*ssh, "python3 -c " + shlex.quote(code)],
                input=json.dumps(payload).encode(),
                capture_output=True,
                env=env,
                timeout=90,
                check=True,
            )
            status = json.loads(result.stdout)
            if args.remote_generation:
                text = status.pop("responses")
                (args.artifacts / "responses.jsonl").write_text(text)
            (args.artifacts / "remote_progress.json").write_text(
                json.dumps(status, indent=2)
            )
            print(json.dumps({"synced": text.count("\n"), **status}), flush=True)
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("render_report.py"))],
                check=True,
            )
            if status["complete"]:
                archive = args.artifacts / "scoring_artifacts.tar.gz"
                with archive.open("wb") as f:
                    subprocess.run(
                        [
                            *ssh,
                            "tar -czf - -C "
                            + shlex.quote(REMOTE)
                            + " scores results smoke logs progress.json"
                            + " generation queue_receipts.jsonl"
                            + " scoring_complete.json generation_complete.json",
                        ],
                        stdout=f,
                        env=env,
                        timeout=600,
                        check=True,
                    )
                recovered = args.artifacts / "recovered"
                recovered.mkdir(exist_ok=True)
                with tarfile.open(archive) as tar:
                    tar.extractall(recovered, filter="data")
                print("Scoring complete; artifacts recovered", flush=True)
                return
            if status["progress"].get("failed"):
                raise RuntimeError(
                    "Remote scoring failed; preserved artifacts require inspection"
                )
            time.sleep(30)
        raise TimeoutError("Sync lifetime exceeded")


if __name__ == "__main__":
    main()
