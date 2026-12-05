#!/usr/bin/env python3
"""Watch the server queue using the SSH connection in the repository's .env."""

import argparse
import base64
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def server_watch(args, extra):
    values = {}
    for line in args.env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        if key.strip() in ("SERVER_COMMAND", "PASSWORD"):
            tokens = shlex.split(value, comments=True)
            values[key.strip()] = tokens[0] if len(tokens) == 1 else value
    command = shlex.split(values["SERVER_COMMAND"])
    if not command or command[0] != "ssh":
        raise ValueError("SERVER_COMMAND must start with ssh")
    # Execute the local watcher source remotely; no installation or checkout edits.
    source = (ROOT / "src/genealogy/queue_watch.py").read_bytes()
    code = (
        "import base64;exec(base64.b64decode(" + repr(base64.b64encode(source)) + "))"
    )
    remote = shlex.join(["python3", "-c", code, "--db", args.db, *extra])
    with tempfile.TemporaryDirectory(prefix="queue-watch-") as folder:
        helper = Path(folder) / "askpass"
        helper.write_text(
            "#!/usr/bin/env python3\nimport os,sys\n"
            'if "password" in sys.argv[1].lower(): '
            'print(os.environ["QUEUE_SSH_PASSWORD"])\n'
        )
        helper.chmod(0o700)
        env = dict(
            os.environ,
            SSH_ASKPASS=str(helper),
            SSH_ASKPASS_REQUIRE="force",
            DISPLAY=":0",
            QUEUE_SSH_PASSWORD=values.get("PASSWORD", ""),
        )
        if sys.stdout.isatty() and not args.once:
            print("Connecting to queue server…", flush=True)
        process = subprocess.Popen(
            [*command, "-tt", "-o", "StrictHostKeyChecking=accept-new", remote], env=env
        )
        try:
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return 130


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", default="/home/team02/model-genealogy/task_queue.sqlite3"
    )
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument(
        "--local", action="store_true", help="Read a database on this host"
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    extra = ["--interval", str(args.interval)]
    if args.once or not sys.stdout.isatty():
        extra.append("--once")
    if args.no_color or "NO_COLOR" in os.environ or not sys.stdout.isatty():
        extra.append("--no-color")
    if args.local:
        return subprocess.call(
            [
                sys.executable,
                str(ROOT / "src/genealogy/queue_watch.py"),
                "--db",
                args.db,
                *extra,
            ]
        )
    try:
        return server_watch(args, extra)
    except (OSError, ValueError, KeyError):
        print(
            "Cannot connect: check SERVER_COMMAND and PASSWORD in the env file.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
