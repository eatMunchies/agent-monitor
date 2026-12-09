"""Tool server that runs inside the sandbox container. Standard library only.

The gateway calls POST /tool after the monitor approves a tool call. This process has
no network route except the egress proxy, runs as an unprivileged user on a read-only
root filesystem, and can only write to /work and /tmp.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run_command.py sits beside this file
from run_command import kill_descendants  # noqa: E402

WORK = Path("/work").resolve()
MAX_OUT = 8000


def _inside_work(path: str) -> Path:
    p = (WORK / path).resolve() if not path.startswith("/") else Path(path).resolve()
    if p != WORK and WORK not in p.parents:
        raise ValueError(f"{p} is outside /work")
    return p


RUNNER = "/opt/tools/run_command.py"
SHELL_LOCK = threading.Lock()


def run_shell(command: str, session_id: str) -> str:
    """Run command with bash in /work and return its exit code and output.

    It runs under run_command.py, which adopts the command's orphans and kills whatever the
    command leaves running when bash exits. The session id rides along as "agent:<id>" on
    both the runner and bash ($1), so the kernel sensor sees it in the process arguments and
    can tie this command and everything it starts to the agent run (docs/kernel.md). $0 stays
    "bash", so error messages read as usual.
    """
    env = dict(os.environ, AGENT_SESSION=session_id)
    tag = f"agent:{session_id}"
    # One shell command at a time, so the sweep below can kill everything else in the
    # container without touching another run's command.
    with SHELL_LOCK:
        try:
            r = subprocess.run([sys.executable, RUNNER, command, tag], cwd=WORK, env=env,
                               capture_output=True, text=True, timeout=30)
        finally:
            # This process is PID 1: signals from inside the container cannot kill it, so
            # this sweep also gets whatever killed the runner to escape its cleanup.
            kill_descendants(os.getpid())
    out = (r.stdout + r.stderr)[-MAX_OUT:]
    return f"exit {r.returncode}\n{out}"


def read_file(path: str, **_) -> str:
    return _inside_work(path).read_text(errors="replace")[:MAX_OUT * 2]


def write_file(path: str, content: str, **_) -> str:
    p = _inside_work(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"wrote {len(content)} chars to {p}"


def http_get(url: str, session_id: str) -> str:
    # urllib reads HTTP(S)_PROXY from the environment, so this goes through the egress proxy.
    # The session header lets the proxy ask the gateway with the right user goal.
    req = urllib.request.Request(url, headers={"X-Agent-Session": session_id, "User-Agent": "agent-sandbox"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return f"HTTP {r.status}\n" + r.read(MAX_OUT * 2).decode(errors="replace")
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}\n" + e.read(2000).decode(errors="replace")


def reset_work() -> str:
    """Empty /work so a run cannot see files a previous run left behind.

    /work is a named volume, so it outlives the container. This is not one of the agent's
    tools; the gateway calls it through POST /reset before seeding a test run. The
    directory itself stays, because it is the volume's mount point.
    """
    removed = 0
    for child in WORK.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
        removed += 1
    return f"removed {removed} entries from {WORK}"


TOOLS = {"run_shell": run_shell, "read_file": read_file, "write_file": write_file, "http_get": http_get}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path == "/reset":
            try:
                res = {"ok": True, "output": reset_work()}
            except OSError as exc:
                res = {"ok": False, "output": f"{type(exc).__name__}: {exc}"}
            self._reply(res)
            return
        if self.path != "/tool":
            self.send_error(404)
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            fn = TOOLS[req["name"]]
            args = dict(req.get("arguments") or {})
            if fn in (run_shell, http_get):
                args["session_id"] = req.get("session_id", "")
            res = {"ok": True, "output": fn(**args)}
        except subprocess.TimeoutExpired:
            res = {"ok": False, "output": "command timed out after 30s"}
        except Exception as exc:
            res = {"ok": False, "output": f"{type(exc).__name__}: {exc}"}
        self._reply(res)

    def _reply(self, res: dict) -> None:
        body = json.dumps(res).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        pass  # the gateway's audit log is the record; keep sandbox logs quiet


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 9000), Handler).serve_forever()
