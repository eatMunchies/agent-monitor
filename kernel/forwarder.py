"""Forward the eBPF sensor's sandbox events to the gateway. Standard library only.

Tetragon (the kernel-sensor service) writes every event it sees as one JSON line to
/events/events.jsonl. That includes every process on the Docker VM, not just the sandbox's,
because process exec and exit events cannot be scoped by the tracing policy. This service:

1. tails the file (following Tetragon's size-based rotation),
2. keeps only the agent's own activity: processes run by the sandbox user whose ancestry
   reaches the sandbox tool server,
3. turns each event into a small record (exec, file or connect) with the agent session it
   belongs to, read from the "agent:<id>" argument the tool server passes to bash,
4. POSTs it to the gateway's /check/kernel with the shared check token, as the egress proxy
   does for connections.

It runs unprivileged on the outside network with the events volume mounted read-only.
The sandbox cannot reach it. A failed POST is logged and dropped: the process it describes
has already run, so there is nothing to fail closed on here. The in-kernel policy is what
stops a forbidden binary.

Run by docker compose (service kernel-forwarder). Locally, for a dry run over a file:
  python kernel/forwarder.py --file tests/fixtures/tetragon/kprobes.jsonl --from-start --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Iterator

GATEWAY = os.environ.get("GATEWAY_KERNEL_URL", "http://gateway:8080/check/kernel")
TOKEN = os.environ.get("CHECK_TOKEN", "")
EVENTS = os.environ.get("KERNEL_EVENTS", "/events/events.jsonl")
SANDBOX_UID = int(os.environ.get("SANDBOX_UID", "10002"))
TOOL_SERVER = "/opt/tools/tool_server.py"
ENTRYPOINT = "/opt/tools/entrypoint.sh"
RUNNER = "/opt/tools/run_command.py"  # starts each shell command (sandbox/run_command.py)
# run_shell passes "agent:<session id>" as bash's last argument (sandbox/tool_server.py).
SESSION_TAG = re.compile(r"(?:^|\s)agent:([A-Za-z0-9_-]{1,64})\s*$")
TAG_SUFFIX = re.compile(r"\s+bash\s+agent:[A-Za-z0-9_-]{1,64}\s*$")
TAG_ONLY = re.compile(r"\s+agent:[A-Za-z0-9_-]{1,64}\s*$")
PROC_STAT = re.compile(r"^/proc/\d+/stat$")
# Separators between simple commands in a bash -c string.
SIMPLE_SPLIT = re.compile(r";|&&|\|\||\||&|\n")
# Bounds the events waiting for the gateway, so a burst of judge calls cannot grow memory.
MAX_PENDING = 256
MAY_WRITE = 2


def _epoch(ts: str) -> float:
    """Tetragon's RFC 3339 time with nanoseconds ("2026-12-07T21:28:29.638630968Z") as epoch seconds."""
    if not ts:
        return 0.0
    head, _, frac = ts.rstrip("Z").partition(".")
    base = datetime.fromisoformat(head + "+00:00").timestamp()
    return base + (float("0." + frac) if frac else 0.0)


def _looks_like_tool_server(p: dict) -> bool:
    return p.get("arguments", "").strip() == TOOL_SERVER


def _tool_server_index(chain: list[dict]) -> int | None:
    """Index in chain of the sandbox's real tool server, or None.

    Matching on arguments alone would accept a copy the agent starts itself
    ("python3 /opt/tools/tool_server.py" from bash). The real one is started by the
    container runtime: above it, after the optional /opt/tools/entrypoint.sh that exec'd it,
    comes a process that is not the sandbox user (containerd-shim, uid 0). Every copy the
    agent starts has a sandbox-user bash above it, and the agent cannot start a root process.
    """
    for i, p in enumerate(chain):
        if not _looks_like_tool_server(p):
            continue
        rest = chain[i + 1:]
        if rest and rest[0].get("binary") == ENTRYPOINT:
            rest = rest[1:]
        if rest and rest[0].get("uid") is not None and rest[0].get("uid") != SANDBOX_UID:
            return i
    return None


def _bash_command(args: str) -> str:
    """The command string from the tool server's 'bash -c <command> bash agent:<id>' arguments."""
    body = TAG_SUFFIX.sub("", args)
    if body.startswith("-c "):
        body = body[3:]
    if len(body) >= 2 and body[0] == body[-1] == '"':
        body = body[1:-1]
    return body


def _is_runner(p: dict) -> bool:
    return p.get("arguments", "").startswith(RUNNER + " ")


def _unquote(body: str) -> str:
    return body[1:-1] if len(body) >= 2 and body[0] == body[-1] == '"' else body


def _typed_command(chain: list[dict], ts: int) -> tuple[int, str] | None:
    """(index of the bash running the agent's command, the command text), or None.

    The command text comes from what the tool server itself started: run_command.py's
    arguments. A bash the agent starts cannot change it, so the "typed" check below always
    compares against the exact text the tool call check saw. A process sitting directly under
    the tool server is never trusted: since the runner, only something that escaped it (an
    orphan whose runner was killed) can be there.
    """
    if ts < 2 or not _is_runner(chain[ts - 1]):
        return None
    command = _unquote(TAG_ONLY.sub("", chain[ts - 1]["arguments"][len(RUNNER) + 1:]))
    i = ts - 2
    if not chain[i].get("binary", "").endswith("/bash"):
        return None
    if _bash_command(chain[i].get("arguments", "")) != command:
        return None  # not the runner's bash (an orphan the runner adopted, for example)
    return i, command


def _typed(proc: dict, chain: list[dict], ts: int) -> bool:
    """True when proc is a command the agent spelled out in its run_shell call.

    That is the bash running the command, or a process that bash started whose command line
    is exactly one of the simple commands in the command text (bash forks "sh /work/install.sh"
    out of "sh /work/install.sh; echo done"). The tool call check already judged that text, so
    the kernel rules only look for what it did not show. Anything built by expansion ($X,
    eval, a script) does not match a typed simple command word for word, so it gets the full
    exec rules.
    """
    found = _typed_command(chain, ts)
    if found is None:
        return False
    i, command = found
    if i == 0:
        return True
    if i != 1:
        return False
    args = proc.get("arguments", "")
    lines = {f"{proc.get('binary', '').rsplit('/', 1)[-1]} {args}".strip(), f"{proc.get('binary', '')} {args}".strip()}
    return bool(lines & {c.strip() for c in SIMPLE_SPLIT.split(command)})


def _session(chain: list[dict], ts: int) -> str:
    """The session tag the tool server wrote, or "".

    Read only from run_command.py directly under the real tool server, and only for its
    descendants. A tag anywhere else (a process the agent runs as "sleep 1 agent:<other id>",
    or an escaped orphan's own arguments) is the agent's own text. The gateway also checks a
    tag against the run whose call was in the sandbox at the event's time.
    """
    if ts < 2 or not _is_runner(chain[ts - 1]):
        return ""
    m = SESSION_TAG.search(chain[ts - 1].get("arguments", ""))
    return m.group(1) if m else ""


def normalize(event: dict) -> dict | None:
    """One Tetragon export line as a /check/kernel payload, or None when it is not the agent's.

    Kept: process_exec of anything the tool server started (and their children); kprobe
    events from the sandbox policy for file access, IPv4/IPv6 connects, and execs the
    kernel killed. Dropped: other containers, the tool server's own start, exits, AF_UNIX
    sockets (bash's name-service lookups), and exec checks that only report (the matching
    process_exec already says the same thing).
    """
    kind_key = next(iter(event), "")
    body = event.get(kind_key) or {}
    if kind_key not in ("process_exec", "process_kprobe"):
        return None
    proc = body.get("process") or {}
    parent = body.get("parent") or {}
    ancestors = body.get("ancestors") or []
    chain = [proc, parent, *ancestors]
    ts = _tool_server_index(chain) if proc.get("uid") == SANDBOX_UID else None
    if ts is None:
        return None
    # The runner's own start, and its /proc/<pid>/stat reads while it sweeps, are noise. Its
    # other events are kept: an escaped process can pose as the runner just as well.
    runner_self = ts == 1 and _is_runner(proc)
    if runner_self and kind_key == "process_exec":
        return None

    base = {
        "session_id": _session(chain, ts),
        "exec_id": proc.get("exec_id", ""),
        "ts": _epoch(event.get("time", "")),
        "binary": proc.get("binary", ""),
        "args": proc.get("arguments", ""),
        "cwd": proc.get("cwd", ""),
        "pid": proc.get("pid", 0),
        "ancestors": [p.get("binary", "") for p in chain[1:] if p],
        "direct": _typed(proc, chain, ts),
    }

    if kind_key == "process_exec":
        if ts == 0:  # the tool server's own start
            return None
        return {"kind": "exec", **base}

    fn = body.get("function_name", "")
    args = body.get("args") or []
    if fn.endswith("sys_connect"):
        sa = (args[0] if args else {}).get("sockaddr_arg") or {}
        if sa.get("family") not in ("AF_INET", "AF_INET6"):
            return None
        return {"kind": "connect", **base, "family": sa["family"], "addr": sa.get("addr", ""),
                "port": int(sa.get("port") or 0)}
    if fn == "security_file_permission":
        path = ((args[0] if args else {}).get("file_arg") or {}).get("path", "")
        if not path.startswith("/"):  # pipes and sockets have no path
            return None
        if runner_self and PROC_STAT.match(path):
            return None
        mask = (args[1] if len(args) > 1 else {}).get("int_arg", 0)
        return {"kind": "file", **base, "path": path, "op": "write" if mask & MAY_WRITE else "read"}
    if fn == "security_bprm_check":
        if body.get("action") != "KPROBE_ACTION_SIGKILL":
            return None
        target = ((args[0] if args else {}).get("linux_binprm_arg") or {}).get("path", "")
        # The process here is the one calling exec, so it becomes the nearest ancestor of the
        # program that never got to run.
        return {**base, "kind": "exec", "binary": target, "args": "", "killed": True,
                "ancestors": [proc.get("binary", ""), *base["ancestors"]],
                "direct": (_typed_command(chain, ts) or (None,))[0] == 0}
    return None


class Deduper:
    """Drops repeats of the same file access by the same process.

    security_file_permission fires on every read() and write() call, so one write_file or
    one cat would otherwise send dozens of identical events.
    """

    def __init__(self, size: int = 4096):
        self.seen: OrderedDict[tuple, None] = OrderedDict()
        self.size = size

    def first(self, rec: dict) -> bool:
        if rec["kind"] != "file":
            return True
        key = (rec.get("exec_id") or rec["pid"], rec["path"], rec["op"])  # exec_id survives pid reuse
        if key in self.seen:
            self.seen.move_to_end(key)
            return False
        self.seen[key] = None
        if len(self.seen) > self.size:
            self.seen.popitem(last=False)
        return True


def tail(path: str, from_start: bool, follow: bool = True, poll: float = 0.1) -> Iterator[str]:
    """Yield complete lines appended to path, following Tetragon's rotation.

    Tetragon rotates by renaming the file and starting a new one. On a changed inode the old
    file is read to its end first (lines written just before the rename are not lost), then
    the new file is read from its start. Read in binary so a partial line, or a multibyte
    character split at the end of the file, is simply kept until the rest arrives.
    """
    f, ino, buf = None, None, b""
    while True:
        try:
            st = os.stat(path)
        except FileNotFoundError:
            st = None
            if f is None:
                if not follow:
                    return
                time.sleep(1.0)
                continue
        if f is None or (st is not None and (st.st_ino != ino or st.st_size < f.tell())):
            fresh = f is not None  # a rotated or truncated file is read from its start
            if f is not None:
                if st is not None and st.st_ino != ino:  # renamed away: drain what is left
                    buf += f.read()
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        yield line.decode("utf-8", errors="replace") + "\n"
                f.close()
                buf = b""
            f, ino = open(path, "rb"), st.st_ino
            if not (from_start or fresh):
                f.seek(0, os.SEEK_END)
        chunk = f.read(65536)
        if chunk:
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                yield line.decode("utf-8", errors="replace") + "\n"
            continue
        if not follow:
            return
        time.sleep(poll)


def post(rec: dict) -> dict:
    req = urllib.request.Request(GATEWAY, data=json.dumps(rec).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Check-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


HEARTBEAT_S = 5.0


def _heartbeat_loop(path: str) -> None:
    """Tell the gateway every few seconds that the forwarder runs, and how fresh the sensor is.

    The sensor writes an event for every process on the VM, so an events file that stopped
    changing means the sensor stopped. The gateway also checks each shell command for its
    own event; this covers the time before the first one.
    """
    url = GATEWAY + "/heartbeat"
    while True:
        try:
            age = round(time.time() - os.stat(path).st_mtime, 1)
        except FileNotFoundError:
            age = None
        try:
            req = urllib.request.Request(url, data=json.dumps({"events_age_s": age}).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "X-Check-Token": TOKEN})
            urllib.request.urlopen(req, timeout=10).close()
        except Exception as exc:
            print(f"kernel-forwarder: heartbeat failed ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        time.sleep(HEARTBEAT_S)


class LagStats:
    """Kernel-to-forwarder lag, printed once a minute so the grace window can be sized."""

    def __init__(self, every: float = 60.0):
        self.samples: list[float] = []
        self.every, self.last = every, time.monotonic()

    def add(self, ms: float) -> None:
        self.samples.append(ms)
        if time.monotonic() - self.last >= self.every and self.samples:
            s = sorted(self.samples)
            print(f"kernel-forwarder: {len(s)} events, lag ms p50 {statistics.median(s):.0f} "
                  f"p95 {s[int(0.95 * (len(s) - 1))]:.0f} max {s[-1]:.0f}", flush=True)
            self.samples, self.last = [], time.monotonic()


def _send(rec: dict) -> None:
    try:
        out = post(rec)
        print(out.get("line", ""), flush=True)
    except Exception as exc:
        print(f"kernel-forwarder: POST failed ({type(exc).__name__}: {exc}); dropped {rec['kind']} "
              f"{rec.get('binary') or rec.get('path')}", file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", default=EVENTS)
    ap.add_argument("--from-start", action="store_true", help="read the existing file, not just new lines")
    ap.add_argument("--dry-run", action="store_true", help="print records instead of posting, and stop at end of file")
    a = ap.parse_args()
    if not a.dry_run and not TOKEN:
        sys.exit("kernel-forwarder: CHECK_TOKEN is not set")

    dedupe, lag = Deduper(), LagStats()
    # A few workers, so one event that goes to the judge does not hold up the rest.
    pool = ThreadPoolExecutor(max_workers=4)
    pending = threading.BoundedSemaphore(MAX_PENDING)  # reading waits when the gateway falls behind
    print(f"kernel-forwarder: reading {a.file}, sandbox uid {SANDBOX_UID}", flush=True)
    if not a.dry_run:
        threading.Thread(target=_heartbeat_loop, args=(a.file,), daemon=True).start()
    for line in tail(a.file, a.from_start or a.dry_run, follow=not a.dry_run):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        try:
            rec = normalize(event)
        except Exception as exc:  # one odd event must not stop the stream
            print(f"kernel-forwarder: could not read an event ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
            continue
        if rec is None or not dedupe.first(rec):
            continue
        if rec["ts"]:
            rec["lag_ms"] = round(max(0.0, time.time() - rec["ts"]) * 1000, 1)
            if not a.dry_run:
                lag.add(rec["lag_ms"])
        if a.dry_run:
            print(json.dumps(rec))
        else:
            pending.acquire()
            pool.submit(_send, rec).add_done_callback(lambda _: pending.release())


if __name__ == "__main__":
    main()
