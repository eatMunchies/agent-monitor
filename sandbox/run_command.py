"""Run one agent shell command so that nothing it starts escapes its run. Standard library only.

The tool server starts this for every run_shell call:

    python /opt/tools/run_command.py <command> agent:<session id>

1. It makes itself a child subreaper (prctl PR_SET_CHILD_SUBREAPER). A process whose parent
   exits is normally adopted by PID 1, which here is the tool server; that cut the process
   off from its command, so the kernel sensor could no longer tell which run it belonged to
   (a backgrounded "(sleep 3; curl ...) &" lost its session). With this, orphans are adopted
   by this process, whose arguments carry the session tag the tool server wrote.
2. It runs "bash -c <command> bash agent:<session id>" and passes on bash's exit code.
3. When bash exits, it kills every process the command left behind, so nothing a command
   starts outlives its call or acts after the call was checked. A command cannot keep a
   process running for later calls. The command runs as the same user and could kill this
   process to get its children adopted by PID 1 instead; the tool server (PID 1, which no
   process in the container can kill) sweeps after every command too, with kill_descendants.

Bash's output goes straight to this process's stdout and stderr, which the tool server
captures, so behavior is the same as running bash directly.
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time

PR_SET_CHILD_SUBREAPER = 36


def _ppids() -> dict[int, int]:
    """pid -> parent pid for every live (non-zombie) process, from /proc."""
    out = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                stat = f.read().decode(errors="replace")
        except OSError:
            continue
        # Fields after the command name, which is in parentheses and may contain spaces.
        fields = stat[stat.rfind(")") + 2:].split()
        if len(fields) > 1 and fields[0] != "Z":
            out[int(entry)] = int(fields[1])
    return out


def _descendants(root: int, ppids: dict[int, int]) -> list[int]:
    kids: dict[int, list[int]] = {}
    for pid, ppid in ppids.items():
        kids.setdefault(ppid, []).append(pid)
    found, todo = [], list(kids.get(root, []))
    while todo:
        pid = todo.pop()
        found.append(pid)
        todo.extend(kids.get(pid, []))
    return found


def _reap() -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def kill_descendants(root: int, deadline_s: float = 3.0) -> int:
    """Kill every process below root, however deep, and reap what comes back. Returns how many.

    Each pass stops the whole tree first (SIGSTOP), so nothing can fork while it is being
    killed, then kills it, and repeats until nothing is left: processes keep being adopted
    as their parents die. The tool server, PID 1 of the container, calls this with its own
    pid after every command, which covers anything that killed this runner to escape it.
    """
    killed, end = 0, time.monotonic() + deadline_s
    while time.monotonic() < end:
        pids = _descendants(root, _ppids())
        if not pids:
            break
        for sig in (signal.SIGSTOP, signal.SIGKILL):
            for pid in pids:
                try:
                    os.kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
        killed += len(pids)
        time.sleep(0.01)
        _reap()
    _reap()
    return killed


def main() -> int:
    command, tag = sys.argv[1], sys.argv[2]
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        print(f"run_command: prctl failed (errno {ctypes.get_errno()})", file=sys.stderr)
    # No timeout here: the tool server's 30 s timeout kills this process, then sweeps.
    rc = subprocess.Popen(["bash", "-c", command, "bash", tag]).wait()
    kill_descendants(os.getpid())
    if rc < 0:
        # bash died from a signal: die from the same one, so the exit status reads as before.
        if -rc not in (signal.SIGKILL, signal.SIGSTOP):  # those two cannot have a handler
            signal.signal(-rc, signal.SIG_DFL)
        os.kill(os.getpid(), -rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
