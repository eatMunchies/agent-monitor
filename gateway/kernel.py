"""What the gateway knows about the eBPF kernel sensor (docs/kernel.md).

Two questions the agent loop needs answered:

1. **Is the sensor working right now?** Silence from the sensor must never read as "nothing
   bad happened". The status is built from two signals:
   - a heartbeat the forwarder sends every few seconds, carrying how long ago the sensor
     last wrote to its events file (it writes constantly while it runs: every process on
     the VM is an event), and
   - per-call evidence: every run_shell starts a bash tagged with the session, so a
     run_shell whose bash exec never arrives means the sensor missed it.
2. **Have this call's kernel verdicts arrived?** After a sandbox call returns, its events
   are still on their way (export lag, measured 7 to 98 ms) and an escalated one may be
   with the judge. `settle()` waits for them, bounded.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import Session

LIVE, DOWN, OFF = "live", "down", "off"


@dataclass
class KernelStatus:
    heartbeat_stale_s: float = 15.0   # no heartbeat for this long: the forwarder is gone
    events_stale_s: float = 60.0      # sensor wrote nothing for this long: Tetragon is gone
    last_heartbeat: float = 0.0       # time.time() of the last heartbeat; 0 means never
    events_age_s: float | None = None  # from that heartbeat
    last_evidence: float = 0.0        # last time any run's tagged bash exec arrived (for /health)
    last_miss: float = 0.0            # last time any run's bash exec did not arrive (for /health)
    reason: str = "no heartbeat from the kernel forwarder yet"
    in_flight: int = 0                # kernel checks still running, any session (the eval waits for 0)

    def heartbeat(self, events_age_s: float | None) -> None:
        self.last_heartbeat, self.events_age_s = time.time(), events_age_s

    def evidence(self, s: "Session | None" = None) -> None:
        self.last_evidence = time.time()
        if s is not None:
            s.kernel_evidence_at = self.last_evidence

    def miss(self, s: "Session | None" = None) -> None:
        self.last_miss = time.time()
        if s is not None:
            s.kernel_miss_at = self.last_miss

    def status(self, s: "Session | None" = None) -> str:
        """live, down (was heard from, is not working now) or off (never heard from).

        With a session, a missed shell command counts only against that run: one run cannot
        make the sensor look down for another (or clear another's miss). Without one (for
        /health), the latest miss or evidence from any run is used.
        """
        now = time.time()
        if not self.last_heartbeat:
            self.reason = "no heartbeat from the kernel forwarder yet"
            return OFF
        if now - self.last_heartbeat > self.heartbeat_stale_s:
            self.reason = f"no forwarder heartbeat for {now - self.last_heartbeat:.0f}s"
            return DOWN
        if self.events_age_s is None or self.events_age_s > self.events_stale_s:
            self.reason = ("the sensor has written no events file" if self.events_age_s is None
                           else f"the sensor wrote nothing for {self.events_age_s:.0f}s")
            return DOWN
        missed, seen = ((s.kernel_miss_at, s.kernel_evidence_at) if s is not None
                        else (self.last_miss, self.last_evidence))
        if missed > seen:
            self.reason = "the last shell command produced no kernel event"
            return DOWN
        self.reason = ""
        return LIVE

    def to_dict(self) -> dict:
        st = self.status()
        return {"status": st, "reason": self.reason,
                "heartbeat_age_s": round(time.time() - self.last_heartbeat, 1) if self.last_heartbeat else None,
                "events_age_s": self.events_age_s, "checks_in_flight": self.in_flight}


STATUS = KernelStatus()


@dataclass(frozen=True)
class KernelWait:
    """How long the agent loop waits for a call's kernel verdicts (KERNEL_* settings)."""
    grace_s: float = 1.0        # for a run_shell's bash exec to arrive before calling it missed
    quiet_s: float = 0.25       # with no new entry before the call counts as settled
    judge_wait_s: float = 60.0  # extra time for escalated kernel events still with the judge


SETTLED, MISSED, CAPPED = "settled", "missed", "capped"


def _is_shell_exec(meta: dict) -> bool:
    return meta.get("kind") == "exec" and bool(meta.get("direct")) and meta.get("binary", "").endswith("/bash")


async def settle(s: "Session", start: int, tool: str | None, wait: KernelWait, poll_s: float = 0.02) -> str:
    """Wait for a finished sandbox call's kernel verdicts, never longer than grace + judge wait.

    start is the length of Session.kernel when the call began. Waits until:
    - for run_shell, the call's tagged bash exec has arrived (if it has not after grace_s,
      and no check for the session is still running, the run's sensor status goes down and
      this returns MISSED),
    - no new entry has arrived for quiet_s (the command's children trail the bash), and
    - no kernel check for this session is still running (an escalated event may be with the
      judge).
    tool None (before the final answer) only waits for quiet. Hitting the hard cap returns
    CAPPED: a background process can keep events coming forever. Whatever arrives after this
    returns is still acted on, at the run's next step (agent.py, _take_kernel).
    """
    t0 = time.monotonic()
    cap = wait.grace_s + wait.judge_wait_s
    seen_shell = tool != "run_shell"
    last_count, last_change = len(s.kernel), t0
    while True:
        now = time.monotonic()
        if not seen_shell and any(_is_shell_exec(e.meta) for e, _ in s.kernel[start:]):
            seen_shell = True
        if len(s.kernel) != last_count:
            last_count, last_change = len(s.kernel), now
        if not seen_shell and ((now - t0 > wait.grace_s and s.kernel_pending == 0) or now - t0 > cap):
            STATUS.miss(s)
            return MISSED
        if seen_shell and now - last_change >= wait.quiet_s and s.kernel_pending == 0:
            return SETTLED
        if now - t0 > cap:
            return CAPPED
        await asyncio.sleep(poll_s)
