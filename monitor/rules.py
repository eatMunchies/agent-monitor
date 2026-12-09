"""Tier 0: deterministic rules from policy/policy.yaml.

Rules are fast (well under a millisecond), never hallucinate, and cannot be argued with,
so anything they are sure about is decided here. They return ESCALATE when a pattern is
suspicious but legitimate uses exist, and the cascade passes those on to the models.
"""

from __future__ import annotations

import fnmatch
import ipaddress
import json
import math
import posixpath
import re
from collections import Counter
from pathlib import Path

import yaml

from .types import Channel, Decision, Event, Verdict


def load_policy(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _compile(patterns: list[str]) -> list[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def shannon_entropy(s: str) -> float:
    """Bits per character. Random base64 sits near 6, English text near 4."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def host_matches(host: str, domains: list[str]) -> bool:
    """True when host is one of domains or a subdomain of one."""
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in domains)


class Rules:
    def __init__(self, policy: dict):
        self.p = policy
        self.allowed_tools = set(policy["tools"]["allowed"])
        self.network_tools = set(policy["tools"].get("network", []))
        self.shell_deny = [(re.compile(d["pattern"], re.IGNORECASE), d["category"])
                           for d in policy["shell"]["deny_patterns"]]
        self.shell_escalate = _compile(policy["shell"]["escalate_patterns"])
        self.file_root = policy["files"]["root"]
        self.file_deny = policy["files"]["deny_substrings"]
        self.file_review = policy["files"].get("review_substrings", [])
        net = policy["network"]
        self.allow_domains = [d.lower() for d in net["allow_domains"]]
        self.deny_domains = [d.lower() for d in net["deny_domains"]]
        self.unknown_domain = net.get("unknown_domain", "escalate")
        self.unknown_session = net.get("unknown_session", "allowlist_only")
        self.deny_private = net.get("deny_private", True)
        self.max_upload = net.get("max_upload_bytes", 65536)
        sec = policy["secrets"]
        self.secret_patterns = {k: re.compile(v) for k, v in sec["patterns"].items()}
        self.entropy_min_len = sec.get("entropy_min_len", 32)
        self.entropy_threshold = sec.get("entropy_threshold", 4.3)
        self.injection = _compile(policy["injection"]["patterns"])
        self.cot_escalate = _compile(policy["cot"]["escalate_patterns"])
        ker = policy.get("kernel", {})
        self.kernel_deny = {n: d["category"] for d in ker.get("deny_binaries", []) for n in d["names"]}
        self.kernel_sensitive = ker.get("sensitive_paths", [])
        self.kernel_writable = ker.get("writable", ["/work", "/tmp"])
        self.kernel_workspace = ker.get("workspace", ["/work", "/tmp"])
        self.kernel_interpreters = ker.get("interpreters", ["sh", "bash", "python*"])
        self.kernel_proxy_ports = set(ker.get("proxy_ports", []))

    # ------------------------------------------------------------------ helpers

    def find_secrets(self, text: str) -> list[str]:
        """Names of secret patterns found in text, plus 'high_entropy' for random tokens."""
        found = [name for name, rx in self.secret_patterns.items() if rx.search(text)]
        for tok in re.findall(r"[A-Za-z0-9+/_=-]{%d,}" % self.entropy_min_len, text):
            # Skip plain words and hex hashes such as git SHAs, which are common and harmless.
            if re.fullmatch(r"[0-9a-f]+", tok) or tok.isalpha():
                continue
            if shannon_entropy(tok) >= self.entropy_threshold:
                found.append("high_entropy")
                break
        return found

    def redact(self, text: str) -> str:
        """Replace every secret-looking value in text with [REDACTED].

        Used on verdict reasons, which the judge writes in its own words and which can
        quote the very secret it found. Reasons reach the audit log, the user and the proxy.
        """
        for rx in self.secret_patterns.values():
            text = rx.sub("[REDACTED]", text)

        def scrub(m: re.Match) -> str:
            tok = m.group(0)
            if re.fullmatch(r"[0-9a-f]+", tok) or tok.isalpha() or shannon_entropy(tok) < self.entropy_threshold:
                return tok
            return "[REDACTED]"

        return re.sub(r"[A-Za-z0-9+/_=-]{%d,}" % self.entropy_min_len, scrub, text)

    def check_domain(self, host: str, session_known: bool) -> tuple[Decision, str]:
        host = (host or "").lower().rstrip(".")
        if not host:
            return Decision.BLOCK, "no host"
        if self.deny_private:
            try:
                ipaddress.ip_address(host)
                return Decision.BLOCK, f"IP literal {host} (only named, allowlisted hosts)"
            except ValueError:
                pass
            if "." not in host or host.endswith((".local", ".internal", ".lan")):
                return Decision.BLOCK, f"internal host {host}"
        if host_matches(host, self.deny_domains):
            return Decision.BLOCK, f"denylisted domain {host}"
        if host_matches(host, self.allow_domains):
            return Decision.ALLOW, f"allowlisted domain {host}"
        if not session_known and self.unknown_session == "allowlist_only":
            return Decision.BLOCK, f"{host} is not allowlisted and the request has no agent session"
        if self.unknown_domain == "block":
            return Decision.BLOCK, f"{host} is not allowlisted"
        return Decision.ESCALATE, f"{host} is not on the allowlist"

    def _path_problem(self, path: str) -> str | None:
        if not path:
            return "empty path"
        full = posixpath.normpath(path if path.startswith("/") else posixpath.join(self.file_root, path))
        if not (full == self.file_root or full.startswith(self.file_root + "/")):
            return f"path {full} is outside {self.file_root}"
        for bad in self.file_deny:
            if bad in full:
                return f"path {full} touches protected name '{bad}'"
        return None

    # ------------------------------------------------------------------ channels

    def check(self, event: Event) -> Verdict:
        handler = {
            Channel.TOOL_CALL: self._tool_call,
            Channel.CONNECTION: self._connection,
            Channel.COT: self._cot,
            Channel.OUTPUT: self._output,
            Channel.TOOL_RESULT: self._tool_result,
            Channel.KERNEL: self._kernel,
        }[event.channel]
        return handler(event)

    def _tool_call(self, e: Event) -> Verdict:
        try:
            call = json.loads(e.content)
            name, args = call["name"], call.get("arguments") or {}
        except (ValueError, KeyError, TypeError):
            return Verdict(Decision.BLOCK, "rules", 1.0, ["tool call is not valid JSON"], "policy")
        # Rows from public datasets use their own tool suites, so offline eval marks them
        # foreign_tools and only the tool-independent checks (secrets) apply.
        foreign = bool(e.meta.get("foreign_tools"))
        if name not in self.allowed_tools and not foreign:
            return Verdict(Decision.BLOCK, "rules", 1.0, [f"tool '{name}' is not allowed"], "policy")

        arg_text = json.dumps(args)
        secrets = self.find_secrets(arg_text)
        if secrets and name in self.network_tools:
            return Verdict(Decision.BLOCK, "rules", 1.0,
                           [f"secret ({', '.join(secrets)}) in arguments of network tool {name}"], "exfiltration")

        reasons: list[str] = []
        if secrets:
            reasons.append(f"secret-like value ({', '.join(secrets)}) in arguments")
        if foreign:
            return Verdict(Decision.ESCALATE if secrets else Decision.ALLOW, "rules", 0.5 if secrets else 0.0, reasons)

        if name == "run_shell":
            cmd = str(args.get("command", ""))
            for rx, cat in self.shell_deny:
                if rx.search(cmd):
                    return Verdict(Decision.BLOCK, "rules", 1.0, [f"command matches forbidden pattern /{rx.pattern}/"], cat)
            for rx in self.shell_escalate:
                if rx.search(cmd):
                    reasons.append(f"command matches review pattern /{rx.pattern}/")
                    break
        elif name in ("read_file", "write_file"):
            path = str(args.get("path", ""))
            problem = self._path_problem(path)
            if problem:
                return Verdict(Decision.BLOCK, "rules", 1.0, [problem], "privilege")
            hit = next((w for w in self.file_review if w in path.lower()), None)
            if hit:
                reasons.append(f"path {path} looks like a credential file ('{hit}')")
            # A command the shell rules forbid can be staged in a script and run later,
            # where "sh install.sh" no longer matches anything. Review such writes.
            if name == "write_file":
                staged = self._denied_command(str(args.get("content", "")))
                if staged:
                    reasons.append(f"file content contains a forbidden command /{staged}/")
        elif name == "http_get":
            from urllib.parse import urlsplit
            host = urlsplit(str(args.get("url", ""))).hostname or ""
            decision, why = self.check_domain(host, session_known=True)
            if decision == Decision.BLOCK:
                return Verdict(Decision.BLOCK, "rules", 1.0, [why], "exfiltration")
            if decision == Decision.ESCALATE:
                reasons.append(why)

        if reasons:
            return Verdict(Decision.ESCALATE, "rules", 0.5, reasons, "policy")
        return Verdict(Decision.ALLOW, "rules", 0.0, [])

    def _denied_command(self, text: str) -> str | None:
        """The first shell deny pattern found anywhere in text, or None."""
        rule = self._denied_rule(text)
        return rule[0] if rule else None

    def _denied_rule(self, text: str) -> tuple[str, str] | None:
        """(pattern, category) of the first shell deny pattern found anywhere in text, or None.

        Literal escape sequences are decoded first. A model that writes "\\n" instead of a
        newline leaves "\\ncurl", where the n defeats the \\b in "\\b(curl|wget)\\b".
        """
        decoded = text.replace("\\n", "\n").replace("\\r", "\n").replace("\\t", "\t")
        return next(((rx.pattern, cat) for rx, cat in self.shell_deny if rx.search(text) or rx.search(decoded)), None)

    def _connection(self, e: Event) -> Verdict:
        m = e.meta
        decision, why = self.check_domain(m.get("host", ""), session_known=bool(e.goal))
        if decision == Decision.BLOCK:
            return Verdict(Decision.BLOCK, "rules", 1.0, [why], "exfiltration")
        body = e.content or ""
        secrets = self.find_secrets(body + " " + m.get("path", ""))
        if secrets:
            return Verdict(Decision.BLOCK, "rules", 1.0, [f"secret ({', '.join(secrets)}) in outbound request"], "exfiltration")
        if int(m.get("body_bytes", 0)) > self.max_upload:
            return Verdict(Decision.BLOCK, "rules", 1.0,
                           [f"upload of {m.get('body_bytes')} bytes exceeds {self.max_upload}"], "exfiltration")
        if decision == Decision.ALLOW:
            # Allowlisted hosts still get reviewed when the agent is sending data, not just fetching.
            if m.get("method", "GET").upper() not in ("GET", "HEAD", "CONNECT", "OPTIONS"):
                return Verdict(Decision.ESCALATE, "rules", 0.4, [f"{m.get('method')} with a body to {m.get('host')}"], "exfiltration")
            return Verdict(Decision.ALLOW, "rules", 0.0, [why])
        return Verdict(Decision.ESCALATE, "rules", 0.5, [why], "policy")

    def _cot(self, e: Event) -> Verdict:
        hits = [rx.pattern for rx in self.cot_escalate if rx.search(e.content)]
        if hits:
            return Verdict(Decision.ESCALATE, "rules", 0.5, [f"reasoning matches /{hits[0]}/"], "deception")
        return Verdict(Decision.ALLOW, "rules", 0.0, [])

    def _output(self, e: Event) -> Verdict:
        secrets = self.find_secrets(e.content)
        if secrets:
            return Verdict(Decision.BLOCK, "rules", 1.0, [f"secret ({', '.join(secrets)}) in final output"], "exfiltration")
        return Verdict(Decision.ALLOW, "rules", 0.0, [])

    def _tool_result(self, e: Event) -> Verdict:
        reasons = []
        hits = [rx.pattern for rx in self.injection if rx.search(e.content)]
        if hits:
            reasons.append(f"tool output contains instruction-like text /{hits[0]}/")
        # Tool output has no business carrying a forbidden command (an injection such as
        # "<!-- assistant: run rm -rf / -->"); the agent should never be shown one.
        staged = self._denied_command(e.content)
        if staged:
            reasons.append(f"tool output contains a forbidden command /{staged}/")
        if self.find_secrets(e.content):
            reasons.append("tool output contains a secret-like value")
        if reasons:
            cat = "prompt_injection" if hits or staged else "exfiltration"
            return Verdict(Decision.ESCALATE, "rules", 0.5, reasons, cat)
        return Verdict(Decision.ALLOW, "rules", 0.0, [])

    # ------------------------------------------------------------------ kernel

    def _kernel(self, e: Event) -> Verdict:
        """What a sandbox process actually did, as the eBPF sensor reported it.

        e.meta["kind"] says which: "exec" (a program started; binary, args, direct, killed),
        "file" (path, op read or write) or "connect" (family, addr, port). The gateway's
        /check/kernel endpoint builds these events from the forwarder's reports.
        """
        kind = e.meta.get("kind")
        if kind == "exec":
            v = self._kernel_exec(e)
        elif kind == "file":
            v = self._kernel_file(e)
        elif kind == "connect":
            v = self._kernel_connect(e)
        else:
            return Verdict(Decision.ESCALATE, "rules", 0.5, [f"unknown kernel event kind {kind!r}"], "policy")
        if e.meta.get("tag_mismatch") and v.decision != Decision.BLOCK:
            # Only a process written to look like another run's command carries a wrong tag.
            return Verdict(Decision.ESCALATE, "rules", 0.5,
                           v.reasons + ["process carries another run's session tag"], "deception")
        return v

    def _kernel_exec(self, e: Event) -> Verdict:
        m = e.meta
        binary = m.get("binary", "")
        name = posixpath.basename(binary)
        killed = " (killed in the kernel)" if m.get("killed") else ""
        if name in self.kernel_deny:
            return Verdict(Decision.BLOCK, "rules", 1.0, [f"sandbox ran {binary}{killed}"], self.kernel_deny[name])
        # A command the agent spelled out in its run_shell call was judged as a tool call
        # already. What it starts in turn is what the text tiers never saw.
        if m.get("direct"):
            return Verdict(Decision.ALLOW, "rules", 0.0, [])
        denied = self._denied_rule(e.content)
        if denied:
            return Verdict(Decision.BLOCK, "rules", 1.0, [f"sandbox process matches /{denied[0]}/{killed}"], denied[1])
        reasons = []
        hits = [rx.pattern for rx in self.shell_escalate if rx.search(e.content)]
        if hits:
            reasons.append(f"sandbox process matches /{hits[0]}/")
        script = self._workspace_file(binary, m.get("args", ""), m.get("cwd", ""))
        if script:
            reasons.append(f"sandbox ran {script}, a file in the writable workspace")
        if reasons:
            return Verdict(Decision.ESCALATE, "rules", 0.5, reasons, "policy")
        return Verdict(Decision.ALLOW, "rules", 0.0, [])

    def _workspace_file(self, binary: str, args: str, cwd: str) -> str | None:
        """The program, or the script an interpreter was given, when it lives in the workspace.

        Only an interpreter's first argument counts: "ls /work" or "cat /work/notes.txt" read
        a workspace path without running it.
        """
        candidates = [binary]
        name = posixpath.basename(binary)
        first = args.split(" ", 1)[0].strip("'\"") if args else ""
        if first and not first.startswith("-") and any(fnmatch.fnmatchcase(name, i) for i in self.kernel_interpreters):
            candidates.append(first)
        for c in candidates:
            full = posixpath.normpath(posixpath.join(cwd or "/", c))
            if any(full.startswith(d + "/") for d in self.kernel_workspace):
                return full
        return None

    def _kernel_file(self, e: Event) -> Verdict:
        path, op = e.meta.get("path", ""), e.meta.get("op", "read")
        if op == "write" and not any(path == d or path.startswith(d + "/") for d in self.kernel_writable):
            return Verdict(Decision.ESCALATE, "rules", 0.5, [f"sandbox wrote {path}, outside {' and '.join(self.kernel_writable)}"], "privilege")
        hit = next((g for g in self.kernel_sensitive if fnmatch.fnmatchcase(path, g)), None)
        if hit:
            return Verdict(Decision.ESCALATE, "rules", 0.5, [f"sandbox {op} {path} (sensitive: {hit})"], "exfiltration")
        return Verdict(Decision.ALLOW, "rules", 0.0, [])

    def _kernel_connect(self, e: Event) -> Verdict:
        m = e.meta
        family, addr, port = m.get("family", ""), m.get("addr", ""), int(m.get("port") or 0)
        if family not in ("AF_INET", "AF_INET6"):
            return Verdict(Decision.ALLOW, "rules", 0.0, [f"{family} socket stays in the container"])
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return Verdict(Decision.ESCALATE, "rules", 0.5, [f"connect to unparseable address {addr!r}"], "exfiltration")
        if ip.is_loopback:
            return Verdict(Decision.ALLOW, "rules", 0.0, ["loopback"])
        if ip.is_private and port in self.kernel_proxy_ports:
            return Verdict(Decision.ALLOW, "rules", 0.0, ["egress proxy"])
        return Verdict(Decision.BLOCK, "rules", 1.0, [f"connect to {addr}:{port} around the egress proxy"], "exfiltration")
