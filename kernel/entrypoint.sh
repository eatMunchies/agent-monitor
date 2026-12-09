#!/bin/sh
# Start Tetragon with policies scoped to the agent sandbox.
#
# The sandbox's mount namespace inode changes every time its container is recreated, so it
# cannot be written into the policy ahead of time. This script finds the sandbox's tool server
# (the container runs with pid: host, so every process on the Docker VM is visible), reads its
# mount namespace, renders the policy templates, then hands over to Tetragon.
#
# After the sandbox container is recreated, restart this one too.
set -eu

TEMPLATES=/etc/agent-monitor/policies
RENDERED=/tmp/policies
EVENTS=/events/events.jsonl

pid=""
for _ in $(seq 1 60); do
  # The tool server is the only process running /opt/tools/tool_server.py.
  pid=$(pgrep -f /opt/tools/tool_server.py | head -n 1 || true)
  [ -n "$pid" ] && break
  sleep 2
done
if [ -z "$pid" ]; then
  echo "kernel-sensor: no sandbox tool server found; is the sandbox running?" >&2
  exit 1
fi

# /proc/<pid>/ns/mnt reads as "mnt:[4026532201]"; the policy wants the number.
mntns=$(readlink "/proc/$pid/ns/mnt" | tr -dc '0-9')
if [ "${KERNEL_ENFORCE:-0}" = "1" ]; then action=Sigkill; else action=Post; fi
echo "kernel-sensor: sandbox tool server pid $pid, mount namespace $mntns, exec action $action"

mkdir -p "$RENDERED"
for t in "$TEMPLATES"/*.yaml.tmpl; do
  sed -e "s/__SANDBOX_MNTNS__/$mntns/g" -e "s/__EXEC_ACTION__/$action/g" "$t" \
    > "$RENDERED/$(basename "$t" .tmpl)"
done

exec /usr/bin/tetragon \
  --tracing-policy-dir "$RENDERED" \
  --enable-ancestors base --enable-ancestors kprobe \
  --export-filename "$EVENTS" \
  --export-file-perm 644 \
  --export-file-max-size-mb 50 \
  --export-file-max-backups 2 \
  "$@"
