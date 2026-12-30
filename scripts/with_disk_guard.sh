#!/usr/bin/env bash
# Runs a command and stops it if free space on the Windows drive drops below 4 GB.
# usage: with_disk_guard.sh command [args...]
set -uo pipefail
min_mb="${MIN_FREE_MB:-4096}"
setsid "$@" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  free_mb=$(df -m --output=avail /mnt/c | tail -1)
  if [ "$free_mb" -lt "$min_mb" ]; then
    echo "DISK GUARD: only ${free_mb} MB free, stopping: $*" >&2
    kill -TERM -- "-$pid"
    exit 75
  fi
  sleep 2
done
wait "$pid"
