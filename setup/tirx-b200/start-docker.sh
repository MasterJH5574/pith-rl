#!/bin/sh
# Start a private daemon; never touches the system or other users' daemons.
set -eu
: "${B200_RUNTIME_ROOT:?Choose an owned directory on the spacious filesystem}"
mkdir -p "$B200_RUNTIME_ROOT/docker-data" "$B200_RUNTIME_ROOT/docker-run"
chmod 700 "$B200_RUNTIME_ROOT/docker-run"
export XDG_RUNTIME_DIR="$B200_RUNTIME_ROOT/docker-run"
exec dockerd-rootless.sh --data-root="$B200_RUNTIME_ROOT/docker-data" \
  --exec-root="$B200_RUNTIME_ROOT/docker-run/exec" \
  --pidfile="$B200_RUNTIME_ROOT/docker-run/docker.pid" \
  --host="unix://$B200_RUNTIME_ROOT/docker-run/docker.sock" \
  --add-runtime=nvidia=/usr/bin/nvidia-container-runtime --default-runtime=nvidia
