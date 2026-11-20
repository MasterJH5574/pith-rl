#!/usr/bin/env bash
# Run in a detached tmux session, independently of a Codex tool process.
set -euo pipefail
: "${B200_RUNTIME_ROOT:?Source runtime-env.sh first}"
exec 9>"$B200_RUNTIME_ROOT/docker-run/supervisor.lock"
flock -n 9 || exit 0
export DOCKER_HOST="unix://$B200_RUNTIME_ROOT/docker-run/docker.sock"
while true; do
    # An already healthy owned daemon must not be started a second time.
    root=$(timeout 15 docker --host "$DOCKER_HOST" info --format '{{.DockerRootDir}}' 2>/dev/null) || root=
    if [[ "$root" == "$B200_RUNTIME_ROOT/docker-data" ]]; then
        sleep 15
        continue
    fi
    date -u '+%Y-%m-%dT%H:%M:%SZ starting private Docker daemon'
    set +e
    "$B200_RUNTIME_ROOT/start-docker.sh"
    code=$?
    set -e
    printf 'Private Docker exited (%s); retrying in 5 seconds\n' "$code"
    sleep 5
done
