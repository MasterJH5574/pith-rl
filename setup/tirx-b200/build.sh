#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
: "${DOCKER_HOST:?Set the explicitly selected private Docker endpoint}"
docker build -f setup/tirx-b200/Dockerfile -t tirx-rollout:b200-v1 .
