#!/bin/sh
# No GPU or network; source is imported only inside the restricted CPU container.
set -eu
: "${DOCKER_HOST:?Select the private Docker endpoint}"
docker run --rm -i --runtime=runc --network=none --read-only \
  --cap-drop=ALL --security-opt=no-new-privileges --user=65534:65534 \
  --memory=8g --cpus=4 --pids-limit=256 \
  --tmpfs /workspace:rw,exec,size=2g,mode=1777 \
  --tmpfs /tmp:rw,exec,size=2g,mode=1777 --entrypoint /bin/sh \
  tirx-rollout:b200-check-runner -c \
  'mkdir /workspace/cargo; cp -r /opt/cargo/registry /workspace/cargo/; CARGO_HOME=/workspace/cargo python /opt/check_and_dump.py' < "$1"
