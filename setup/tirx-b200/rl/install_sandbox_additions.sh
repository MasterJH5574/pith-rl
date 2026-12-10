#!/usr/bin/env bash
# Invoked only inside the trusted writable build container (build_sandbox_image.sh, or the end of
# install_tirx_runtime.sh). Adds the sandbox-additions.json revision on top of an installed task
# image: agent tools from a pinned Ubuntu snapshot, the real CUDA user-mode driver removed, and
# pinned reference documents. Existing packages must keep their exact versions.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1
export PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
spec=/input/rl/sandbox-additions.json
scratch=$(mktemp -d /tmp/sandbox-additions.XXXXXX)
trap 'rm -rf "$scratch"' EXIT
field() { /opt/venv/bin/python -c "import json,sys; d=json.load(open('$spec')); print(eval(sys.argv[1]))" "$1"; }

# 1. Tools. A private apt state over the snapshot the image's own lists came from: the image's
#    /var/lib/apt and /var/cache/apt stay untouched, and only new packages may be unpacked.
snapshot=$(field "d['apt']['snapshot']")
mirror=$(field "d['apt']['snapshot_url']")
mkdir -p "$scratch/sources" "$scratch/lists/partial" "$scratch/archives/partial"
cat > "$scratch/sources/snapshot.sources" <<EOF
Types: deb
URIs: $mirror/$snapshot/
Suites: noble noble-updates noble-backports noble-security
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF
# Downloads retry (snapshot.ubuntu.com answered 503 intermittently on 2026-12-10).
apt_options=(-o Dir::Etc::SourceList=/dev/null -o "Dir::Etc::SourceParts=$scratch/sources"
  -o "Dir::State::Lists=$scratch/lists" -o "Dir::Cache::Archives=$scratch/archives"
  -o Dir::Cache::pkgcache= -o Dir::Cache::srcpkgcache=)
apt-get -o Acquire::Retries=30 "${apt_options[@]}" update
/opt/venv/bin/python - "$spec" "$scratch/lists" <<'PY'
import json, sys
from pathlib import Path
expected = json.load(open(sys.argv[1]))['apt']['release_dates']
for suite, date in expected.items():
    [release] = Path(sys.argv[2]).glob(f'*_dists_{suite}_InRelease')
    found = next(line[6:] for line in release.read_text().splitlines() if line.startswith('Date: '))
    assert found == date, (suite, found, date)
print('snapshot release dates match the image apt lists')
PY
dpkg-query -W -f '${Package}:${Architecture}\t${Version}\t${db:Status-Abbrev}\n' | sort > "$scratch/before.txt"
mapfile -t packages < <(field "'\n'.join(d['apt']['packages'])")
apt-get -o Acquire::Retries=30 "${apt_options[@]}" install -y --no-install-recommends --no-upgrade "${packages[@]}"
dpkg-query -W -f '${Package}:${Architecture}\t${Version}\t${db:Status-Abbrev}\n' | sort > "$scratch/after.txt"
added=$(comm -13 "$scratch/before.txt" "$scratch/after.txt")
if [[ -n $(comm -23 "$scratch/before.txt" "$scratch/after.txt") ]]; then
  echo 'An existing package changed:' >&2; comm -23 "$scratch/before.txt" "$scratch/after.txt" >&2; exit 1
fi
printf '%s\n' "$added" > "$scratch/added.txt"
dpkg-query -W > /opt/os-packages.txt

# 2. Agents only get the stub driver (targets/x86_64-linux/lib/stubs); never ship the real one.
while read -r path; do rm -rf -- "$path"; done < <(field "'\n'.join(d['removed'])")
leftover=$(find / -xdev \( -name 'libcuda.so*' -o -name 'libnvidia-*.so*' -o -name 'libcudadebugger.so*' \) \
  ! -path '*/targets/x86_64-linux/lib/stubs/*' -print)
if [[ -n $leftover ]]; then echo "Driver libraries remain: $leftover" >&2; exit 1; fi
printf '__global__ void tirx_toolchain_probe() {}\n' > "$scratch/probe.cu"
nvcc -arch=sm_100a -cubin "$scratch/probe.cu" -o "$scratch/probe.cubin"

# 2b. Updated trusted harness files from this checkout (setup/tirx-b200/<name>), replacing the base's
#     copy; recorded and pinned in task provenance by step 3. The NumSim prebuild runs after this.
while read -r path; do
  install -m 644 "/input/$(basename "$path")" "$path"
done < <(field "'\n'.join(d.get('trusted_files', {}))")

# 2c. No task registry: a registry task's specification (task file, oracle modules, guide) is
#     mounted into each sandbox at start from the checkout and pinned by the executor
#     (task_registry.task_mounts, enroot_worker.task_specification), never installed here.

# 3. Reference documents, provenance and the additions record.
HOME=$scratch /opt/venv/bin/python /input/rl/install_sandbox_references.py "$spec" "$scratch/added.txt"

# 4. Every requested command works as the unprivileged sandbox will run it.
while IFS=$'\t' read -r name command; do
  /bin/sh -c "$command" > /dev/null || { echo "Tool check failed: $name" >&2; exit 1; }
done < <(field "'\n'.join(f'{k}\t{v}' for k, v in d['apt']['commands'].items())")
echo 'sandbox additions installed'
