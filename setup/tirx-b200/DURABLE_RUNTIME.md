Current continuation: `rc2-20261112/` (TIRx rc2, FFI 0.1.16, harness e7e4c8af7). [Validation and live study](../../artifacts/tirx-b200/rc2-20261112/README.md). Earlier runtime snapshots below remain preserved.

# Permanent runtime

The current standalone compiler/tools and exported task images are in
`rc0-20261110/`. See the [validated migration](../../artifacts/tirx-b200/rc0-20261110/README.md).
The older snapshots below remain available for historical reproduction.

The current runtime is saved at
`/raid/user_data/ruihangl/pith-rl-runtime`, outside the Git checkout and temporary
directories. This protects against `/tmp` and `/var/tmp` cleanup; it is a local
disk copy, not an off-machine backup.

| Saved material | Location under the runtime root |
|---|---|
| Exact inference environment: Torch 2.10.0+cu130, Transformers 5.3.0, FLA and kcoral | `inference-20261101/` |
| Native CPU TIRx tools: TVM, TIRx harness/zoo, CPU Torch | `native-tools-20261101/` |
| DeepSeek harness 0.2.1rc2 and original headless profile | `deepseek-harness/` |
| Codex 0.165.0 executable; uv installer | `bin/codex-0.165.0`, `uv` |
| Active private Docker image layers and daemon state | `docker-data/`, `docker-run/` |
| Both pinned GEMM/attention images, exported together | `snapshots/20261101/task-images.tar` |
| Python environments and harness binaries, archived together | `snapshots/20261101/python-environments.tar.gz` |
| Full package locks, source/build snapshots, image IDs, checksums and validation | `snapshots/20261101/` |
| Downloaded package cache and future compiler caches | `uv-cache/`, `cache/` |

Qwen weights already live at `/raid/catalyst/models/Qwen3.8-27B`; their existing
manifest is included in the snapshot, but the weights are not duplicated.
The repository, raw trajectories, and sealed trajectory archives already live
under `/raid/user_data/ruihangl/pith-rl`. Credentials and private account homes
are not included in these runtime archives.

## Use

From the repository root:

```sh
source setup/tirx-b200/runtime-env.sh
"$B200_PYTHON" -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'
docker info --format '{{.DockerRootDir}}'
```

The shell file selects the permanent Python, Docker endpoint, harness, and cache
paths. Select an idle inference GPU explicitly as described in the main README.
No GPU is allocated by sourcing it. Existing experiments retain their original
process environments until they finish; the source file affects new launches.

The shared numerical judge is an external service at `127.0.0.1:8901` and still
requires a usable B200. Its synchronization lock remains at the existing path
while old and new clients overlap. The lock contains no evidence or runtime
packages; the source file recreates its parent when needed. Change that path
only when all judge clients can switch together.

## Restore after temporary-directory cleanup or reboot

The permanent environments require this host's `/usr/bin/python3` (Python
3.12.3), OS libraries, Docker/rootless prerequisites and NVIDIA driver. They
contain no symlinks into `/tmp` or `/var/tmp`.

Run the private daemon under the detached supervisor, so its lifetime does not
depend on an interactive terminal or agent tool session:

```sh
tmux new-session -d -s tirx-docker-supervisor \
  'cd /raid/user_data/ruihangl/pith-rl && source setup/tirx-b200/runtime-env.sh && bash setup/tirx-b200/supervise-docker.sh >> /raid/user_data/ruihangl/pith-rl-runtime/rc0-20261110/logs/docker-supervisor.log 2>&1'
```

Check `tmux has-session -t tirx-docker-supervisor` before starting another session.
The supervisor holds a process lock and restarts only this private daemon.
Check the actual `DockerRootDir` output, not just `docker info`'s exit status:
some client versions return zero while reporting an unreachable daemon.
A daemon restart cannot recover a lost tmpfs workspace; the controller now stops
an affected rollout instead of spending model turns on connection errors.
First-correct workspaces are archived before optimization begins. See the
[November 11 recovery tests](../../artifacts/tirx-b200/rc0-20261110/recovery-20261111/README.md).
This survives the agent session ending, but requires relaunch after a host reboot.

Existing layers remain under the permanent Docker data directory. If rebuilding
a fresh daemon instead, verify and load the saved images:

```sh
cd "$B200_RUNTIME_ROOT/snapshots/20261101"
sha256sum -c SHA256SUMS
docker load -i task-images.tar
```

If an environment itself was deleted, extract `python-environments.tar.gz` into
the **same runtime root**, with affected processes stopped. Entry-point shebangs
use that absolute path. This restores installed packages without downloading
them. Alternatively recreate a Python 3.12 venv from the corresponding complete
`.lock` file using the saved uv and cache; inference uses the PyTorch `cu130`
index and native tools use the `cpu` index.

The exact rebuilt package sets were compared against the original environments.
Validation covers Torch/Transformers/FLA/kcoral imports, local Qwen tokenizer and
config loading, native TIRx imports, the DeepSeek runtime's original binary hash,
both images loaded into the permanent daemon and their tool imports, plus the
56 existing controller/evaluator unit tests. These checks do not claim a new GPU
rollout or GPU numerical result.

## Diagnostics update (2026-11-02 UTC)

The current GEMM/attention overlays are pinned in `runtime.json`. Their permanent
image archive, source overlay and checksums are in
`/raid/user_data/ruihangl/pith-rl-runtime/snapshots/20261102-diagnostics/`.
Restore the November 1 runtime first, then verify this directory's SHA256SUMS and
load its `task-images.tar`. Python environments and model weights are unchanged.
The earlier snapshots and sealed experiment image identities are retained.
