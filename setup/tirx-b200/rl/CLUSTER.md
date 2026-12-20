# H200 training with the remote B200 judge

The user authorized **PithTrain array 2394207** for future work on November 16,
with up to four nodes. It is now the deferred launcher's default (`--array`).
Inspect reservations and verify the heartbeat for each new allocation. Existing
PithSim checks may finish; older array/node examples below are historical.

## Current release migration — November 16, 2026

See the [stable migration report](../../../artifacts/tirx-b200/stable-20261116/README.md)
for current pins, validation and the resume plan. The restored B200 service now
executes CUDA successfully; probability replay remains a separate unresolved
gate. The dated statuses below are historical, including their queue and node IDs.

Consult the [November 16 resume report](../../../artifacts/tirx-b200/resume-20261116/README.md)
and local `workspace/*-queue/status.json` for current experiments. A deferred
launcher is not a Slurm reservation. GPU diagnostics can use verified spare
capacity on an explicitly selected eight-GPU node, but still require idle
assigned devices. Heartbeat exemptions apply only to independently inspected
step IDs and must be reverified after allocation turnover. Initial optimizer
construction passed; full checkpoint recovery and broad probability agreement
remain prerequisites to the fresh twenty-sibling training group.

Follow `/home/ruihangl/Workspace/user-guide.md`. The original setup used PithSim
`3006977`; inspect the selected array's running element and occupied resources before
launching work, and never SSH into compute nodes. The running element at the
connectivity check was `3006977_12` (allocation `3044484`). These IDs and node
assignments must be rediscovered after allocation turnover.

The feature directory is `~/pith-rl/tirx-rl-integration` on the cluster, with
`.venv` and `workspace` linked into
`/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration`.

## Judge connectivity

Both allocated nodes, `fs-mbz-gpu-233` and `fs-mbz-gpu-310`, successfully
opened their own authenticated SSH tunnel and fetched `/health` through
`http://127.0.0.1:18901`. These were CPU-only Slurm steps in the existing array;
no GPU evaluation or training was performed. Both returned:

- instance: `077f8423-1930-408f-abc9-57de174822e1`
- status: `ok`
- architecture: `sm_100a`
- TIRx: `0.1.0rc2`
- FFI: `0.1.16`

Direct SSH reachability from both nodes to Catalyst passed. SSH reachability
to toothless timed out, so experiment traffic does not depend on toothless's
local forward.

Run `with_kcoral_tunnel.sh` on each node hosting rollout controllers, wrapping
the controller process. Set:

```bash
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh <controller-command> <args...>
```

The dedicated key lives outside Git. Its Catalyst authorized-key entry denies
shell commands and restricts local-forward destinations to `127.0.0.1:8901`.
The host key is pinned from the verified toothless known_hosts entry.
Do not copy a personal private key into the shared cluster account.

The wrapper binds loopback only, checks health and compiler/architecture
identity, exports `TIRX_KCORAL_URL`, and removes its own tunnel on exit.
The route comes from `TIRX_KCORAL_ROUTE_FILE` (default
`/mnt/weka/shrd/ci/haok/pith-rl/judge-route`). The line `login HOST PORT`, the
route in use, means the judge already listens on the cluster login node HOST at
loopback PORT (that node keeps its own link to Catalyst): the tunnel is SSH to
HOST as the cluster user, with that user's own key and known_hosts. The line
`host port` names an SSH relay to Catalyst's sshd; without the file, the tunnel
goes straight to Catalyst. Both Catalyst routes use the dedicated key. When
ssh exits, the wrapper reconnects with a 2 s to 10 s backoff, rereading the
route each time, and logs each reconnect to stderr; the judge client resubmits
requests that dropped meanwhile. `python3 setup/tirx-b200/rl/test_with_kcoral_tunnel.py`
tests the loop (`TIRX_TUNNEL_SSHD_TEST=1` adds a real-sshd test).
The generation adapter uses that URL as `judge_url` and records the effective
configuration in each episode manifest. Propagate it into Ray worker environments.
Containers need the host network namespace to reach this loopback listener.
Restart the wrapper and repeat health checks when a Slurm job restarts.
Episode evaluation still needs the existing checked evaluator's full identity,
correctness and timing checks; `/health` alone is not evaluator validation.

## Remaining runtime gates

The two-node allocation was occupied by another PithTrain GPU step when
inspected. Do not overlap GPU work with that step. CPU-only connectivity
checks explicitly requested no GPUs and one CPU per node.

The exact Qwen3.8-27B checkpoint has been downloaded into
`workspace/models/Qwen3.8-27B`. The public revision is
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`. Its 18 weight shards match the
source-host hashes, but its tokenizer configuration changed. The files under
`checkpoint-config/` restore the configuration and chat template from the
checksummed handoff archive's Qwen provenance directory. Full verification
against `../baselines/qwen38-27b.json` passed after restoration; evidence is
`workspace/runtime/checkpoint-verification.json`.

`prepare_cluster_runtime.sh model` reproduces this download, restoration and
verification. Its `image` mode checks the registry manifest against the
handoff and imports by digest into a permanent Enroot image. The runtime wrapper
creates a regenerable extraction cache on each compute node when needed.
Run these only in CPU Slurm steps. Downloads, caches and environments live
in persistent feature storage. The image import and checksum pass completed;
the resulting image SHA-256 is
`de60018f9004d8e97e31f0bdb074aa94dad4e3514c36f929f75c424b4f0914bf`.
CPU-only Enroot startup and imports passed for Torch 2.11.0+cu129, NumPy 1.26.4,
Transformers 5.12.1, Ray 2.59.0, SGLang 0.5.15.post1, Transformer Engine 2.18.0
and Megatron Core 0.19.2+4b4acac9a. See `workspace/runtime/training-imports.json`.
The `controller` preparation mode recreates the separate CPU validation
environment and runs the registered contract tests and controller regressions.

The cluster has Enroot and uv, but no Apptainer. `cluster_smoke.sh` selects
Enroot, checks the verified checkpoint record and requires one allocated GPU
without existing compute processes. Only run after the other experiment has
released its GPUs, as requested by the user. Results are kept under
`workspace/megatron-smoke/<allocation>.<step>/`. This performs no optimizer step.

The system Docker socket denies this account access, and Rootless Docker
prerequisites are unavailable. The user requested Enroot after pointing to
`$HOME/scripts/build.sh` on the cluster. That shared script was read, not
modified or executed: it builds a Megatron image and mounts home/shared storage
for trusted training. Our training runtime already uses that Enroot model.

The new rollout backend also uses Enroot, with a separate restricted profile.
Its CPU-only worker and controller-adapter integration checks passed in array
3006977, allocation 3044484, on fs-mbz-gpu-310. No Docker daemon, sudo, subordinate
UID mappings, or bubblewrap is needed. The in-progress bubblewrap backend was
removed after Enroot passed. See [Enroot rollout](ENROOT.md) for the boundary,
validation command, configuration and remaining task-runtime promotion checks.

No checkpoint GPU smoke, RL rollout or optimizer update has run on this
destination yet.
