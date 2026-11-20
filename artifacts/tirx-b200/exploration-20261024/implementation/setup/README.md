# Native B200 BF16 GEMM rollout

## Open-book generation experiment (2026-10-24)

The October 23 result below is a **guided one-line scheduling edit**. It does
not demonstrate kernel generation from a task description, independent PTX
authoring, knowledge-base retrieval, or model-issued Synccheck/Racecheck.
Use `examples.tirx_agent.explore_b200` for the revised experiment. Its default
condition supplies only the task and mathematical reference, with an empty
kernel workspace. Public examples remain searchable in the knowledge base;
this is open-book generation without a designated starter, not a ban on
learning from existing code. `--condition example` is a separately labeled
control with a working example, without prescribing a particular edit.

The new image materializes the PTX ISA and a pinned public kernel checkout,
removes the old task-specific solution from the visible filesystem, and
provides executable Synccheck, Racecheck and CUDA/PTX dump commands. The model's
tool calls are recorded independently of the evaluator's checks. Evaluation
requires clean CPU checker verdicts before isolated kcoral execution, nine
numerical cases, emitted tcgen05 MMA, and a fresh recheck. The evaluator no
longer requires the starter's loop, variable names or launch geometry; it
accepts raw TIRx buffers and TIRx-lite flat-pointer arguments.

Build the exploration image after the existing check-runner image:

```sh
export DOCKER_HOST=unix:///tmp/ruihangl-b200/docker-run/docker.sock
/tmp/ruihangl-b200/harness-env/bin/python setup/tirx-b200/prepare_exploration.py \
  --context /tmp/ruihangl-b200/exploration/context \
  --kernels ~/Workspace/TIRx-kernels
```

The fetch step records the PTX document hash in `context/manifest.json`.
Pass `--ptx /path/to/archived/ptx_isa.rst` to reproduce an existing corpus;
otherwise it fetches the current NVIDIA manual. Kernel revision defaults to
`b7c4a6c38db20d430a96c7d18feda356d516d147`. Agent runtime has no network access.

The machine has a complete local `/raid/catalyst/models/Qwen3.8-27B` checkpoint
(cached revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, architecture
`Qwen3_5ForConditionalGeneration`). The exploration environment uses Torch
2.10.0+cu130, Transformers 5.3.0 and FLA 0.6.0; package pins are in
`requirements-exploration.lock`. The current environment at
`/tmp/ruihangl-b200/exploration/inference` inherits packages from the existing
`~/Workspace/pith-train/.venv`; it can instead be rebuilt as an independent
Python 3.12 environment using the lock and the PyTorch cu130 wheel index.
The old Qwen3-8B environment remains separate.

```sh
export B200_PYTHON=/tmp/ruihangl-b200/exploration/inference/bin/python
export INFERENCE_GPU_UUID=GPU-...  # inspect current activity; launcher checks idle
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/no-starter-new \
  --model /raid/catalyst/models/Qwen3.8-27B --seed 43 \
  --max-turns 40 --max-context 49152 --max-new-tokens 8192 --timeout 3600

# A separate example-assisted control with the same budget/model:
setup/tirx-b200/run-exploration.sh \
  --output /tmp/ruihangl-b200/exploration/runs/example-new \
  --model /raid/catalyst/models/Qwen3.8-27B --seed 43 --condition example \
  --max-turns 40 --max-context 49152 --max-new-tokens 8192 --timeout 3600

# Audit completed successes or failures, including original token/logprob alignment:
"$B200_PYTHON" setup/tirx-b200/audit_exploration.py /path/to/episode
```

Outputs and inference compilation caches belong on the spacious `/tmp`
filesystem. The launcher redirects Triton, CUDA and TorchInductor caches there.
`/raid` ran out of space during an initial FLA compilation; that failed launch
is an infrastructure failure. `/tmp` is rebuildable storage and may be cleaned
by the machine. Preserve exported evidence archives before cleanup.

## Measured outcome and follow-up commands

Three bounded Qwen3.8-27B no-starter trials exhausted context without writing a
kernel. A matched example-assisted control passed, and a separate faulty-example
diagnostic used checker failures and reference lookups to repair barrier parity,
then passed both checkers, PTX inspection and independent GPU correctness.
This supports example-assisted validation/repair for the tested setup; it does
not establish independent GEMM generation or a general inability of stronger models.
See [the evidence report](../../artifacts/tirx-b200/EVIDENCE.md) for every run.

The matched focused no-starter/control settings use seed 44, `--no-thinking`,
`--draft-by-turn 8`, `--max-turns 32`, `--max-context 32768`, and
`--max-new-tokens 8192`. Add `--condition example` for the working control or
`--condition debug-example` for the synchronization diagnostic. The latter
introduces a fault but gives no bug location or repair. It explicitly requests
both checkers on the unmodified example before diagnosis.

The diagnostic's successful command was:

```sh
setup/tirx-b200/run-exploration.sh   --output /tmp/ruihangl-b200/exploration/runs/debug-new   --model /raid/catalyst/models/Qwen3.8-27B --seed 44   --condition debug-example --no-thinking --draft-by-turn 8   --max-turns 32 --max-context 32768 --max-new-tokens 8192 --timeout 2400
```

New checker reports are retained by source hash as well as under a latest-report
filename. Non-clean verdicts return a nonzero command status. Trusted CPU results
are reused only for identical source bytes within an episode; GPU final rechecks
still use a fresh process/request. Per-run image IDs and implementation snapshots
record revisions as these reporting improvements were introduced.

The shared `/raid` filesystem filled again during packaging. The study directory
`artifacts/tirx-b200/exploration-20261024` is a link to
`/tmp/pith-rl-b200-20261024`, containing readable reports plus the complete compressed
raw trajectories. Back up that archive before `/tmp` cleanup. No existing project
artifacts were removed to make room. Task-created inference cache entries were
preserved on `/tmp` with compatibility links.

## Historical guided scheduling experiment

This directory adds the fixed `gemm_bf16_b200_native_128` task. The existing
`setup/tirx-4090` source and historical vector/GEMM artifacts remain available.
The native task computes **C=A@B**, contiguous row-major BF16 A/B/C, with FP32
accumulation and M=N=K=128. It targets **sm_100a** and uses `tcgen05` instructions,
tensor memory, explicit shared-memory descriptors and completion barriers.
The model performs a guided two-stage K-loop scheduling change. Speedup is not
required; this small reference is deliberately simple.

## Existing machine setup

The restored Git checkout is `/raid/user_data/ruihangl/pith-rl` (`~/Workspace/pith-rl`), at upstream
baseline `38ba1967c0f11b28097a759635374e2af8d6a369` plus the verified handoff overlay
and new work. `/raid` was nearly full. Large runtime files are under
`/tmp/ruihangl-b200`, on the spacious root filesystem; source and evidence are
saved in the checkout. `/tmp` assets can be removed by machine cleanup, so use
the commands below to rebuild them. The original handoff ZIP remains unchanged.

The authorized kcoral server is `http://127.0.0.1:8901`; no new kcoral server was
started. It owns B200 UUID `aff76307-71d5-37df-fd90-83fe611b5e73` (device node 7),
which is distinct from the seven GPUs listed to this account by NVML. The
adapter obtains a service lease and executes a fresh nested bubblewrap process,
not the candidate in the service interpreter. The optional server-wide sandbox
was disabled, so this explicit nested boundary is required. The current wrapper
maps UID/GID 65534, removes capabilities, isolates network/PID/mount/user
namespaces, exposes only the leased GPU and readonly runtime/source paths, and
sets CPU/address-space/file limits. It passes a minimal environment and never
mounts home credentials, the controller workspace, or the Docker socket.

Inference uses a separately selected idle B200. **Always select by UUID after
checking activity.** Devices 4 and 5 changed workload status during setup.
Device 6 reported idle but repeatedly rejected CUDA context creation; it was
not reset or reconfigured. The launcher refuses an occupied GPU before loading
the model. This is an idle check, not a reservation service: concurrent lab jobs
can still start later. Evaluation stays on the separate kcoral lease.

System Docker access was denied. A private rootless daemon was created instead.
It currently defaults to the NVIDIA runtime, while the episode explicitly uses
`--runtime=runc`, no GPU devices, no network, no host mounts, a readonly root,
UID/GID 65534, dropped capabilities, and bounded writable tmpfs directories.
The isolation test exercised this actual NVIDIA-default configuration.

## Reproduce

From the restored checkout:

```sh
export B200_RUNTIME_ROOT=/tmp/ruihangl-b200
export DOCKER_HOST=unix://$B200_RUNTIME_ROOT/docker-run/docker.sock
export B200_PYTHON=$B200_RUNTIME_ROOT/runtime/bin/python
export HF_HOME=$B200_RUNTIME_ROOT/huggingface

# Only if the private daemon is not already running; keep this in its own session.
setup/tirx-b200/start-docker.sh

# Existing daemon: build the separate image (never use the 4090 launcher here).
setup/tirx-b200/build.sh

# Choose an idle, usable GPU UUID from nvidia-smi; do not assume an index is free.
export INFERENCE_GPU_UUID=GPU-...   # replace with an inspected idle device
setup/tirx-b200/run.sh artifacts/tirx-b200/episode-new
```

To reconstruct the inference environment and pinned model cache:

```sh
uv venv --python /usr/bin/python3 /tmp/ruihangl-b200/runtime
UV_CACHE_DIR=/tmp/ruihangl-b200/uv-cache uv pip install \
  --python /tmp/ruihangl-b200/runtime/bin/python \
  --index-url https://download.pytorch.org/whl/cu132 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -r setup/tirx-b200/requirements-inference.lock
HF_HOME=/tmp/ruihangl-b200/huggingface /tmp/ruihangl-b200/runtime/bin/python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'],max_workers=2)"
```

Python 3.12.3, Transformers 4.57.1, Torch 2.14.0+cu132, BF16 model weights,
SDPA attention, Qwen3-8B revision above, native tools, thinking disabled,
temperature 0.7/top-p 0.8/top-k 20/seed 42 are the tested inference combination.
The successful path tested real sampled token IDs, normalized behavior logprobs,
and tool continuation. It does not establish SGLang support. Full package pins
are in the two lock files; the CUDA image base is pinned by digest in Dockerfile.
The check image adds Rust 1.97.1 and prefetches NumSim's Cargo dependencies.

The deployed evaluator differs from the CPU documentation/check image:
TVM 0.27.0 at commit `7b5acb32bd271342a24130f4ef439ff6c2e52c6c`,
TVM FFI 0.1.14rc4, CUDA compiler 13.2.78; kcoral commit
`bdad4de28ca31f13c848ac55230d8b640e4663a9`. Its full package identities and TVM
library hashes are in `artifacts/tirx-b200/setup/service-manifest.json`.
The CPU image uses the handoff's locked apache-tvm 0.27.0.post1 and
TIRx-harness 0.1.2.post2. Generated CUDA from the actual service is stored beside
each evaluation; independent CPU compiler dumps are labeled separately.

## Correctness and contribution gates

The trusted evaluator reconstructs an independent FP32 NumPy matrix product
from the actual BF16 input values. Nine cases cover three random scales,
identity on both sides, zeros, ones, a nonsymmetric permutation, and cancellation.
Outputs begin as NaN and inputs are compared bitwise after execution. Identity,
zero, one and permutation results also require exact BF16-rounded equality.
For K=128 the elementwise allowance against the unrounded FP32 reference is:

```
0.5 * ULP_BF16(rounded_reference)
+ 2 * gamma_128 * sum(abs(A_bf16 * B_bf16)) + 1e-7
gamma_128 = 128 * 2^-24 / (1 - 128 * 2^-24)
```

Half a BF16 bin covers final rounding; the FP32 summation term covers the two
reduction orders, including cancellation. The CPU numerical test independently
shows that intermediate BF16 accumulation fails this bound. The native compiler
also rejects a BF16-input/FP16-accumulator descriptor. No tolerance was loosened.

Eligibility requires a changed native `ko` schedule and changed generated MMA
call-site count, in addition to correctness. The CUDA compiler emits a shared
inline PTX helper; the evaluator counts kernel calls excluding its definition.
The demonstrated change gives four versus eight CUDA call sites. Independent
PTX and SASS dumps both contain eight MMA instructions after compiler
optimization, but the encoded machine-code sequences differ (960 versus 976
64-bit instruction/control words); this is not a claim of more runtime MMAs. Copies, comments and
renaming do not qualify. The controller stores immutable source snapshots,
selects the fastest correct eligible candidate, and rechecks exact winning
bytes with a fresh seed in a new evaluator process. A failed recheck fails the
rollout; it does not silently try alternative winners.

Baseline and candidate run serially on the same service GPU with one explicit
warmup each, then TVM device timing `number=100, repeat=5`; all samples are saved.
This is not cuBLAS or a peak-performance benchmark. These timings support a
functional rollout demonstration, not a meaningful speedup claim.

## Validation commands

```sh
PYTHONPATH= "$B200_PYTHON" -m unittest \
  examples.tirx_agent.test_core examples.tirx_agent.test_b200 \
  examples.tirx_agent.test_b200_numerics -v
PYTHONPATH= "$B200_PYTHON" -m examples.tirx_agent.smoke_b200 \
  --output artifacts/tirx-b200/smoke-new
# The isolation test requires the private daemon to default to NVIDIA.
PYTHONPATH= "$B200_PYTHON" -m examples.tirx_agent.check_b200_isolation --output artifacts/tirx-b200/isolation-new
"$B200_PYTHON" setup/tirx-b200/check_remote_isolation.py
"$B200_PYTHON" setup/tirx-b200/compatibility_smoke.py --output artifacts/tirx-b200/compatibility-new

# Build once with network available so Rust/Cargo dependencies are cached.
docker build -f setup/tirx-b200/Dockerfile.checks -t tirx-rollout:b200-checks .
docker build -f setup/tirx-b200/Dockerfile.check-runner -t tirx-rollout:b200-check-runner .
setup/tirx-b200/check-source.sh path/to/kernel.py > check-dump.json
HF_HUB_OFFLINE=1 PYTHONPATH= "$B200_PYTHON" setup/tirx-b200/audit_episode.py \
  artifacts/tirx-b200/episode-004
```

Use new output directories; the one-off isolation/compatibility scripts also
refuse to overwrite existing directories. Scripted evaluator fixtures are tests,
not model-driven successes. Synccheck and Racecheck run CPU-only, and source
dumps include CUDA/PTX/SASS and ptxas resource reports. GPU tests are serialized.
No 4090 GPU was available, so only the existing CPU controller suite was rerun;
there is no new 4090 hardware regression claim.

The implementation follows the primary
[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensorcore-5th-generation-instructions),
[TIRx introductory example](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys/blob/main/chapter_intro_tirx/index.md),
installed TIRx intrinsics, and bundled tcgen05 microtests. The deployed compiler
rejected the newer dynamic `allocated_addr` buffer form; saved failed probes
show the error. Explicit descriptor/MMA/TMEM-load intrinsics passed on the
actual deployment. `sm_100a` was validated by compilation, emitted instructions,
GPU execution and the installed compiler's supported-target help.
