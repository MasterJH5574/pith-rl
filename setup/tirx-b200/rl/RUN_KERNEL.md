# GPU tools: run any kernel or script on the B200 and see the result

Operator design note for config `"run_kernel": true` (branch `ruihang/image-v12k-run`). This file
is not mounted in sandboxes. The model sees only the instruction paragraph (`run_tool.INSTRUCTIONS`)
and the tools' `--help`.

## Why

The v12g trace analysis (`v12g-analysis/docs-stuck/report.md` on the cluster) found that the model
spends most of its tokens deriving layouts and instruction semantics in its head. It cannot test
them. Its only GPU access is `evaluate`, which runs only `/workspace/kernel.py` on the task's
hidden cases and returns a verdict. `harness_check.py numsim` ran one task case on the CPU and
reported pass or fail, not values. The user's requirement is: "We shouldn't constrain the model
from testing whatever kernel it wants to test, running benchmarking and profiling it wants to
run."

## What the model gets

The GPU tools are seeded read-only into `/workspace/.tirx` at episode start, and one instruction
paragraph is added (`run_tool.INSTRUCTIONS`). Each tool is run as a whole `run_command`:

| Command | What it does |
|---|---|
| `python /workspace/.tirx/kcoral_python.py [--send P]... [-e N=V] [--timeout S] -- SCRIPT.py\|-c CODE\|-m MOD [args]` | any Python on the B200; stdout, stderr and exit status return |
| `kcoral_nsys.py [--send P]... -o REPORT.nsys-rep [nsys profile options] -- APP [args]` | Nsight Systems profile; the `.nsys-rep` and a text summary (`nsys stats`: kernel, API and memory-time tables, as REPORT.txt) come back into the workspace |
| `kcoral_ncu.py [--send P]... -o REPORT [ncu options] -- APP [args]` | Nsight Compute capture; the `.ncu-rep` and its details page (REPORT.txt) come back into the workspace |
| `kcoral_compute_sanitizer.py [--send P]... [--fetch F --output-dir D] -- [sanitizer options] APP` | memcheck, racecheck, initcheck or synccheck on the GPU |
| `kcoral_iket.py [--send P]... --output-dir D -- profile [options] -- APP` | IKET timeline (if run-iket works on the judge; see the results) |
| `run_kernel.py FILE [--set/--inputs/--task-case] [--show] [--expect] [--save-only] [--bench] [--profile] [--cpu]` | one-kernel convenience: values, `--expect` MATCH/MISMATCH, `--bench` with evaluate's timer; `--cpu` runs it in NumSim in the sandbox |

The `kcoral_*` commands are tirx-harness's own CLIs (`evolution/remote` at 7ec7e40, vendored
verbatim in `setup/tirx-b200/kcoral_tools/evolution`). The exception is `kcoral_nsys.py`:
tirx-harness has no nsys tool and no nsys skill reference, so it is ours, with the shape of
`kcoral_ncu.py` (`-o` report, `nsys profile` options before `--`). Without host perf privileges it
adds `--sample=none --cpuctxsw=none` unless the request sets them. The server is implicit, so there is no
`--remote`. Their workspace shims (`kcoral_tools/shims`) parse arguments and pack `--send` inputs
with the harness's own code, so the CLI, its errors and its `--send` semantics are the
harness's. `--help` shows the harness help without `--remote`, plus one line on the
whole-command rule, the 90 s limit and the run cost. The help texts are generic. They name no
task, entry, evaluator internal or checker cost.

`run_kernel.py` stays because the harness tools have no equivalent of `--set/--show/--expect` and
the evaluate-timer `--bench`. A model script run by `kcoral_python` can do the same itself with
Torch, since the GPU sandbox has NumPy, Torch, TVM and tirx_kernels.

`run_kernel.py --task-case` runs the kernel on the public case of `harness_check.py numsim`
(`public_case.py`) without sending its inputs: the request uploads `public_case.py`, the task's oracle
files (which the task's sandbox mounts under `/opt` already) and the task's entry
(`gpu_run.case_files`). After the compile, a sandbox of its own with its own limits (`cpu_only`,
`remote_runner._make_case`) makes the inputs and keeps them in `task-case.npz` beside the compiled kernel; the run sandbox reads them before `ready`; under the lease it launches, reads the
outputs back and keeps the changed ones; `remote_runner.compare_case` (`cpu_only`) then compares them in
a sandbox without the GPU. It uses no case of the GPU evaluation, whose cases come
from a secret seed, and records no candidate.

A timed or profiled run (`--bench`, `--profile`, or run_kernel.py as the application of `kcoral_ncu`,
`kcoral_nsys` or `kcoral_iket`) whose kernel has the task's parameters and which gives no inputs
(`--inputs`, `--set`, `--raw`, `--fill`) runs as with `--task-case`: the check in the sandbox decides it
(`run_kernel.times_task_case`) and adds the option to the request. Zeros misled: two MXFP8 quantization
kernels timed at 10.9 and 6.9 us took 25.4 and 9.4 us in `evaluate`. Making the inputs takes about 1 to 5 s
before the lease and the comparison 2 to 7 s after it (medians of recorded runs per task, 2026-12). When
parameters were filled with a constant, the timing says so.

## Comparison with the harness tools

| Feature | tirx-harness `kcoral_*` (as shipped) | here |
|---|---|---|
| Transport | one kcoral program: module + `bytes` tar of `--send` + one run | the same program layout and outcome dicts, and the same client-side parsing and packing |
| GPU-side worker | `kcoral_tool_worker.py`: plain `subprocess.run` in a host temp dir, as the server user, with the server's environment, host filesystem and network | `remote_runner.py` with the same function names: each command in a fresh kcoral bwrap, uid 65534, no network, read-only runtime, only the request's files in `/work`, prlimit |
| Lease | held for the whole request | `kcoral_python` and `run_kernel` are split like evaluate's measure: sandbox start, imports (and run_kernel's compile) in a `cpu_only` run, then `go` under the lease. ncu, sanitizer and iket hold the lease for the whole command |
| Limits | request timeout 1-3600 s | each GPU command is killed at 90 s; GPU check (canary) after a timeout, signal or CUDA error; per-episode quota |
| Outputs | stdout/stderr ≤ 16 MiB; ncu report; fetched files | stdout/stderr tails (≤ 12 kB shown); ncu report ≤ 32 MiB; fetched files ≤ 16 MiB; written into the workspace in 1 MiB chunks |
| Values, compare, timing | none | `run_kernel.py` |

The harness worker cannot be used as-is under RL. Its command could read the host and other
requests' files, including evaluation requests' oracles and references, and it could reach the
network. That is why only the worker is replaced.

## Nsight CLIs in the sandbox

Image 727db1697930 has CUDA's `ncu` wrapper but no Nsight Compute behind it ("Nsight Compute is
not installed"), and has no `nsys`. Without them the model can only read the text summaries. Every
mechanism that adds them changes the sandbox image as seen by the executor, because the worker
mounts nothing besides pinned gate and task files. The options are:

- **Layer image (chosen):** `rl/build_nsight_layer.sh` unpacks the two pinned NVIDIA .debs
  (nsight-systems 2026.5.2.448, nsight-compute 2026.3.1.2, from the CUDA 13.4 Ubuntu 24.04 repo)
  with `dpkg-deb -x` into `/opt/nvidia` of a copy of the current image and adds the
  `/usr/local/bin/nsys` link. Nothing else changes: no apt, no Python, no gate, task or library
  outside `/opt/nvidia`. The build fails unless the file-tree diff against the base shows only
  those additions. The new digest then needs the usual staging: an executor copy naming the new
  image, a node-local extraction and a NumSim layer per node at arm start (keyed to the digest, built
  automatically by `arm-step.sh`). It may also need validation, which is the user's call.
- A read-only bind of a host `/opt/nvidia`: needs an `enroot_worker.py` change, so a re-pinned
  and re-validated executor, and a host-side install anyway.
- Seeding into each workspace: about 3 GB per sandbox in its 4 GB tmpfs. Rejected.

The CLIs open reports of their own or older versions. The judge's `ncu`/`nsys` versions are printed
with every capture ("captured with ...") and recorded by the load test's phase 1. If the judge turns
out to be newer than 2026.5.2 or 2026.3.1, the pins move up.

## Data flow

```
model: run_command "python /workspace/.tirx/kcoral_python.py --send k.py --send t.py -- t.py"
  controller (gpu_run.RunnerEnvironment.run): one of the GPU tools as the whole command?
    (shlex; no | & ; < > ( ) $ ` or newline; --help and run_kernel --cpu excluded)
    no  -> runs in the sandbox as before; the shims print the whole-command rule
    yes -> GpuRunner.tool: quota (python 1; ncu, sanitizer, iket 2)
           sandbox: `kcoral_python.py --prepare-request ARGS` (the harness parser and pack_inputs;
                    argument errors return to the model as the harness prints them, uncounted)
           workspace snapshot -> .tirx/request/{request.json, inputs.tar}; then removed
           one kcoral program, client 'tirx-rl', inside kcoral_slot (evaluate's in-flight slots):
             module remote_runner.py; bytes inputs.tar
             python: prepare_python (cpu_only: sandbox up to `ready`) -> run_python (lease: go)
             ncu / nsys: prepare_profile (cpu_only: compile, shim, version) -> the capture (lease)
                         -> render_profile (cpu_only: the report's text form and summary)
             compute_sanitizer / iket: prepare_* (cpu_only: compile) -> one run under the lease
           -> "[GPU runs used: k of N; m left]" + stdout/stderr tails + saved artifacts
  run_kernel.py: as before (FILE + .py beside it + --inputs from the snapshot; compile_user
                 cpu_only without a GPU device, then run_user under the lease)
```

The sandbox has no network, so a sandbox command cannot reach the judge itself. The controller
therefore takes over these command shapes. To the model they are ordinary commands.

### The request channel (GPU tools inside any command)

With an Enroot worker that serves it (`enroot_worker.GpuChannel`, `EnrootEnvironment.gpu_channel`),
the whole-command rule is gone: a GPU tool works from any command, script, pipeline, loop or
background job.

```
tool in the sandbox (gpu_channel.call): /workspace/.tirx/requests/<id>/{request.json, inputs.tar}
  request = {tool, argv, cwd} (-e NAME resolved to NAME=VALUE in the sandbox); inputs = the --send
  tar (kcoral_*) or FILE + the .py beside it + --inputs (run_kernel), at most 32 MiB
worker (inside `execute`, every 0.1 s): one request at a time; opened with O_NOFOLLOW (a link is
  never followed or answered), size-checked, marked `accepted`, sent as an event line on stdout;
  the command's wall-clock limit pauses while it is out (GPU_PAUSE_CAP = 3600 s in all per command)
controller (EnrootEnvironment.request -> GpuRunner.serve): the request is untrusted model input;
  only tool/argv/cwd/inputs are read and the request is rebuilt from argv by the tool's own parser
  (tool_shim.request_for), with the whole-command path's checks (paths under /workspace, the
  harness option checks, -e only as NAME=VALUE, tar members regular and relative); one GpuRunner
  per episode under a lock: quota, records in gpu-runs/, one judge request at a time
reply (stdin line -> response.json): output, exit code and the files to save (report, text form,
  arrays), which the tool writes as the sandbox user, prints and exits with
```

The tool waits at most 15 s to be accepted (else it prints the whole-command message: an older
worker) and at most 3600 s for the answer. Without the channel (an older worker), the controller
still takes over a tool that ends a command (after `&&`, `;` or a newline, with only `2>&1` and
`| head`/`| tail` after it). The channel changes the pinned executor files `enroot_worker.py` and
`enroot_environment.py`, so the executor is re-validated and re-promoted with the next image.

### Checks before a GPU run (2026-12-19)

Over 19 v12r runs, 1,012 of 5,094 GPU-tool calls failed for reasons the sandbox can tell before the
call takes a judge slot. These calls are now answered in the sandbox with the error the GPU would
print, followed by `TOOL: checked before the GPU run: nothing ran on the GPU and the run was not
counted.` The rule is to refuse only what is certain to fail on the GPU. Anything undecided goes
to the GPU as before.

- **Harness tools** (`gpu_precheck.py`, called by the shim after it packs the inputs, in both the
  channel path and `--prepare-request`). The GPU sandbox runs from `/work` and holds only the
  archive's files, and `/workspace` does not exist there. The checks are:
  - The script exists. This covers kcoral_python's target and a profiled, sanitized or IKET
    `python X` application.
  - The script compiles, and so does `-c` code. This runs only when the sandbox Python is the
    GPU's 3.12.
  - The leading imports do not name a workspace module that was not sent. Only the imports before
    any other statement are read. The scan stops at a sent module or at a module that is neither
    installed nor in the workspace, and it is skipped when `-e PYTHONPATH` is set.
  - ncu and compute-sanitizer options are in the static `--help` lists of the GPU's versions
    (ncu 2026.3.1, sanitizer 2026.3.0, the same as the image). A prefix of a known option is
    accepted. nsys options are not checked, since the image's nsys (2026.5.2) is newer than the
    GPU's (2026.3.2).
  - A profiled `run_kernel.py` passes run_kernel's own check.
- **run_kernel** (`run_kernel.py --check-args`, `check_arguments`). It runs in the sandbox before
  `channel_run`, and `GpuRunner.__call__` runs it before a whole-command run. It follows the GPU
  stages' steps in order on CPU arrays of the declared shapes:
  - option misuse (`--check`/`--ctas` without `--cpu`, `--reps`, `--fill`) and `--inputs`;
  - `--set`;
  - the gpu_stage parameter checks and the conversion of each value;
  - `--expect` (name and expected shape);
  - `--show`, which is refused only when it fails with the same message for three fillings of the
    outputs (unchanged, ones, random).

  It runs in a child process limited to 4 GiB of address space: a small part of the sandbox's
  memory cgroup (32 GiB by default), which the model's own processes share. It stops (undecided)
  at an expression that names files, the environment or the clock, at a kernel file that does not
  load here, and above 256 MiB of parameters. It also stops when the child runs out of memory or
  has not answered within 20 s; the child is then killed.

Two shim fixes change no grading:
- `kcoral_python -- python3 test.py` runs test.py, with a note.
- A sanitizer's or IKET's application path ending in `.tirx/run_kernel.py` or `tk/run_kernel.py`
  runs as `/workspace/.tirx/run_kernel.py`. remote_runner runs that path as the trusted
  run_kernel on the kernel compiled first, as ncu and nsys already do. The shim also sends its
  FILE.

ncu options written right after `--` (with or without `ncu`, and with a second `--` before the
application) are applied as capture options, so a profiled `.tirx/run_kernel.py` there reaches the
trusted runner.

An offline replay of the 5,094 recorded calls ran inside the v12r sandbox image (cpuonly, no judge).
- Of the 1,012 pre-checkable failures, 643 are refused (8.9 slot-hours; their callers queued 41 h)
  and 86 now run as intended after the path fixes.
- Most of the rest could not be replayed. Their inputs were not recorded: `--inputs` files, and
  scripts edited after their last heredoc. Others fail only at run time, such as a file the script
  opens.
- No call that succeeded is stopped. The only (b) or (c) calls stopped are certain failures: 7
  crashes and 1 hang whose `--expect`/`--show` argument would have failed after the launch, and 1
  compile timeout whose options were refused.

The image (727db1697930) ships neither `evolution/remote` nor the shims, so both are seeded with
`run_kernel.py`, and no image change is needed. The image already has `ncu`,
`compute-sanitizer`, `run-iket` and the kcoral client, and `/opt/tirx-docs` already holds the
tirx-debug-kernel and tirx-profile-kernel skills.

KB note (owned by v12j): the two skills are generic and task-agnostic, but they assume local GPU
commands (`ncu ...`, `compute-sanitizer ...`), tell the reader to file bug reports under `bugs/`,
and speak of "the user's workflow Python environment". A one-paragraph sandbox note mapping
them to the `kcoral_*` commands would make them usable as KB material.

## Evaluate's results cannot change

The guarantee rests on four properties, each checkable:

1. **Byte-identical evaluate requests.** This branch does not change `remote_executor.py`,
   `kcoral_evaluator.py`, `checked_evaluator.py`, `judge_build.py`, the workers, the oracles, the
   CPU gate or the executor files. An evaluation uploads exactly what it uploaded before, runs the
   same entries and decides the same way. Run requests use a separate module, `remote_runner.py`.
   It never uploads or names an evaluation worker, oracle, reference or test input (its trusted
   files are `run_kernel.py`, `tool_launcher.py`, `gpu_timing.py`, `harness_benchmark_common.py` and
   `tvm_tirx_patch.py`, the image's TIRx fix, mounted over the GPU machine's TIRx in the run's sandbox;
   the rest of each request is the model's `--send` files).
2. **No overlap on the GPU.** Every GPU instruction in kcoral holds its exclusive GPU lease, the
   same mechanism that already separates concurrent evaluations (`check_judge`'s docstring). A
   run's GPU work never overlaps an evaluation's correctness cases or timing. The judge host has
   one B200, so this is total separation in time.
3. **No shared state.** Each run is a fresh bwrap: uid 65534, unshared PID/network/IPC/mount,
   read-only runtime, a private `/work` that kcoral empties between requests, and prlimit on CPU,
   address space and file size. The CUDA context dies with the process, and with it any device
   memory, L2 persistence setting or stream state. Clocks, ECC, MIG and persistence mode need
   root, which the sandbox does not have. Evaluate also times the candidate and the Torch
   reference back to back in the same request, so a slow GPU would show up in both.
4. **Separate accounting.** A run never records a candidate or touches `tirx_events`, the
   incumbent or the reward. It does not consume an evaluate slot of its own: it waits in the same
   `kcoral_slot` queue.

What a run can change is when an evaluation happens. It waits for the lease and for slots, which
the user has accepted. Two residual effects are not verdict changes but are worth watching:

- **Thermal and power history.** A long `--bench` heats the GPU just before an evaluation. This
  already happens between back-to-back evaluations. Runs are capped at 90 s wall time, and the
  timing launches are bounded (`--reps` ≤ 1000, default 50).
- **A GPU left unusable.** See the next section. The result would be infrastructure errors
  (`EvaluationInfrastructureError`, retried, or `not_graded`), never a wrong verdict.

### Checking it empirically

There are two cheap checks and one load test:

- (cheap, done) Hash the evaluate-path files on this branch against `ruihang/image-v12i`: they
  are unchanged (`git diff ruihang/image-v12i -- <files>` is empty).
- (cheap, done) The prototype's run requests on the live judge: their lease hold times (about
  5 s each) and the live arm's console in the same window (no evaluation retries or failures).
  See the results below.
- (load test, **needs approval**) Evaluate one control kernel repeatedly, for example 20 times,
  each alone and then interleaved with run traffic (`--bench` runs and one hanging kernel). Then
  compare verdicts (they must be identical), `latency_ms`/`baseline_ms` distributions (they must
  be within the noise of repeated alone runs) and request wall time (slower is expected).

## Judge safety: is a CPU check needed first?

No CPU safety check is required before a run. Evaluate's CPU gate (synccheck, racecheck, NumSim)
exists to make the verdict sound: a racy kernel can pass the hidden cases by luck. It is not
what keeps the GPU healthy, so a run has no verdict to protect. What the judge needs for its own
safety is:

- **A hard wall-clock limit with a kill.** `run_user` kills the sandbox at 90 s, and kcoral's
  request timeout is 600 s. A deadlocked kernel (an mbarrier wait that never completes, a spin
  loop) keeps running until the process is killed. The driver then tears down the context and
  preempts the kernel. On Hopper and Blackwell this recovers without a GPU reset in the normal
  case. The cost is up to 90 s of lease time per hanging run, which delays evaluations and does
  not change them. Our evaluations already rely on this path: `gpu_timeout` is an existing
  outcome of evaluate itself.
- **Faults stay in the process.** An illegal address, a misaligned TMA or a trap is a sticky error
  in that context. The process exits, the next request gets a fresh context, and the runner
  reports the stderr tail and the signal.
- **What could need a reset.** Rare Xids, such as a hung context that the driver cannot preempt
  (an Xid 109 timeout), can leave the GPU unusable until `nvidia-smi -r`. A CPU check would not
  prevent this either: synccheck explores a bounded set of schedules on one input, and the model's
  kernels are arbitrary. The proportionate guard is a GPU check after a suspect run. It is built in
  `remote_runner.run_user` and covers our requests only; kcoral is unchanged. After a run that
  timed out, ended by a signal or printed a CUDA error, `run_user` runs a tiny GPU computation
  with a known result (`run_kernel.py --stage canary`) in a fresh sandbox, still under the same
  lease. If that fails, it writes a marker on the judge host (`$TMPDIR/tirx-run-gpu-unhealthy.json`).
  Every later run request first repeats the check: while it fails, the request does no GPU work
  and the model is told "nothing ran, not counted". When it passes, the marker is removed. The
  controller logs every failed check. An evaluation on a broken GPU fails on its own as an
  infrastructure error, never as a wrong verdict.

Adding synccheck in front of every GPU run would add 10 s to 15 min of CPU time per run
(`cpu_gate` budgets) and refuse kernels the checker cannot analyze. That is the friction the user
ruled out.

## Isolation from the evaluator

A run's sandbox sees only what kcoral's `Sandbox.command` binds read-only: `/usr`, `/lib*`,
`/sys`, Nsight Compute, the Python and TVM runtimes, and its own `/opt/trusted`
(`run_kernel.py`, `tool_launcher.py` and the timing helpers), `/opt/artifacts` (run_kernel's
compiled library) and `/work` (the model's files). The smoke's `isolation.py` case checks this
from inside: only its own files in `/work`, uid 65534, and no network. Evaluation requests keep their workers, oracles and references in their own
`/opt/trusted`, under other private workspaces. kcoral refuses any read-only path that contains
the workspace parent. Test inputs are generated inside an evaluation's sandbox from a fresh seed
and never written to the host. The model's code runs as uid 65534 with no network. Evaluations
already run the model's native code (the candidate `.so`) in the same kind of sandbox. A run adds
Python (`--set` expressions, `kcoral_python` scripts, profiled applications) to that, which grants
nothing more.

## Limits and quota

| limit | value | where |
|---|---|---|
| GPU runs per episode | 40 (config `gpu_run_limit`); `run_kernel --profile`, `kcoral_ncu`, `kcoral_compute_sanitizer` and `kcoral_iket` count as 2; refused requests, argument errors and service failures are not counted | `gpu_run.GpuRunner` |
| `--send` inputs | ≤ 32 MiB packed | shims, `remote_runner` |
| returned files | ncu report ≤ 32 MiB; fetched or IKET files ≤ 16 MiB | `remote_runner` |
| shown output | stdout and stderr tails, ≤ 12 kB in all | `gpu_run.GpuRunner.tool` |
| run_kernel files sent | FILE + `.py` beside it + `--inputs`, ≤ 32 MiB | `gpu_run`, `remote_runner` |
| compile | 120 s wall, 90 s CPU, no GPU device | `remote_runner.compile_user` |
| every GPU command (script, ncu, sanitizer, iket, run_kernel launch) | 90 s wall (exit 124), 90 s CPU time per process (exit 152); run_kernel's profile ≤ 45 s | `remote_runner` |
| parameters | ≤ 512 MiB | `run_kernel` |
| arrays returned | ≤ 4 MiB `.npz` | `run_kernel`, `remote_runner` |
| printed result | ≤ 90 lines, previews ≤ 12 lines per array | `run_kernel.Printer` |
| queueing | shares evaluate's `kcoral_slot` (6 in flight per run) and client name (`tirx-rl`, fair lease turns) | `gpu_run.GpuRunner.request` |

A busy judge (503) is retried for up to `PITH_TIRX_JUDGE_WAIT_SECONDS`, as for evaluate. An
unreachable judge returns "nothing ran, not counted" to the model and never ends the episode.

## Cost

| | build | image | executor | judge | rollout time |
|---|---|---|---|---|---|
| GPU tools (primary) | done: harness tools on the sandboxed worker, run_kernel, canary, imports before the lease; load test prepared | none (the tools are written into the workspace at episode start) | none (`enroot_*.py` and the gate files are unchanged) | the lease is held from `go`: inputs, load, one launch, readback (the prototype held about 5 s with imports inside the lease; the imports are now before it), plus compile CPU on one worker slot; `--bench` adds about 1 s, `--profile` about 5 s, a suspect end the canary | a run takes about 15-40 s of wall time when idle. Evaluate waits behind runs. At 40 runs × about 10 s of lease, an episode can add about 7 min of lease time, so with 20 concurrent episodes the lease, not the CPUs, becomes the bottleneck |
| CPU run (`--cpu`) | done | none | none | none | NumSim build and run, about 10-60 s per small kernel |

The main operating risk is lease contention. If evaluate latency becomes a problem, the cheapest
levers are, in order: a lower `gpu_run_limit`; a separate kcoral client name with a lower lease
share, if kcoral gains priorities; and a second GPU for runs. (The runner's imports already
happen before the lease, as `measure_launcher.py` does for evaluate.)

## Decisions (2026-12-11)

1. **Load test:** approved, to run on a node the coordinator hands over between arm runs.
   `loadtest_gpu_run.py` and `loadtest_gpu_run.sh` are prepared (below).
2. **Canary:** in `remote_runner` only, covering our requests. Built.
3. **Defaults:** `gpu_run_limit` 40, 90 s per run, `--profile` counts as 2 runs. Built; the
   profilers and the sanitizer also count as 2.
4. **Imports before the lease:** built, for `kcoral_python` and `run_kernel`.
6. **Build on tirx-harness's remote tools** (user, 2026-12-11): the `kcoral_*` CLIs are the
   model-facing commands; only the GPU-side worker is ours (see the comparison).
5. **Arm:** `v12k-lc256b` = `v12i-lc256b` + `"run_kernel": true`, staged (`~/pith-rl/image-v12k`).

## Load test

`setup/tirx-b200/rl/loadtest_gpu_run.sh <executor.json> <output>` runs inside one plain step
(`--partition=lowprio --nodes=1 --ntasks=1 -w <node> --gres=none`) on a GPU node, which can reach
the judge. It:

1. extracts the image node-locally and opens a private, forwarding-only judge tunnel;
2. runs the GPU smoke cases (run_kernel and the `kcoral_*` tools, including the isolation check),
   and stops if any fails;
3. runs 20 evaluations of the `silu_and_mul` control alone (`KcoralEvaluator`: one build in our
   Enroot sandbox, then one judge request each);
4. runs 20 more while a second task issues 40 runs one at a time: values, layouts, `--bench`,
   `--profile`, `kcoral_python` and `kcoral_ncu` requests, and one kernel that never terminates.

`summary.json` gives the verdicts per phase (they must be identical), `latency_ms`,
`baseline_ms` (the load test asks for it; evaluations do not) and speedup per phase (median, min, max, stdev), evaluation wall time, the hang's
result and every canary.

## Load test (2026-12-11, fs-mbz-gpu-136, 17:11-17:29Z, live judge)

Phase 1: 21 of 21 GPU cases passed. nsys was left out pending the judge check. The cases covered
run_kernel; kcoral_python (-c, script, exit code, argument errors, and the isolation check:
`/work` holds only the script and kcoral's `.kcoral`, uid 65534, network blocked, `/opt` = nvidia
and trusted); kcoral_ncu (report and details page); compute-sanitizer memcheck (0 errors); and
kcoral_iket (works on the judge, returns a .pftrace). The judge's ncu is 2026.3.1.0.

Phases 2 and 3, the silu_and_mul control, 20 evaluations each:

| | verdicts | latency_ms median (min-max) | stdev | speedup median (stdev) | evaluation wall s median (max) |
|---|---|---|---|---|---|
| alone | all correct | 0.009672 (0.009600-0.009824) | 7.7e-5 | 5.81 (0.39) | 16.4 (39.1) |
| with runs | all correct | 0.009744 (0.009600-0.009889) | 7.6e-5 | 5.76 (0.06) | 17.3 (65.2) |

The verdicts are identical. The latency medians differ by 0.7%, inside each phase's spread.
Evaluations took longer to come back while runs were queued (median +0.9 s, max 65 s). 20 runs
went during phase 3, all exit 0: run_kernel values, layouts, --bench and --profile, kcoral_python
and kcoral_ncu. The never-terminating kernel was not reached: the run loop stopped with the
evaluations, and the hang was 21st. It now goes third.

Follow-up on the same node (17:30-17:32Z, `LOADTEST_MODE=hang`):
- The never-terminating kernel was stopped after 89.1 s in its sandbox (SIGXCPU: the host thread
  spins in the CUDA sync, so the CPU-time limit fires just before the 90 s wall kill).
- The GPU check ran and passed (2.1 s), and no unhealthy marker was written.
- The next run was a normal MATCH (1.8 s on the GPU).
- An evaluation right after was correct, at 0.009665 ms (inside the alone range).

## Prototype results (2026-12-11)

**GPU path, live judge.** `probe_gpu_run.py` ran in one plain CPU step of allocation 5395309 on
fs-mbz-gpu-259, from 16:16:20 to 16:18:18Z. It used its own forwarding-only tunnel and touched no
GPU on that node. It ran the episode code path: `intercept`, `GpuRunner` (snapshot, file
selection, the kcoral program) and the write-back of the arrays. The workspace was a local
directory, since the step had no Enroot sandbox. The cases ran one at a time against the judge
the arms use (device `5cf3b76b`):

| case | wall s | lease held s | result |
|---|---:|---:|---|
| `affine` `--expect 'Y=2 * X + 1'` | 12.3 | 5.4 | MATCH; arrays written back to the `--save` path |
| `to_bf16` `--rtol 0.004 --show` | 12.9 | 5.1 | MATCH, bf16 values shown |
| fragment map, right hypothesis | 13.2 | 5.8 | MATCH 0 of 128 |
| fragment map, wrong hypothesis | 12.7 | 5.0 | MISMATCH 120 of 128 with indices |
| shared-memory reverse | 11.7 | 4.8 | MATCH |
| 4-CTA grid `--show` | 10.1 | 4.1 | all CTAs written (the test's own check was wrong, since fixed) |
| `--bench` | 11.7 | 5.6 | `1.81 us per launch (... timer: cupti)` |
| `--profile` | 16.8 | 10.8 | Nsight Compute counters work in the judge sandbox: duration 3872 ns, occupancy, registers, smem, grid and block size |
| two kernels, no `--entry` | 3.8 | 0.02 | refused after the compile step; no GPU work |
| wrong input shape | 8.5 | 3.0 | refused in the run step |
| missing FILE | 0.0 | - | refused before any request |

The compile (cpu_only, no lease) took 4.7-6.9 s. Lease waits were about 0.1 ms, so no
evaluation held the lease at those moments. The arm then running on fs-mbz-gpu-136 (v12glc
gemm_swiglu, same judge) logged no evaluation retry, busy, disconnect or failure in its console
during or after the window. Its console does not print individual evaluations, so this does not
show that one ran in the window. The interleaved load test above is what would show that.

**CPU path and sandbox, cpuonly.** `smoke_run_kernel.py` ran in a real Enroot sandbox of the v12i
executor (node-local extraction of image 727db1697930). It covered the seeding of the runner
(read-only, sha-checked), `--help`, `--cpu` runs on the same samples (values, bf16, the layout
hypotheses, `--check` synccheck/racecheck, `--ctas` subsets, the Python API, refusals), the
not-whole-command hint, and the GPU compile step itself (`--stage compile` builds `kernel.so`
for sm_100a in the sandbox for every sample). All cases pass. CPU runs take 3-11 s for these
small kernels.
