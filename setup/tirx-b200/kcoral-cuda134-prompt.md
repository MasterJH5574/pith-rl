# Prompt for the kcoral-side agent: move the judge to CUDA 13.4

You manage the kcoral judge, a TIRx benchmark service on one B200 host. It listens on 127.0.0.1:8901
and the RL cluster reaches it through an SSH tunnel. Nobody on the RL side can log in to this host,
so do everything below yourself and report back in the format at the end.

## Why

Upstream tirx-harness main (`7ec7e40fe0e8ab51fddebfbdf77c0f314972f415`, from #45 / `8fbe755`)
requires NVRTC 13.4 and moves the benchmark stack to CUDA 13.4. The RL side is rebuilding its
sandbox image on CUDA 13.4. That image compiles candidate kernels with NVRTC 13.4.59 to sm_100a
cubins and exports them as tvm-ffi libraries, which this judge loads and times. Both sides have
to move together.

The judge currently reports: torch 2.14.0+cu132, CUDA 13.2, triton 3.8.0, tvm_tirx 0.1.0,
tvm_ffi 0.1.16, cutlass 4.7.0, flashinfer 0.6.18.dev20260909.

## The installation you are moving (from your report of 2026-11-21)

Your second pass stopped at Step 0 because the driver still reports CUDA 13.2 (595.58.03). This
third pass changes the plan: **no driver upgrade.** Build the CUDA 13.4 environment on the current
driver, test it on the GPU **before** switching (Step 1b), and switch only if that test passes.
CUDA 13.x minor-version compatibility lets 13.4 user-space libraries (torch cu134's bundled
runtime, NVRTC 13.4) run on a 13.2 driver. CUPTI is the open question, and Step 1b answers it.
Keep everything below the same in the new environment, except the CUDA-stack versions in Step 1:

- Service: Docker container `kcoral-local`, started with `--gpus "device=GPU-aff76307-71d5-37df-fd90-83fe611b5e73"`
  and `-p 127.0.0.1:8901:8000`.
- Server command inside it: `/home/benchsrv/projects/kcoral/.venv/bin/kcoral server --host 0.0.0.0 --gpus 0 --sandbox none --max-requests-per-worker 64 --lease-policy fair`.
- kcoral code: `ruihang/fair-lease-policy` at `81fe207` from MasterJH5574/kcoral, which is PR #149
  on top of the merged cancellation PR #148. The user restarted the server on it on 2026-11-23,
  after your last report found `33532ab` checked out. Confirm `81fe207` is what's checked out and
  installed. If you've since moved to a merged upstream main that contains both, keep that
  instead. Don't change kcoral code as part of this upgrade.
- Old environment: `/home/benchsrv/projects/kcoral/.venv` (Python 3.12). Build the new one beside
  it, e.g. `/home/benchsrv/projects/kcoral/.venv-cuda134`, the same way the old one was built.
  Use the tirx-harness lock in Step 1 as the source of truth for versions.
- Your account couldn't reach the Docker socket last time. If restarting `kcoral-local` with the new
  interpreter needs Docker access you don't have, stop after Step 1. Report the exact commands the
  switch needs, and the user will run them or get them run.

## Step 0: record the driver (don't stop on 13.2)

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,driver_version,uuid --format=csv
cat /proc/driver/nvidia/version
```

Record the driver version and the "CUDA Version" printed in the `nvidia-smi` header. Then check
from the **current** judge environment:

```bash
python -c "from cuda.bindings import driver as d; print(d.cuInit(0), d.cuDriverGetVersion())"
```

This prints e.g. `(<CUresult.CUDA_SUCCESS: 0>, 13040)` for 13.4.

- Record the numbers and continue, even at 13020 (13.2). Don't install `cuda-compat`, and don't
  point anything at `/usr/local/cuda-13.4`: the judge's CUDA libraries come from pip wheels.
- Do not upgrade, reinstall or reload the NVIDIA driver or kernel modules yourself.

## Step 1: build a new environment beside the old one

Keep the current environment **unchanged** for rollback: don't upgrade it in place, don't delete it,
and don't `uv sync` it. Record its path and `pip freeze` / `uv pip freeze` output first.

Build the new environment from a fresh tirx-harness checkout at `7ec7e40`. Python 3.12 is
preferred, because 3.12 is what the old environment uses. Use the lock exactly as it is:

```bash
git clone https://github.com/mlc-ai/tirx-harness.git tirx-harness-cuda134
cd tirx-harness-cuda134
git checkout --detach 7ec7e40fe0e8ab51fddebfbdf77c0f314972f415
UV_PROJECT_ENVIRONMENT=$PWD/.venv-cuda134 uv sync --frozen --python 3.12 --group server
```

If the current service was installed differently (different groups, extras, or a different
kcoral server package), reproduce that same installation on top of this lock. Change only the
versions below.

The new environment must have these exact versions. Check them with `uv pip freeze` or
`importlib.metadata`.

| package | old | **new** |
|---|---|---|
| torch | 2.14.0+cu132 | **2.15.0+cu134** |
| triton | 3.8.0 | **3.9.0** |
| cupti-python | 13.2.0 | **13.4.0** |
| flash-linear-attention | 0.5.2 | **0.6.0** |
| nvidia-cuda-nvrtc | 13.2.78 | **13.4.59** |
| nvidia-cuda-runtime | 13.2.75 | **13.4.49** |
| nvidia-cuda-cupti | 13.2.75 | **13.4.58** |
| nvidia-nvjitlink | 13.2.x | **13.4.52** |
| cuda-bindings / cuda-python | 13.2.x | **13.4.1** |
| cuda-toolkit | 13.2.1 | **13.4.1.0** |

These must **not** change:

| package | version |
|---|---|
| apache-tvm-tirx | 0.1.0 |
| apache-tvm-ffi | 0.1.16 |
| tirx-kernels | 0.1.3 |
| nvidia-cutlass-dsl (+ libs) | 4.7.0 |
| flashinfer-python | 0.6.18.dev20260909 |
| deep-gemm | 2.6.1+559d79f (still the cu132 wheel upstream pins) |
| flash-kda | 0.0.1+7afb9f4 |
| torch-c-dlpack-ext | 0.1.5 |
| kcoral | the deployed checkout (see above) |

The tirx-harness package version may read differently from the old one. That is fine. The judge
only measures, and the RL side's NumSim patch affects only its own sandbox.

## Step 1b: test the new environment before switching

With the old service still serving, run the whole Step 3 script below with the **new**
environment's python. Run it pinned to the judge GPU (`CUDA_VISIBLE_DEVICES=GPU-aff76307-…`), at a
moment when `/health` shows no request running or waiting. It takes seconds. Skip only its final
`curl /health` line, which belongs to Step 3.

- **If every required check passes**, including CUPTI returning times with no warning and no
  fallback to CUDA events, continue to Step 2.
- **If anything fails, stop here.** Don't switch, keep the new environment, and report the full
  output and the exact error, especially from CUPTI (`bench_gpu_time_with_cupti`), torch or the
  NVRTC cubin load. That output decides whether a driver upgrade is really required.

## Step 2: switch the service

1. Wait until the judge is idle: no request is running and no GPU lease is held. Don't kill
   requests in flight. The RL side tolerates a judge restart (its client retries), so only
   other tenants constrain when you switch.
2. Stop the service with its existing procedure, then start it the same way but with the new
   environment's interpreter. Same port, same flags, same environment variables.
3. Write down the exact commands so that the rollback is the same switch in reverse.

## Step 3: minimal post-upgrade check

Run these with the **new** environment's python, on the judge GPU, while no request is running.

```bash
python - <<'PY'
import importlib.metadata as m, json, torch, triton, cupti, tvm_tirx, tvm_ffi, flashinfer
from cuda.bindings import driver as d, nvrtc
print(json.dumps({n: m.version(n) for n in [
    'torch','triton','cupti-python','flash-linear-attention','nvidia-cuda-nvrtc','nvidia-cuda-runtime',
    'nvidia-cuda-cupti','cuda-bindings','apache-tvm-tirx','apache-tvm-ffi','tirx-kernels',
    'nvidia-cutlass-dsl','flashinfer-python','kcoral']}, indent=1))
print('torch.version.cuda', torch.version.cuda, 'available', torch.cuda.is_available(),
      torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print('driver', d.cuDriverGetVersion(), 'nvrtc', nvrtc.nvrtcVersion())
# torch + triton on the GPU
x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
assert torch.allclose((x @ x.T).float(), (x.float() @ x.float().T), atol=2, rtol=5e-2)
import triton.language as tl
@triton.jit
def add(a, b, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); k = i < n
    tl.store(b + i, tl.load(a + i, mask=k) + 1, mask=k)
y = torch.empty_like(x); add[((x.numel() + 1023) // 1024,)](x, y, x.numel(), B=1024)
assert torch.equal(y, x + 1)
# CUPTI timing through flashinfer (the judge's timer backend)
from flashinfer.testing import bench_gpu_time_with_cupti
# Same call as the harness timer; a printed CUPTI warning or fallback to CUDA events is a failure.
t = bench_gpu_time_with_cupti(fn=lambda a: a @ a.T, dry_run_iters=3, repeat_iters=10,
                              input_args=(x,), cold_l2_cache=True, use_cuda_graph=False)
print('cupti times ms', t[:3])
# NVRTC 13.4 -> sm_100a cubin -> driver load (what the RL sandbox will ship)
src = b'extern "C" __global__ void k(int *p) { p[threadIdx.x] = threadIdx.x; }'
err, prog = nvrtc.nvrtcCreateProgram(src, b'k.cu', 0, [], [])
assert nvrtc.nvrtcCompileProgram(prog, 1, [b'-arch=sm_100a'])[0] == nvrtc.nvrtcResult.NVRTC_SUCCESS
err, size = nvrtc.nvrtcGetCUBINSize(prog); cubin = b' ' * size; nvrtc.nvrtcGetCUBIN(prog, cubin)
torch.cuda.init(); err, mod = d.cuModuleLoadData(cubin); assert err == d.CUresult.CUDA_SUCCESS, err
print('nvrtc 13.4 cubin loaded')
for name in ('deep_gemm', 'flash_kda', 'fla'):
    try: __import__(name); print(name, 'import ok')
    except Exception as e: print(name, 'IMPORT FAILED', type(e).__name__, str(e)[:300])
PY
curl -s http://127.0.0.1:8901/health
```

Pass criteria: every assertion holds, torch, NVRTC and CUPTI report 13.4 (the driver may still report 13020), CUPTI returns times, and
`/health` reports `status: ok`, `target.arch: sm_100a`, `tvm_tirx 0.1.0`, `tvm_ffi 0.1.16`, plus the new
torch and CUDA. If `deep_gemm`, `flash_kda` or `fla` fails to import, report it, but don't treat
it as a blocker on its own: the RL GEMM/attention tasks don't use them.

If any **required** check fails, roll back right away (Step 4) and report.

## Step 4: rollback (only if needed)

Stop the service and start it again with the **old** environment, using the recorded commands.
Confirm that `/health` shows torch 2.14.0+cu132 again. Keep the new environment for diagnosis.

## Report back (paste verbatim)

1. The `nvidia-smi` header line (driver version, CUDA Version), GPU name and UUID, and the
   `cuDriverGetVersion()` value.
2. The full Step 1b output, and whether you stopped there and why.
3. The path of the old environment (kept) and the new environment, plus the service start command for each.
4. The full output of the Step 3 script and of `curl /health`.
5. `uv pip freeze` of the new environment, attached or pasted.
6. The time of the switch (UTC), and whether any request was running or rejected around it.
7. Anything that differed from these instructions.

After you report, the RL side re-runs its remote validation and timing calibration
(about 50 short requests) through the tunnel.
