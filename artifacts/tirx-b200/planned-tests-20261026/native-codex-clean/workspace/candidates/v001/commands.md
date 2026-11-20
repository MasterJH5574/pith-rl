# Commands and outcomes

Working directory: `/tmp/ruihangl-b200/native-codex-clean-20261026/workspace`.
All Python commands used `/tmp/ruihangl-b200/harness-env/bin/python`.

## Initial attempts (preserved)

```sh
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python candidates/v001/check.py compile > candidates/v001/compile.log 2>&1
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python candidates/v001/check.py synccheck > candidates/v001/synccheck.log 2>&1
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python candidates/v001/check.py racecheck > candidates/v001/racecheck.log 2>&1
```

These initial invocations used the adapter now saved as `check_initial.py`.
All exited 1. Logs were renamed to `compile_initial.log`,
`synccheck_initial.log`, and `racecheck_initial.log`. Compilation needed an
explicit target context; checker inputs needed NumPy rather than Torch arrays.
The intermediate adapter with the compilation fix is `check_target_scope.py`.
The final adapter is `check.py`. Kernel source was never revised.

## Successful runs / reproduction

```sh
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python candidates/v001/check.py compile > candidates/v001/compile.log 2>&1
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python candidates/v001/check.py synccheck > candidates/v001/synccheck.log 2>&1
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python candidates/v001/check.py racecheck > candidates/v001/racecheck.log 2>&1
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python candidates/v001/remote_check.py > candidates/v001/remote_check.log 2>&1
```

All exited 0. Compilation and the CUDA/PTX dump succeeded. Both native harness
checks returned `clean`, zero findings. The remote runner returned `COMPLETED`
and all ten numerical cases passed on NVIDIA B200. Each case included an
identical-input rerun, input-preservation checks, output sentinels, and guards.
All reference comparisons had zero mismatches. The remote response records the
request identifier, GPU assignment, software versions, and uploaded module SHA256.

Synccheck and Racecheck were independent CPU-side checks and ran concurrently.
Remote GPU work began only after both reported clean. No GPU timing or further
kernel optimization was performed.

The native client health probe was also successful:

```sh
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python -c 'from kcoral import Client; import json; print(json.dumps(Client("http://127.0.0.1:8901").health(), indent=2))' > candidates/v001/remote_health.json
```
