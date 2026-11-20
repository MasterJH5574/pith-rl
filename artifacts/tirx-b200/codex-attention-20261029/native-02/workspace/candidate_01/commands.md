# Commands and attempt results

Working directory: `/var/tmp/ruihangl-codex-attention-20261029/native-02/workspace`

Every Python invocation used `/var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python`. For readability below:

```sh
PY=/var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python
```

Only `candidate_01/kernel.py` was ever a kernel candidate. All changes below are adapter corrections. Archived adapters reproduce their respective failed attempts; the original invocation used the corresponding unversioned filename before archival.

| Order | Invocation | Outcome and preserved evidence |
| --- | --- | --- |
| 1 | `$PY candidate_01/check.py synccheck` | Failed: Torch bindings require NumPy. Adapter archived as `check_adapter_v1.py`; log `reports/synccheck_adapter_v1.log`. |
| 2 | `$PY candidate_01/check.py racecheck` | Same binding rejection. Same archived adapter; log `reports/racecheck_adapter_v1.log`. |
| 3 | `$PY candidate_01/check.py synccheck` | Exit 0 after NumPy conversion; `reports/synccheck.log`, `reports/synccheck.json`. |
| 4 | `$PY candidate_01/check.py racecheck` | Exit 0 after NumPy conversion; `reports/racecheck.log`, `reports/racecheck.json`. |
| 5 | `CUDA_VISIBLE_DEVICES='' $PY candidate_01/compile.py` | Failed: missing active target context. Archived `compile_adapter_v1.py`; `reports/compilation_adapter_v1.log`. |
| 6 | `CUDA_VISIBLE_DEVICES='' $PY candidate_01/compile.py` | Exit 0 after explicit target context; native compile/export and source dump succeed; `reports/compilation.log`, `reports/compilation.json`. |
| 7 | `CUDA_VISIBLE_DEVICES='' $PY candidate_01/validate.py` | CPU reference exact-equality assertion failed before remote execution; `validate_adapter_v1.py`, `reports/numerical_adapter_v1.log`. |
| 8 | `CUDA_VISIBLE_DEVICES='' $PY candidate_01/validate.py` | GPU request completed all 9 cases; local metadata decoding failed; `validate_adapter_v2.py`, `reports/numerical_adapter_v2.log`, `reports/remote_execution.json`, `artifacts/gpu_outputs.pt`. |
| 9 | `CUDA_VISIBLE_DEVICES='' $PY candidate_01/validate.py --reuse-result` | Exit 0; reads existing GPU result with specific TorchVersion allowlist; all cases pass; `reports/numerical.log`, `reports/numerical.json`. |

Output streams for each main command were redirected to the indicated `.log` using `> path 2>&1`. Source-dump subprocess commands (full NVCC/PTX/cubin/cuobjdump arguments) are printed in `reports/compilation.log`.

To reproduce with the corrected adapters:

```sh
$PY candidate_01/check.py synccheck
$PY candidate_01/check.py racecheck
CUDA_VISIBLE_DEVICES='' $PY candidate_01/compile.py
CUDA_VISIBLE_DEVICES='' $PY candidate_01/validate.py
```

The last command uses `kcoral.Client.function(...).execute(...)` to send the compiled library and CPU-generated BF16 cases to the remote worker. Only the remote function creates CUDA tensors. For an offline re-evaluation of the preserved actual GPU outputs, use `--reuse-result` instead. Fresh runs overwrite report/artifact filenames, so copy this candidate directory first if retaining historical evidence.

An initial package-discovery probe tried `import tirx`, which failed: the installed compiler is `tvm.tirx`. Imports were corrected before kernel authoring. This was not a kernel compilation failure.
