# Commands and recorded outcomes

All commands were run from `/var/tmp/ruihangl-codex-attention-20261029/native-01/workspace`.
Python for all TIRx/CPU reference/kcoral work:
`/var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python`.
No local CUDA execution was used. Compilation explicitly targets `sm_100a`.

1. Trace candidate 001 and save IR (passed, `candidates/candidate_001/trace.log`):

   ```sh
   /var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python - <<'PY' > candidates/candidate_001/trace.log 2>&1
   from candidates.candidate_001.kernel import attention
   from pathlib import Path
   Path('candidates/candidate_001/kernel.tir').write_text(attention.func.script())
   print(attention)
   print('Trace and default IR contract check succeeded')
   PY
   ```

2. Full-launch pre-GPU checks (independent commands run concurrently; both passed):

   ```sh
   /var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python check_candidate.py synccheck > candidates/candidate_001/synccheck.log 2>&1
   /var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python check_candidate.py racecheck > candidates/candidate_001/racecheck.log 2>&1
   ```

3. First compilation adapter attempt failed because `attention.compile()` did not establish the active CUDA target context required by this installed compiler callback. Exact adapter and output are preserved as `candidates/candidate_001/compile_attempt_001.py` and `.log`. The invocation at that point was:

   ```sh
   /var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python compile_candidate.py > candidates/candidate_001/compilation.log 2>&1
   ```

   Error: `ValueError: No CUDA architecture was specified or GPU detected.Try specifying it by adding '-arch=sm_xx' to your target.`
   The adapter was fixed to enclose compilation in `with attention.target():`.
   No kernel source changed. The failed adapter/log were moved to the names above before retrying.

4. Compile and dump CUDA/PTX (passed):

   ```sh
   /var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python compile_candidate.py > candidates/candidate_001/compilation.log 2>&1
   ```

5. Generate eleven inputs and independent BF16-rounded FP64 CPU references (passed):

   ```sh
   /var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python make_cases.py > candidates/candidate_001/cases.log 2>&1
   ```

6. Upload the compiled library and execute/validate via native kcoral Python client (passed):

   ```sh
   /var/tmp/ruihangl-codex-attention-20261029/native-env/bin/python run_remote.py > candidates/candidate_001/remote.log 2>&1
   ```

   Server: `http://127.0.0.1:8901`; request `e164dc49-d5d0-4c4e-a416-b48d6d6f7182`.
   Actual device recorded by remote Torch: NVIDIA B200, capability 10.0.
   Remote comparisons and independent local comparisons of returned GPU outputs both passed.

These commands document the original run. For fresh reproduction, use a fresh copy of the workspace without generated logs/results; `ReturnedFolder.save` deliberately refuses to overwrite existing `gpu_results`.

An early environment import probe used `import tirx`, which does not exist as a top-level module in this installation. The installed API is `tvm.tirx`; subsequent imports used the installed documented APIs. This was an environment lookup error, not a candidate or checker failure.
