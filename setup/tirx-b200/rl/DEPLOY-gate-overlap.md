# Deploying ruihang/gate-overlap

Two changed files are pinned by the validated executor, so a checkout of this branch needs an executor
re-validated and re-promoted from it before any rollout uses it; until then every sandbox refuses to start
(pin mismatch):

- `setup/tirx-b200/cpu_gate.py` (per-check gate times): a gate file, pinned in `executor.json` `gate_files`.
- `examples/tirx_agent/enroot_environment.py` (a sandbox cancelled while srun waits leaves that wait off the
  episode clock): pinned in `executor.json` `execution_sha256`.

Steps: run `validate_worker_scheduling.sh` from the new checkout (CPU checks, then `promote_enroot_runtime.py`
and activation), as for any change to these files. To test without activating, point
`TIRX_VALIDATED_EXECUTOR` at a copy of the live executor: the script then stops at a candidate under
`workspace/worker-scheduling/<job>.<step>/candidate/`.

The overlap itself is off unless the RL config sets `"gate_overlap": true`.
