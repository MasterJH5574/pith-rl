# rc2 compatibility check and continuation — November 12

The pre-RL study resumed at **5:40 pm ET**, starting the seven remaining GEMM
seeds 418–424. It then runs the three matched compact/full-history pairs and
twenty attention episodes. [Live status](STATUS.md) · [Queue](queue-status.json).
No RL integration or training has started; the separate [integration plan](../integration-plan-20261112/PLAN.md)
is ready for review.

The relaunched server reports TIRx `0.1.0rc2` and FFI `0.1.16`, matching actual
worker reports. New local native tools and immutable task images use these
versions, the compatible harness main `e7e4c8af7`, kcoral `0.1.2rc1`, and
tirx-kernels `0.1.3rc1`. Compiler wheels, built harness wheel, native environment,
source checkout and task images are on permanent disk under
`/raid/user_data/ruihangl/pith-rl-runtime/rc2-20261112`.
The inference Python and Qwen weights are unchanged; its existing kcoral client
was verified against the new server. [Build hashes](builds.json) · [Image IDs](runtime.json).

## Focused checks

- **82 controller/recovery tests passed**, including a new test rejecting an
  actual-worker compiler change even when server health still advertises the
  expected version. [Tests](controller-tests-final.log)
- **Seven native checker regressions passed**, covering safe synchronization,
  race/barrier/bounds findings, bad APIs, source restrictions and numerical
  mismatch. [Native tests](native-tests.log)
- GEMM and attention passed CPU safety and **nine GPU numerical cases each**,
  with three fresh timing measurements and valid scores. A deliberately wrong
  GEMM transpose was rejected. [Validation](validation.json)
- Each of the three saved compaction parents passed three GPU rechecks. Parent
  303's first triplet was unstable under the existing 5% timing rule; one fresh
  triplet passed. Both attempts remain saved. No threshold was loosened.
  [Parent rechecks](parent-rechecks/)

The public GEMM reference is **byte-for-byte unchanged** between the old and new
zoo packages. The previously fixed reference constants, reward formula, model,
prompt and generation budgets are retained. New task IDs and worker/oracle hashes
identify rc2 results separately; there is no cross-runtime GRPO normalization.
This is a runtime continuation, not a new sweep over completed seeds.

Validation-script setup mistakes (the negative-control text replacement and a
Python `queue.py` name collision) were corrected before launching any rollout.
The raw log retains those failures; the final validation record and test logs
above establish the final result. Early unit-test fixtures still advertised rc0;
the updated rc2 fixtures and actual-worker drift regression all pass.

## Preserved interruptions and remaining work

The old queue completed seeds 406–416, then seed 417 exhausted its optimization
budget and hit the compiler-identity guard while scoring. Its exact best source
was rechecked under rc2, without further generation. This is a separately labeled
[adjudication](seed-417-adjudication.json), not a repaired homogeneous rc0 episode.
The earlier Docker interruption at seed 405 remains preserved as well.

The three staged compaction parents retain identical source, actual workspace,
token IDs, masks and old log-probabilities. Only their current verified report
and explicit runtime-migration notice change. Both arms receive the same state.
[Preparation record](prepare-continuations.log) · [Frozen source hashes](checkout-sha256.json).

The daemon supervisor was restored after the host-side service shutdown.
`tirx-docker-supervisor`, `tirx-rc2-queue` and `tirx-rc2-monitor` run in detached
tmux sessions. Status refreshes once per minute. These survive the agent session,
but need relaunch after a host reboot or termination of all user processes.
