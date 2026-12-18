# Salvage of killed arm runs

An arm run is one rollout-only group of 20 siblings of one task on one node (`cluster_rollout_bench.sh`),
started by the dispatcher under a run name. Before salvage, a run killed by a preemption or by the
allocation's time limit was requeued from scratch, and nothing merged the two directories. Between
2026-12-11 and 2026-12-18 that reran 245 finished episodes (295 episode-hours). Six killed runs were
never published at all (env-decisions/REPORT.md, Q4).

## What salvage does

- **Each finished episode is kept durably.** A watcher in `arm-step.sh` runs `arm_salvage.py collect`
  every minute, and the cleanup runs it once more. It copies each finished episode directory
  (`train/group-0-episode-<i>`, as a tar.gz) to `salvage/<run name>/episodes/<job.step>/`, with a record
  that is written last. A hard kill or a failed publish therefore loses at most the last minute.
- **A requeued run runs only the missing siblings.** `arm_salvage.py plan` reads the salvage directory.
  The new part carries every episode that counted in earlier parts, and runs the remaining K = 20 −
  carried siblings as a partial group:
  - The arguments are `--n-samples-per-prompt K --global-batch-size K --data-source-path
    examples.tirx_agent.partial_group.RemainingSiblingsDataSource`.
  - That data source admits one group of K siblings, then nothing, as `OneGroupDataSource` does for 20.
  - Nothing in the episode path changes: generate, the judge, the reward, the prompts and the config are
    the same.
  - A part that finds the run complete (K = 0) runs nothing.
- **The reports see one run.** `arm_salvage.py view` turns the final part's results directory into
  `salvage/<run name>/views/<results dir name>/`. It holds `train/group-0-episode-<slot>` symlinks for
  slots 0-19: the carried episodes first, then the final part's own. Each symlink points to the part's
  published copy when its episode.json is byte-identical, and to the salvage copy otherwise.
  `salvage-manifest.json` records each slot's part, original episode, source, and the part's sibling
  count and exit status.

## What counts as finished

An episode counts only if **both** hold:

1. **generate returned it.** It has no `tirx_interrupted`, and either:
   - it is graded: `completed` or `truncated` with a reward, so its final rechecks ran; or
   - it was deliberately left ungraded (`tirx_excluded`), as in a full run.
2. **It ended before its part began to stop.** Ending more than 60 s before the stop is required.
   - The stop is the earliest of the SIGTERM (`arm-step.sh` records it first thing) and the part's first
     interrupted sibling.
   - For a part killed without a cleanup (SIGKILL, lost node), the stop is the last heartbeat.
   - Why: a stop can end an episode with an infrastructure exclusion (a cancelled sandbox) that looks
     finished.

Everything else is run again from scratch. Nothing is resumed or graded partially.

## When a part starts over instead

A part carries episodes only when its identity equals the previous part's: arm, task, image tag, extra
arguments, the sha256 of the config, executor, task runtime and prompt rows, and a hash of the
checkout's code (`examples/tirx_agent`, `slime`, `slime_plugins`, `setup/tirx-b200/rl`, `train.py`,
without the salvage files). Otherwise, or when no partial group can run, it runs all 20 and the run
starts over. Earlier parts stay on disk.

A part waits up to about 4 minutes for an earlier part that may still be running (no end record, fresh
heartbeat). It refuses to start (exit 1) if that part is still running after the wait.

## Checkouts

Live checkouts are never changed.

- **A checkout without `partial_group.py`:** the arm-step builds a verified copy under
  `salvage/checkouts/<name>-<path hash>-<code hash>/` the first time a partial part needs one.
  - The copy is every file of the tree, the same links, and `workspace/` entries that link to the
    source's, so results land in the source's `rollout-bench`.
  - The one added file is `partial_group.py`.
  - Each file is compared by sha256 before use.
  - For the v12r checkout it took 10 s (25 MB).
- **Branches that contain this commit** run partial groups from the checkout itself.

## Known effects on what the merged run measures

- **Bias toward fast episodes.** The episodes kept from a killed part are those that finished before the
  kill, which are the faster ones. Their replacements are fresh draws of any length. So the merged 20
  over-represent the outcomes of short episodes, by P(killed) × (P(x) − P(x | long)).
  - In the 7-day census, 23% of finished-before-kill episodes had a verified pass, against 32% of the
    interrupted ones. So a killed run's merged pass rate may read a few points low.
  - The manifest keeps the part of every slot, so an analysis can compare the parts or reweight them.
  - Runs that were never killed are unaffected.
- **Less contention in a partial part.** K < 20 siblings share the engine and the judge. Their
  generation is faster per episode, and the episode clock counts generation as the model's time. So a
  partial part's episodes may get more turns in their budget.
  - `part_siblings` is recorded per slot, so analyses can stratify by it.
- **The 60 s margin** reruns an episode that ended in the last minute before a kill. This is
  negligible next to episodes of 1-5 h.

## Storage

- An episode's salvage copy is a tar.gz of its directory.
- Once the merged view of a complete run is built, the auto-report runs `arm_salvage.py prune`. It
  deletes each archive whose episode is in its part's published directory with an identical
  episode.json. The records stay.
- Archives remain only for parts that were never published.

## Pieces

| Piece | Role |
|---|---|
| `examples/tirx_agent/partial_group.py` | `RemainingSiblingsDataSource`: one group of 1-19 siblings, rollout-only |
| `setup/tirx-b200/rl/arm_salvage.py` | plan, collect, end, view, status, prune, checkout (stdlib, python3 ≥ 3.10) |
| `arm-step.sh` (cluster) | third argument = run name; plan before the NumSim layer; collect in the watcher and in cleanup; SIGTERM time recorded |
| dispatcher (`dispatch6.sh`) | passes the run name as the third argument |
| auto-reports (`autoreport-salvage.sbatch`, `armreport-salvage.py`, `abnorm-salvage.py`) | report the view as one run; each row names its part; SUMMARY lists the parts |

Tests: `test_arm_salvage.py`, `test_partial_group.py`, plus the cluster end-to-end with a stub bench
(SIGTERM and SIGKILL mid-run, then the requeued part and the view).
