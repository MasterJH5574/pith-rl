# Separate Racecheck repair diagnostic — completed

Qwen3.8-27B repaired the supplied faulty native kernel in 16 turns. Both model-issued
CPU checks became clean, and all nine GPU cases passed, including a fresh final
recheck. This is an example-assisted repair, not generation without a starter.
The prompt disclosed a memory-access race but supplied neither its location nor its fix.

## Failure and repair sequence

The [faulty fixture](fixture-race.py) changes `C[tid, n]` to `C[tid % 32, n]`,
so four warps write overlapping rows. The [independent fixture reports](fixture-checks.json)
show Synccheck clean and Racecheck error with 192 unordered write/write `data_race`
findings. [Configuration](fixture-config.json) identifies the exact source and image.

The [full action trace](runs/qwen38-race-example-44/actions.md) records:

| Turn | Model action and observed result |
|---|---|
| 2–3 | Runs both checkers on the unmodified example; reads the 192 race findings. |
| 4–5 | Adds an extra CTA barrier; Synccheck remains clean but the race persists. |
| 6–7 | Changes the row index to `tid` but restricts writes to warp 0. Racecheck becomes clean; GPU evaluation rejects 12,288 output elements. |
| 8–13 | Searches and reads PTX documentation for `tcgen05.ld`, `32x32b` and tensor-memory addressing. |
| 14 | Restores writes from all four warps to distinct rows; explicitly reruns both checkers, both clean. |
| 15–16 | Evaluates and submits successfully; the controller then performs a fresh immutable-source GPU recheck. |

The [failed intermediate source](runs/qwen38-race-example-44/evaluations/preflight-001.py)
and [GPU rejection](runs/qwen38-race-example-44/evaluations/preflight-001.json)
are retained. Clean CPU checks did not establish complete numerical output.
The [final repair diff](runs/qwen38-race-example-44/repair.diff) restores the faulty
output index; the [returned kernel](runs/qwen38-race-example-44/kernel.py) exactly
matches the working reference, SHA-256
`4647a480fff7687b90d0e3da56ea86da83985425f8eb142f2272c4785137aaa6`.
Its native MMA implementation was inherited from the example. No model-issued
PTX dump occurred in this control; the separate synchronization and GLM trials
provide that evidence.

## Validation and reproduction

The [result](runs/qwen38-race-example-44/result.json) records 30.69152 µs versus
30.69600 µs for the reference, effectively tied. No speedup is claimed.
The [independent audit](runs/qwen38-race-example-44/audit.json) verified original
sampled tokens/log probabilities, observation masks, source identity and fresh
final validation. The episode used 1,105 initial prompt tokens, 2,079 sampled
tokens and 17,514 observation tokens, taking 468.93 seconds.

The run uses the same Qwen checkpoint as the earlier controls, seed 44,
thinking off, 32,768 context tokens, 32 allowed turns, 8,192 maximum new tokens,
a draft requested by turn 8, and budget counters disabled. See
[run configuration](runs/qwen38-race-example-44/run_config.json),
[inference settings](runs/qwen38-race-example-44/settings.json), and
[reproduction commands](../../../setup/tirx-b200/README.md).
The current controller's [35 CPU tests passed](unit-tests.log).
A separate [device-readiness probe](device-readiness.json) failed on GPU 6 before
this run and is not a model attempt. The completed trial used GPU 4.

The [complete trajectory archive](trajectories.tar.gz) contains original
sampled IDs/log probabilities, all commands, observations, source versions,
implementation snapshots, checker history, GPU evaluations and process logs.
Every member was decompressed and verified against
[its SHA-256](archive-member-sha256.json). [SHA256SUMS](SHA256SUMS) covers the
readable export and archive. The canonical copy is a real directory on `/raid`.
