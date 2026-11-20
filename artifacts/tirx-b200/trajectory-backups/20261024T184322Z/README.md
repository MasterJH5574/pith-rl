# Final complete trajectory backup — 2026-10-24 18:43 UTC

This is a durable local copy on `/raid`, with **2,999 verified files**
across **all 18 terminal exploration runs**, plus historical B200 artifacts.
No active or partial model run remains in this snapshot. Seven completed
no-starter attempts produced no eligible kernel; three example-assisted controls
succeeded; eight setup/pilot failures are preserved and excluded from capability counts.

- [Complete archive](trajectories.tar.gz): 23,985,947 compressed bytes.
- [File inventory and per-file SHA-256](snapshot.json): original paths, sizes, hashes, capture times and run classifications.
- [Decompression/hash verification](verification.json): all 2,999 members matched the captured source bytes.
- [Archive and metadata checksums](SHA256SUMS).
- [Study conclusions](../../EVIDENCE.md) and [reproduction guide](../../../../setup/tirx-b200/README.md).

The archive includes original inference inputs and sampled IDs/log probabilities,
masked observations, commands and outputs, model actions, every saved candidate,
checker reports, GPU evaluations, implementation snapshots, process logs, failed
attempts, all four canonical study exports, and current reproduction source.
All original exploration files present at final capture are included. Historical
episodes, smoke tests, isolation checks, setup identities and implementation
snapshots are also included. Model weights, Docker layers and runtime caches
are rebuildable dependencies and are not part of the trajectory archive.

## Verify and restore

Run from this backup directory:

```sh
sha256sum -c SHA256SUMS
mkdir -p /tmp/pith-rl-trajectory-restore-20261024
tar -xzf trajectories.tar.gz -C /tmp/pith-rl-trajectory-restore-20261024
```

The archive has relative paths. Raw exploration runs restore under
`exploration/runs/`; process logs under `process-logs/`; historical evidence under
`historical-b200/`; readable exports under `study-exports/`; current source under
`reproduction/`; and study reports under `study-reports/`.
Compare restored files with the hashes in `snapshot.json` for per-file verification.
Historical report links may refer to the original repository layout.

This directory and the study exports are actual files, not symlinks into `/tmp`.
Files and directory entries were flushed to storage. Earlier partial snapshots
remain unchanged. This is a local backup on the repository filesystem, not an
off-machine disaster-recovery copy.
