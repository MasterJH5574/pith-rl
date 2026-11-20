# Complete trajectory backup

The [instruction/effort and older-model transfer study](../instruction-transfer-20261026/README.md)
adds **35 completed DeepSeek episodes and 33 completed local episodes**, plus
separately retained infrastructure interruptions and diagnostics. Its
[complete archive](../instruction-transfer-20261026/trajectories.tar.gz) has
**19,296 verified files** and **188,619,938 compressed bytes**.
It includes raw provider records, native local tokens/log probabilities/masks,
all candidates and observations, GPU/checker reports, source snapshots, and
pinned tokenizer/configuration assets. Every member was read back and checked
against the [manifest](../instruction-transfer-20261026/trajectory-manifest.json);
[checksums](../instruction-transfer-20261026/SHA256SUMS) cover the archive and
expanded evidence. The credential scan has zero matches. Existing sealed
archives were verified without being rewritten. This is durable `/raid` storage,
not an off-machine replica.

The [DeepSeek/Codex neutral discovery study](../deepseek-rollouts-20261025/README.md)
adds nine complete attempts and connection/controller preflights. Its
[archive](../deepseek-rollouts-20261025/trajectories.tar.gz) includes all native
API requests/responses and SSE, Codex sessions, provider usage, delivered tool
observations, command logs, candidate versions, checker/GPU reports and source
snapshots. A [member manifest](../deepseek-rollouts-20261025/trajectory-manifest.json)
and [checksums](../deepseek-rollouts-20261025/SHA256SUMS) verify the backup.
Expanded files remain reviewable beside it. No provider credential is retained;
API records lack sampled IDs/logps and are not on-policy RL records.

The [completed tooling/Coder-model round](../tooling-rollouts-20261025/README.md)
has **12 complete episode archives**: 2,492 files and 29,533,492 compressed bytes.
Each run's `trajectory.tar.gz` has a member-by-member verified `manifest.json`.
A separate [provenance archive](../tooling-rollouts-20261025/provenance.tar.gz)
contains 283 files and 12,737,902 bytes, including all launch commands/logs,
backend validation, final source and pinned tokenizer/configuration assets.
Its [manifest](../tooling-rollouts-20261025/provenance-manifest.json) records
all member hashes. Model weights and Docker image binaries are excluded;
their pinned revisions/digests and reproduction instructions are retained.
The [engineering replay archive](../tooling-rollouts-20261025/diagnostics/coder30-first-draft/evidence.tar.gz)
adds 79 verified files (287,474 compressed bytes). These diagnostic outcomes are
explicitly separate from sampled rollouts. [Checksums](../tooling-rollouts-20261025/SHA256SUMS)
cover the complete round, including readable actual-input traces and reports.

The [Codex 128³ baseline](../codex-baseline-20261025/README.md) has a separate
[complete archive](../codex-baseline-20261025/trajectories.tar.gz): 153 files,
760,192 compressed bytes, including raw Codex usage/session records, all task
commands and candidate versions, diagnostic and GPU evidence, and explicitly
excluded infrastructure preflights. Every member was read back and verified
against its [manifest](../codex-baseline-20261025/trajectory-manifest.json).

The [reference-reuse round](../reuse-rollouts-20261024/README.md) has a separate
[complete trajectory archive](../reuse-rollouts-20261024/trajectories.tar.gz) for
the new A@B.T comparison, pilot and explicitly excluded interrupted run.
Its [file manifest](../reuse-rollouts-20261024/trajectory-manifest.json) and
[checksums](../reuse-rollouts-20261024/SHA256SUMS) accompany the raw tokens,
log probabilities, masks, commands, candidates, checks and implementation copies.
This supplements the older sealed snapshot below; it does not replace it.

The [sealed complete snapshot](20261024T184322Z/README.md) contains all 18 terminal
B200 exploration runs and their provenance: 2,999 verified files, 23,985,947
compressed bytes. This includes the refined GLM candidate, the successful race
repair and its failed intermediate candidate, all four study exports, and the
source versions used at capture time.

The backup is unchanged by cleanup. Superseded partial snapshots were removed.
Obsolete experiments are no longer in the working tree; historical B200 material
already inside this full snapshot remains for archive integrity. No standalone
4090 results are retained. The files are on `/raid`, independent of `/tmp`.
See the snapshot README for checksums and restoration instructions.
