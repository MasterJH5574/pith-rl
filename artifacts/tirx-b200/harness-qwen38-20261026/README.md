# DeepSeek Harness and Qwen3.8-27B study

**Collection complete:** 25 scored API episodes and six Qwen episodes.

DeepSeek Harness is installed and integrated with the shared TIRx tools. The complete
cluster checkpoint at `/raid/catalyst/models/Qwen3.8-27B` is used instead of older Qwen
checkpoints. The task computes 128³ BF16 **C=A@B.T** on B200 from an empty workspace.
It permits scalar and tensor-core implementations; sealed strict native-MMA studies
are kept separate.

| DeepSeek condition | Correct episodes | Mean generated tokens to first correctness | All output / verified successes |
|---|---:|---:|---:|
| Direct, neutral coding profile | 5/5 | 19,922 | 19,922 |
| Codex | 4/5 | 12,012 | 29,193 |
| DeepSeek Harness | 5/5 | 14,000 | 14,915 |
| Direct, Harness short message (diagnostic) | 5/5 | 8,977 | 8,977 |
| Direct, minimal neutral profile | 4/5 | 12,120 | 21,328 |

The first mean includes reasoning tokens in successful episodes. The last column
also includes failed episodes and post-success messages, excluding separately retained
infrastructure attempts. Five episodes means five independent rollouts, each allowed
up to 48 tool calls. These are pilot observations, not a universal ranking.

The minimal neutral profile matches Codex’s successful-run cost within 0.9%, at the
same observed 4/5 success rate. The branded short-message diagnostic is cheaper still,
showing that a different CLI is not necessary for low output cost. It is not a
recommended training identity. The longer neutral profile remains the established
neutral baseline at 5/5; the minimal profile is an optional confirmation candidate.

![API output-token comparison](figures/api-token-comparison.png)

| Qwen3.8-27B profile | Correct episodes | Distinct saved drafts | Drafts compiling in later audit |
|---|---:|---:|---:|
| Neutral coding profile | 2/3 | 12 | 3 |
| Historical local control | 1/3 | 14 | 7 |

Post-rollout compilation does not count as model-observed feedback or GPU correctness.
The historical local control has a 1,422-character instruction prefix; it is neither
the old 168-character API control nor the new 96-character minimal profile.

| Qwen episode | Result | Generated tokens | First saved source | First compilable draft, later audit |
|---|---|---:|---:|---:|
| qwen38-control-70 | turn_limit | 34,070 | 20,897 | 25,392 |
| qwen38-control-71 | Correct | 36,099 | 21,065 | 22,298 |
| qwen38-control-72 | turn_limit | 23,161 | 7,339 | — |
| qwen38-neutral-70 | turn_limit | 30,600 | 12,975 | — |
| qwen38-neutral-71 | Correct | 21,235 | 18,167 | 19,338 |
| qwen38-neutral-72 | Correct | 33,340 | 23,950 | 25,719 |

Every reported success passes nine numerical cases and a fresh independent GPU
recheck of unchanged source. No starter or concrete reference filename is supplied.
The user task and tool guidance remain detailed even in the minimal-instruction arms.

Read [evidence and failure analysis](evidence.md), [measurements](analysis.json),
[Qwen actions and failures](local-analysis.json), [condition audit](condition-audit.json),
and [token-distribution figure](figures/api-token-comparison.svg).

Reproduce with [the study plan](study-plan.json), [API matrix](run_api_matrix.py),
[short control](run_short_control.py), [minimal neutral confirmation](run_minimal_control.py),
[Qwen queue](run_local.py), and [parallel tail](run_parallel_tail.py). The
[setup guide](../../../setup/tirx-b200/README.md) has installation and single-episode commands.

API balance decreased by **$0.59**, from $32.31 to $31.72, including setup and
infrastructure attempts. The study proxy is stopped. See [spending](spending.json).

The [complete trajectory archive](trajectories.tar.gz) retains raw requests, responses,
CLI sessions, native token IDs/log probabilities/masks, observations, source snapshots,
evaluation reports, diagnostics and reproduction code. Model weights and reinstallable
runtime binaries are excluded; their provenance is recorded. See the
[member manifest](trajectory-manifest.json) and [checksums](SHA256SUMS).
