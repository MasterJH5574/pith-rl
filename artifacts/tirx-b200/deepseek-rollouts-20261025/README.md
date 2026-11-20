# DeepSeek V4.1 Flash: neutral 128³ GEMM discovery

**DeepSeek generated correct B200 kernels from an empty workspace in both
controllers: 3/3 through Codex and 2/3 through our direct API controller.**
The fresh Codex/gpt-6-astra baseline passed 3/3. Every success passed independent
SyncCheck/RaceCheck, all nine GPU numerical cases and a fresh GPU recheck of the
same immutable source. No candidate was edited by the experiment operator.

This changes the earlier conclusion: an open-model family can solve the task
under our prompt, knowledge base and judge. Reliability and efficiency still
depend on the agent setup. Three attempts per condition are a small pilot,
not an established pass@1 rate.

| Condition | Compiled | Correct + recheck | Generated tokens to first correctness |
|---|---:|---:|---:|
| Codex / gpt-6-astra | 3/3 | 3/3 | 5,209–5,633 |
| Codex / DeepSeek V4.1 Flash | 3/3 | 3/3 | 11,132–17,004 |
| Direct controller / DeepSeek V4.1 Flash | 2/3 | 2/3 | 32,736–32,972 in successful attempts |

Tokens are provider-reported generated tokens, including reasoning, accumulated
through the milestone. They are not cumulative input billing or context-window
size. Tokenizers differ between model families. The failed direct attempt spent
42,421 generated tokens, first wrote its kernel at tool call 47, and exhausted
48 calls after an unsuccessful check/repair. Its largest reported input plus
output was 110,954 tokens, below the 131,072 context setting.

All agents found public references themselves. The prompt named no GEMM file
and supplied no starter. DeepSeek through Codex succeeded both by writing a
small single-CTA kernel and by copying/adapting the public two-CTA GEMM. A special
reference-export utility was unnecessary. The direct controller succeeded with
small kernels and repaired actual compiler/NumSim errors, including a TMEM
warp-lane addressing error.

The initial connection/tool round trip and six DeepSeek episodes used 220 API
responses. The account balance changed from **$36.00 to $35.64**: approximately
**$0.36**, within the $10 study cap. All requests completed; no output-cap cutoff
occurred. Native reasoning/call history was audited, and retained files were
scanned for the API credential with no matches. The API proxy is stopped.

- [Detailed evidence, milestones, failure analysis and limitations](evidence.md)
- [All nine machine-readable results](summary.json)
- [Protocol and source hashes](study-plan.json), [audit](audit.json), [spending](spending.json)
- [Exact task prompt](adaptation-prompt.txt), [model discovery](models.json)
- [Successful direct-controller kernel](runs/deepseek-direct-r1/bridge/kernel.py)
- [Successful public-reference adaptation](runs/deepseek-codex-r3/bridge/kernel.py)
- [Failed direct attempt and its full command history](runs/deepseek-direct-r2/analysis.json)
- [Reproduction commands](../../../setup/tirx-b200/README.md)
- [Complete trajectory archive](trajectories.tar.gz), [member manifest](trajectory-manifest.json), [checksums](SHA256SUMS)

The archive includes raw Codex sessions, native API requests/responses and SSE,
usage, delivered tool observations, command logs, every candidate version,
checker/GPU reports, configuration and source snapshots. It excludes provider
credentials, model weights, Docker image binaries and disposable container
Cargo caches. It is stored on `/raid`, independently of `/tmp`. API records lack
sampled token IDs and behavior log probabilities; they are evaluation evidence,
not directly usable on-policy RL trajectories.

The next useful experiment is to improve the direct controller's path from
research to a small compile/check attempt, then test that change against this
frozen baseline. Do not infer that a fixed turn-12 drafting deadline is proven
necessary. Before local RL, separately validate the matching local DeepSeek
checkpoint/backend; an API alias does not establish identical local weights.
