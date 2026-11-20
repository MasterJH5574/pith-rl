# Coding instructions

`provider-neutral-coding.json` is the default for local and direct API rollouts.
Its 3,913 characters guide discovery, focused edits, runnable probes and repairing
actual failures. It names no particular reference, imposes no draft deadline, and
contains no provider identity. Local templates use its text in their native system
message; the API path retains its developer-message structure.

`provider-neutral-minimal.json` is an optional 96-character comparison:

> You are a coding agent. Complete the user's task using the available tools and verify your work.

The task and tool instructions remain detailed in both conditions. The longer
profile passed 5/5 DeepSeek episodes; minimal passed 4/5 with lower successful-run
output but higher total output per success. Keep the longer profile as the baseline
until larger samples resolve reliability. See the [study](../../../artifacts/tirx-b200/harness-qwen38-20261026/README.md).

Override with `--instructions-json PATH` when deliberately testing a new profile.
Text tool observations, low DeepSeek effort and terminal grading are now defaults;
the old ablation flags and Codex-branded instruction file have left the active path.
Historical profiles and launchers remain in sealed study provenance and the
[pre-cleanup backup](../../../artifacts/tirx-b200/baseline-cleanup-20261026/README.md).
