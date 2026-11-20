# General coding instruction profile

`codex-coding.json` preserves the first general coding instruction message from
the archived `0003-deepseek-codex-r1.request.json` in the 2026-10-25 study. Its text
is 16,979 characters, SHA256
`3b08633fa672906666659d764864dfda1d7af5b5111ea5817c8f46e5de4e1a8d`.
It includes general Codex identity, workflow, validation and communication
instructions. It does not include the task, a designated kernel, unrelated skill
catalog, environment metadata or a solution. The original developer role and text
content block are retained; this is a profile comparison, not a role-only test.

Use with `run_api_study.py --instructions-json setup/tirx-b200/profiles/codex-coding.json`.
The [controlled experiment](../../../artifacts/tirx-b200/deepseek-controller-ablation-20261026/README.md)
does not establish a large token saving from this profile alone. It remains an
explicit experimental option; historical defaults are preserved.
