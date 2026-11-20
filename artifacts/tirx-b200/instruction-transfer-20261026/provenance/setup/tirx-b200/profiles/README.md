# Coding instruction profiles

## Provider-neutral DeepSeek baseline

`provider-neutral-coding.json` is a 3,913-character kernel-coding instruction
profile. It retains the useful workflow: understand the task contract,
inspect relevant documentation and examples, make focused changes, validate the
actual candidate, and repair failures while budget remains. It names no reference
kernel and imposes no fixed draft deadline.

The latest trace analysis motivates two explicit instructions: test a small
adaptation of a self-discovered suitable example before an architectural rewrite,
and resolve local uncertainties with runnable probes rather than repeatedly
drafting the whole implementation in reasoning. These are experimental behavior
instructions; implementation strategy remains the
agent's choice subject to the task contract.

It removes vendor identity, CLI-specific communication and formatting rules,
approval-mode guidance, and assumptions about tools that our controller does not
provide. It is a shorter rewrite, not a verbatim copy with brand names removed.
The developer role and single text content block match `codex-coding.json`.

The [instruction/effort comparison](../../../artifacts/tirx-b200/instruction-transfer-20261026/evidence.md)
tested it with text observations and low reasoning effort: 5/5 correct kernels,
25,429 mean generated tokens. At high effort the same profile reached correctness
within budget in only 2/5 episodes, or 3/5 including terminal evaluation. Use the
measured combination, rather than treating the rewrite alone as an improvement:

```text
--instructions-json setup/tirx-b200/profiles/provider-neutral-coding.json
--tool-result-format text
--reasoning-effort low
--evaluate-final-candidate
```

These are explicit options to `run_api_study.py`; historical defaults remain
unchanged. Local `explore_b200.py` also accepts `--instructions-json`, transferring
the text into the model's native system-message template. Local-model transfer
is measured separately: none of the 33 local episodes solved the strict native-MMA
task. Five of six GPT-OSS low-effort episodes finished early. The DeepSeek result
is not evidence that all models benefit from this profile or reasoning setting.

## Archived experimental control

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
