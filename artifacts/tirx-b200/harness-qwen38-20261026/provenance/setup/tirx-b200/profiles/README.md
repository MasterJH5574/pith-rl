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

The current [unrestricted 128³ study](../../../artifacts/tirx-b200/harness-qwen38-20261026/evidence.md)
measures this profile with low reasoning effort and text observations: 5/5 correct
kernels, 19,922 mean generated tokens. Retain it as the established neutral
baseline while smaller profiles receive further confirmation:

```text
--instructions-json setup/tirx-b200/profiles/provider-neutral-coding.json
--tool-result-format text
--reasoning-effort low
--evaluate-final-candidate
```

These are explicit options to `run_api_study.py`; historical defaults remain
unchanged. Local `explore_b200.py` also accepts `--instructions-json`, transferring
the text into the model's native system-message template. Local-model transfer
is measured separately and does not follow from API-model results.

## Minimal provider-neutral candidate

`provider-neutral-minimal.json` contains only:

> You are a coding agent. Complete the user's task using the available tools and verify your work.

The task and tool instructions remain detailed. This is an optional experimental
profile, not a replacement default. On the current unrestricted task it reached
4/5 correct episodes at 12,120 mean generated tokens among successes. Including
the failed episode gives 21,328 tokens per success, versus 19,922 for the longer
neutral profile. The successful-run cost is close to Codex's 12,012 at 4/5, but
five episodes cannot establish equivalent reliability.

A separate diagnostic copied Harness's exact 109-character identity message
through the direct controller and reached 5/5 at 8,977 tokens. That branded
control is retained with the study, not recommended as a training prompt. The
ablation changes a complete message; it does not establish that branding or
length alone causes the improvement.

## Historical strict native-MMA experiment

The [instruction/effort comparison](../../../artifacts/tirx-b200/instruction-transfer-20261026/evidence.md)
used a different task requiring native tensor-core instructions. The neutral
profile at low effort reached 5/5 at 25,429 mean generated tokens; high effort
reached 2/5 during interaction, or 3/5 including terminal evaluation. None of its
33 local episodes solved that stricter task. These sealed results are not pooled
with the current unrestricted task.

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
