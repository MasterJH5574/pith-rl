# Remaining direct-controller token gap

This offline analysis uses the latest controlled study's D condition (coding
profile plus text observations) and E condition (DeepSeek through Codex), rather
than extrapolating from the earlier small discovery pilot. No inference or API
spending occurred. The original study is unchanged.

## First separate the endpoints

Within-budget successful-run means are 29,938.2 direct versus 23,749.7 Codex:
6,188.5 more generated tokens, or 26.1%. These cover five direct successes and
three Codex successes, respectively.

Including the separately verified terminal recovery E-r4 changes the Codex
success set to four. Averaging generation through first success or the task-call
budget for those correct final artifacts gives 25,963 Codex versus 29,938.2
direct, a 15.3% difference. E-r4 contributes 32,603 tokens. This is a different
endpoint, not token savings caused by terminal evaluation. It excludes
post-budget and post-success generation consistently. A terminal audit does not
retroactively create a within-budget first-correct milestone.

## What makes up the original 6.2K gap

| Successful-run mean | Direct D | Codex E | Direct minus Codex |
|---|---:|---:|---:|
| Reasoning tokens | 23,586 | 14,368 | +9,219 |
| Other generated tokens | 6,352 | 9,382 | -3,030 |
| Total | 29,938 | 23,750 | +6,189 |

The other-output bucket includes code, tool arguments, messages and any generated
compaction text. It should not be interpreted as code volume alone.

| Phase | Direct D | Codex E | Direct minus Codex |
|---|---:|---:|---:|
| Before first substantial implementation response | 22,612 | 16,411 | +6,201 |
| Response writing that implementation | 6,047 | 5,408 | +640 |
| Subsequent repair/checking through first correctness | 1,279 | 1,931 | -652 |

Almost all of the net difference precedes the first substantial implementation.
The exact implementation calls are D: 40/45/38/36/38 and E: 36/29/45. Early
unchanged factory wrappers or reference copies are excluded from this milestone,
but all tokens spent on those probes remain counted. Combined write/check
responses are counted wholly in the writing phase.

`analyze.py` matches the implementation command's exact parsed arguments to the
provider response, then sums each response's usage once. This matters for
streaming: a tool execution timestamp can precede the complete response's usage
record. It also asserts agreement with the archived first-correct totals. The
phase boundaries and response references are retained in `analysis.json`.

## Concrete behavior and remaining uncertainty

- D-r3 repeatedly worked out a full design before another lookup. Request 549
  spent 4,148 reasoning tokens and then searched the TMEM manual; request 627
  spent 4,957 and then searched API signatures. Request 637 finally wrote the
  substantial implementation with 5,141 reasoning tokens. Correctness followed
  only 1,055 generated tokens later.
- D-r4 request 870 spent 4,728 reasoning tokens drafting a kernel, then read
  another shared-memory API excerpt. Request 875 spent another 4,197 reasoning
  tokens before writing. These are concrete targets for earlier executable
  experiments, not evidence that every documentation lookup was unnecessary.
- D-r5 used the same controller/profile and succeeded at 12,652 tokens, with
  no source repair. Codex's fastest fresh success was 14,666. Conversely, E-r5
  spent 8,553 reasoning tokens in its implementation-writing response and needed
  36,865 tokens overall. The inefficient pattern is possible in both controllers.
- The current 16,979-character coding profile already matches the Codex control.
  Profile length cannot explain the remaining difference. The previous factorial
  comparison found no token saving from the longer profile alone.
- The audit found no malformed JSON calls, output-cap cutoffs, direct-context
  exhaustion, or lost direct reasoning history. The remaining gap is not evidence
  of those defects. Re-sending history counts as input, not new output tokens.
- Three Codex episodes compacted; one succeeded within budget, one was recovered
  by terminal evaluation, and one failed. Fast E-r2 did not compact. Compaction
  therefore is neither necessary for the observed fast success nor sufficient
  for correctness. Its causal effect is unmeasured.

Namespace/tool presentation, extra initial context, streaming and history
management still differ. The traces locate the expensive behavior but cannot
attribute its cause to one transport detail. These are five versus three
unpaired successful samples with overlapping outcomes and selection by success.

## Changes and next controlled test

The provider-neutral experimental profile now explicitly encourages testing a
small adaptation of a self-discovered suitable example before an architectural
rewrite, and resolving local uncertainty with runnable probes rather than
repeated complete speculative drafts. It supplies no reference filename,
solution, forced implementation strategy or draft deadline. It remains untested
in new rollouts and is not the profile responsible for D's measured results.

The highest-priority next comparison is retained D versus this neutral profile,
with a contemporary Codex control. Keep text observations, model, high reasoning,
budgets, task, tools and judge fixed. Enable terminal evaluation everywhere and
report its endpoint separately. Track reasoning before the implementation, first
executable probe, success by 20K generated tokens, and total tokens per verified
success including failures. Start with a balanced pilot; expand repetitions
before claiming a stable improvement. This tests a whole instruction-policy
candidate, not the isolated effect of any one sentence.

If it does not help, isolate namespace/tool presentation as the next controller
factor. Compaction and reasoning-effort changes should be separate later tests,
with tokenwise RL compatibility considered before introducing summaries. Do not
delete history or lower output caps and mistake forced truncation for efficiency.

Reproduce with `python3 artifacts/tirx-b200/residual-token-analysis-20261026/analyze.py`.

- [Exact attribution and response references](analysis.json)
- [Provider-neutral candidate](../../../setup/tirx-b200/profiles/provider-neutral-coding.json)
- [Original controlled results](../deepseek-controller-ablation-20261026/README.md)
- [Terminal adapter validation](../terminal-evaluation-validation-20261026/README.md)
