# DeepSeek controller changes: controlled results and terminal-evaluation fix

**The 16,979-character Codex coding profile did not by itself reduce generated
tokens.** Combining it with text tool observations passed all five trials and
averaged 29.9K tokens to correctness, a modest improvement over the unchanged
direct controller's successful-run mean of 32.1K. It did not demonstrate the
originally hoped-for 2–3× reduction.

A separate, concrete defect was identified: a correct final artifact could receive
failure because the agent had not explicitly requested trusted evaluation before
its budget expired. Three frozen final candidates passed all checks and fresh GPU
rechecks without edits. An optional terminal-evaluation path now addresses that
in both the API launcher and local/Slime controller.

## Controlled outcomes

There were **25 completed model episodes**, five per condition, plus one API
interruption. All use DeepSeek V4.1 Flash, high reasoning, the identical neutral
128³ BF16 C=A@B.T task, empty workspace, searchable public knowledge base, the same
pinned image and independent judge, 48 task calls, and the same generation limits.
No starter, named GEMM file, exporter, human kernel edit or forced draft deadline
was introduced.

| Condition | Passed and rechecked within budget | Mean tokens to first correctness, successes only | Median, successes only | Correct final artifact including separate terminal audit |
|---|---:|---:|---:|---:|
| A: Minimal instructions, nested results | 4/5 | 32,067 | 31,011 | 5/5 |
| B: Minimal instructions, text results | 4/5 | 31,267 | 28,694 | 5/5 |
| C: Codex coding profile, nested results | 5/5 | 33,352 | 30,095 | 5/5 |
| D: Codex coding profile, text results | 5/5 | 29,938 | 29,852 | 5/5 |
| E: Fresh Codex controller | 3/5 | 23,750 | 19,718 | 4/5 |

Output counts include reasoning and exclude input billing. Success-conditioned
means exclude failed episodes and must be read alongside the success counts.
The last column is a different endpoint, not a retrospective change to the
within-budget scores. Five episodes per condition are a pilot, not a reliable
pass@1 estimate or proof that one configuration is superior.

B-r1 lost its upstream HTTP response after 42 completed calls, with no saved
candidate. Its 15,990 known generated tokens and uncertain-cost reservation are
retained. B-r6 supplies the fifth completed model episode. The interruption is
excluded only from model-capability denominators, not from operational records or
spending. Unknown response tokens cannot be recovered from the provider; known
output totals involving B-r1 are lower bounds.

## What the instruction comparison actually establishes

- Profile-only C averaged 33,352 tokens versus A's 32,067: approximately **4% more**,
  not a saving. It completed evaluation in 5/5 rather than 4/5 episodes, but all
  five A final artifacts also proved correct when independently judged.
- Combined D averaged 29,938, approximately **6.6% fewer** than A's successful-run
  mean. Its median was 29,852 versus A's 31,011. This is a small descriptive
  difference with substantial sampling variation.
- D's first four runs averaged 34,260; a fifth run succeeded at 12,652. That fast
  run materially changes the mean. It wrote a correct 101-line single-CTA kernel
  at call 38, passed SyncCheck, RaceCheck and NumSim, dumped compiled native PTX
  at 12,614 generated tokens, and passed GPU evaluation at 12,652. It required no
  source repair. It demonstrates feasibility at Codex-like token cost, not stable
  attainment of that cost. See the [fast trace](runs/deepseek-direct-D-r5/analysis.json)
  and [kernel](runs/deepseek-direct-D-r5/bridge/kernel.py).
- B's 31,267 successful-run mean gives no convincing evidence that serialization
  alone is a large generation-efficiency lever.

The direct profiles preserve the exact archived coding message's role and content
blocks. The factor bundles wording, role and message representation; it is not a
role-only or length-only experiment. The fresh Codex controls use that exact same
coding message. The [readable 16,979-character profile](codex-coding-instructions.txt)
and [native message](codex-instructions.json) are included. Its text SHA256 is
`3b08633fa672906666659d764864dfda1d7af5b5111ea5817c8f46e5de4e1a8d`.

The combined direct setup still spends most generated tokens on reasoning:
23,586 reasoning plus 6,352 other tokens per successful run, versus A's 25,604
plus 6,463. The longer prompt is not a substitute for effective decisions about
implementation and validation. Copying the general coding instructions was a
useful hypothesis test; adding more prompt text is not supported as the main fix.

## The Codex baseline varies more than the original pilot suggested

The old three Codex-hosted successes averaged 13.5K tokens. This fresh control
passed 3/5, averaging 23.8K among successes. E-r3 spent 67,773 tokens through its
48th executable task call and failed its kernel contract; E-r4 left a correct
kernel but did not obtain trusted GPU evaluation in budget. Thus the original
2–3× success-conditioned gap is not a stable estimate.

Three of the five fresh Codex runs compacted history, whereas none of the old
three did. The direct runs retained full native history. These compactions are
recorded, including their token costs; no assumption that Codex retained every
old reasoning item is made for this new cohort. The maximum provider-reported
input plus output was 119,743 tokens. No completed direct episode stopped at the
context limit, and no response was cut off by its output cap.

Codex also generated 8,161 tokens after its task-call budgets were exhausted.
The analysis reports both full operational usage and usage stopped at the first
48th task call. Counting failures but excluding post-budget generation and
post-success explanations gives 41.6K tokens per within-budget verified success
for A, 29.9K for D and 57.2K for E. These small-sample efficiency figures do not
establish a general ordering. They show why comparing only successful attempts
can be misleading.

The Codex controller still differs in namespace/tool presentation, extra initial
context, streaming, metadata normalization and history compaction. This study
isolates two direct-controller factors; it does not attribute every residual
difference to one of those remaining components or to model capability.

## Correct artifacts that were not evaluated in time

All of the following frozen files passed independent SyncCheck/RaceCheck, all
nine GPU cases, and another GPU request on exactly the same bytes:

| Original episode | Within-budget outcome | Terminal audit |
|---|---|---|
| A-r4, unchanged direct | Exhausted calls during checks | Correct + fresh recheck |
| B-r2, formatting-only direct | Exhausted calls after final edit | Correct + fresh recheck |
| E-r4, Codex | Exhausted calls after repair | Correct + fresh recheck |

The audits made no edits and supplied no feedback to any agent. E-r3 still failed
its CPU/source contract. B-r1 had no final candidate because its API request was
interrupted. See [terminal audit records](post-budget-audit/).

This changes the interpretation of the reliability result: every completed direct
trial produced a correct final artifact, including the minimal-profile controls.
The longer profiles' apparent reliability advantage in this pilot is completion
of self-validation within the call budget, not exclusive ability to generate a
correct kernel. For RL, an external terminal judge can provide a valid terminal
reward for those correct saved artifacts without inventing partial correctness
rewards or requiring another generation.

## Implemented changes

1. **Configurable general instructions.** `run_api_study.py --instructions-json`
   preserves a supplied role/content message. The exact tested coding profile is
   available at `setup/tirx-b200/profiles/codex-coding.json`.
2. **Lossless text tool observations.** `--tool-result-format text` removes the
   extra MCP JSON envelope, retaining all text, errors, progress and truncation
   notices. Validation compared 279 historical observations containing 1,638,092
   text characters. Non-text/unexpected envelopes fall back to a complete JSON
   representation rather than silently losing content.
3. **Explicit terminal evaluation.** `--evaluate-final-candidate` in the API
   launcher records a separate terminal judgment after the agent stops. In the
   local launcher it enables the same behavior in `run_episode`; the Slime hook
   exposes it as `TIRX_EVALUATE_FINAL_CANDIDATE=1`. A newly saved, not previously
   judged artifact is independently checked; the best eligible candidate still
   requires a fresh recheck. No extra model turn or sampled tokens are added.
   Already judged failures are not retried as a correctness lottery. Infrastructure
   failures remain separate. The termination reason and truncation status are
   retained, and the reward formula is unchanged.
4. **Recorded, reproducible comparisons.** Added balanced-batch orchestration,
   instruction/format assertions, full history audits, first-correct accounting,
   failure-inclusive cost metrics, compaction accounting and final-file audits.
   The direct launcher also saves partial history and a structured transport error
   if a request fails, instead of losing the terminal metadata in a traceback.

These options remain explicit so historical runs can be reproduced. Terminal
evaluation was disabled throughout the controlled episodes and applied only as a
separate audit afterward. Changes to the local rollout loop did not alter the
shared judge or command transport; their ASTs were checked against the archived
baseline. Regression tests cover final-candidate reward, sampled-token/mask
preservation, unchanged failure non-retry, eligibility, fresh-recheck failure,
explicit finish and retention of a previously verified best candidate.

## Recommendation and reproduction

Use D as an **experimental next baseline**, with terminal evaluation enabled and
both metrics reported: self-validation within budget and correctness of the final
artifact. Its 5/5 result and 12.7K best attempt are encouraging, but the mean saving
is modest. Keep A as a concurrent control. Do not claim the 12–18K target has been
reliably achieved, or that the 17K-character profile itself is necessary.

A fresh API run (after starting the recorded proxy) is:

```sh
python3 setup/tirx-b200/run_api_study.py \
  --output /tmp/ruihangl-b200/next-study/deepseek-direct-profile-text-r1 \
  --controller direct --model deepseek-flash \
  --instructions-json setup/tirx-b200/profiles/codex-coding.json \
  --tool-result-format text --evaluate-final-candidate
```

The next efficiency experiment should test a concise, task-neutral instruction to
resolve uncertainty with a small executable check and local repairs, keeping the
model, task and budget fixed. It should compare against these retained profiles,
not add a named reference, force a turn-12 file, lower reasoning effort and change
serialization simultaneously. Further wire-format/namespace parity is a separate
factor if the controller gap persists. More repetitions and other allowed shapes
are needed before making general capability or reliability claims.

Reproduce the completed experiment and audit using:

```sh
python3 setup/tirx-b200/run_controller_ablation.py --root STUDY --repeats 5
# B-r6 is the separately documented replacement for the one transport failure.
python3 setup/tirx-b200/analyze_controller_ablation.py --root STUDY
python3 setup/tirx-b200/audit_api_study.py --root STUDY
python3 -m unittest examples.tirx_agent.test_core examples.tirx_agent.test_b200 -v
```

The orchestrator expects `codex-instructions.json` and a proxy on port 8912.
Completed episodes are skipped when resuming; unfinished episodes are never
silently resampled. See [study plan](study-plan.json) and [launcher documentation](../../../setup/tirx-b200/README.md).

## Validation, spending and archive

- **47 CPU controller/source-contract tests passed**, plus four terminal-adapter
  control-flow cases and historical observation preservation checks.
- **1,146 complete Responses outputs audited**, with no malformed JSON function
  arguments. One interrupted response has unknown usage and remains reserved.
- All direct histories preserve native reasoning and call IDs. All successful
  kernels and recovered terminal candidates pass independent checks and fresh
  GPU rechecks. No API key was found in retained files.
- Account balance moved from **$35.64 to $33.60: $2.04 spent**. The conservative
  uncached-input upper bound, including the interrupted request reservation, is
  $19.10, below the $20 proxy cap. The proxy is stopped. Pricing was verified
  against the [official DeepSeek pricing page](https://api-docs.deepseek.com/quick_start/pricing/);
  account deltas and known-response estimates are distinguished in [spending](spending.json).
- The old sealed study's checksums still pass. This new archive is stored on
  `/raid`, with complete native requests/responses, Codex sessions, commands,
  candidate versions, checker/GPU results, source/configuration snapshots and
  post-budget audits. Provider credentials, model weights, Docker binaries and
  disposable caches are excluded. API traces still lack sampled IDs/logprobs and
  are not on-policy RL records.

[Machine-readable comparison](comparison.json) · [Protocol audit](audit.json) ·
[Validation](validation.json) · [Test log](controller-tests.log) ·
[Trajectory archive](trajectories.tar.gz) · [Archive manifest](trajectory-manifest.json) ·
[Checksums](SHA256SUMS)
