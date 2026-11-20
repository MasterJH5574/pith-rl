# Detailed evidence

The fixed matrix is complete: 35 DeepSeek episodes and 33 local-model episodes.
Provider and GPU-launch interruptions are retained separately from model outcomes.

## DeepSeek outcomes

There are five completed model episodes per condition. Two interrupted API
attempts are preserved separately and replaced explicitly, not counted as model
failures. All conditions use the same 128³ BF16 `A @ B.T` task, empty workspace,
public knowledge base, pinned image and independent evaluator.

| Arm | Controller / profile / effort | Correct within interaction budget | Correct including terminal judge | Mean tokens to in-budget correctness | Mean tokens to first verification, including terminal |
|---|---|---:|---:|---:|---:|
| D | Direct / retained / high | 5/5 | 5/5 | 30,633.2 | 30,633.2 |
| N | Direct / neutral / high | 2/5 | 3/5 | 31,264.5 | 34,689.3 |
| K | Direct / retained / low | 4/5 | 4/5 | 25,476.5 | 25,476.5 |
| L | Direct / neutral / low | 5/5 | 5/5 | 25,429.0 | 25,429.0 |
| G | Direct / neutral / low / namespaced tools | 4/5 | 4/5 | 29,874.5 | 29,874.5 |
| E | Codex / high | 3/5 | 3/5 | 18,512.0 | 18,512.0 |
| F | Codex / low | 4/5 | 5/5 | 21,658.8 | 24,324.2 |

“5/5” means five independent completed rollouts and five successes, not five
candidate evaluations within one rollout. Each rollout could inspect, write,
check and repair candidates within its own 48-call budget.

The recommended direct condition is **L**: provider-neutral instructions, text
observations, low reasoning effort and terminal grading. It reduced generation
by **17.0%** against this round's retained/high direct control while retaining
5/5 success. The retained/low condition had essentially the same successful-run
mean, but failed once. Named grouping did not show savings and is not recommended
as an efficiency change on these results. Its function schemas, descriptions and
order were unchanged; only a Responses namespace wrapper was added.

## What the remaining gap means

With low effort on both sides and terminal grading enabled, direct L is
**1,104.8 tokens / 4.5% above Codex F**, with both at 5/5 verified final artifacts.
The Codex denominator includes its terminal-only F-r2 success. No additional
model call or manual edit was used to recover that candidate.

For a terminal-only success, the primary count includes **all episode output
before terminal evaluation**. Codex F-r2 generated 34,986 tokens in total,
including 567 after its last accepted task call. Earlier interim accounting
stopped at that call (34,419 tokens), yielding a 24,210.8-token Codex mean and a
5.0% budget-boundary artifact gap. That alternative remains in the calculations;
the final first-verification count is 24,324.2 and the gap is 4.5%. This small
change is an accounting refinement, not an additional performance improvement.
Both conventions leave the practical conclusion at approximately 5%.

Restricting the comparison to correctness reached during interaction gives
**17.4% overhead**: 25,429.0 versus 21,658.8 tokens, with different success counts
(5/5 direct, 4/5 Codex). Keeping the high-effort Codex baseline instead gives
**37.4% overhead**, but that baseline succeeded only 3/5. These are different
questions and must not be presented as interchangeable numbers.

The historical approximately 26% number came from another sample and endpoint.
It is not valid to attribute its apparent change to roughly 5% entirely to a prompt or
controller fix. This round directly establishes a 17% reduction in direct
generation and a near-matching final-artifact mean at matched low effort.

The pilot is small. L's individual successful costs range from 20,793 to 30,142
tokens; F's range from 15,705 to 34,986. The descriptive unpaired bootstrap interval
for the final-artifact gap spans roughly −19% to +40%. The data do not establish a
stable population overhead of exactly 4.5%, and L was selected after observing
these results. See [the calculations](api-comparison.json).

![Observed correctness milestones and generated-token costs](token-success.png)

The curves plot observed milestone costs for five rollouts per condition. They
are not separate experiments at each possible token budget. The high-effort Codex
curve reaches its first successes early but stops at 3/5; the low-effort direct
and Codex curves both reach 5/5 under terminal grading.

## Where the tokens went

Generated tokens include reasoning. Input/cache tokens are not added to generated
tokens. The final-artifact L/F comparison decomposes as follows:

| Component | Direct L mean | Codex F mean | Direct minus Codex |
|---|---:|---:|---:|
| Reasoning output | 19,197.2 | 17,640.4 | +1,556.8 |
| Other output | 6,231.8 | 6,683.8 | −452.0 |
| Total | 25,429.0 | 24,324.2 | +1,104.8 |

The remaining measured difference is additional reasoning, not more emitted code
or tool-call syntax. The phase audit gives an operational view:

| Phase | Retained/high direct D | Neutral/low direct L | Low-effort Codex F, including terminal success |
|---|---:|---:|---:|
| Before first substantial implementation | 21,244.4 | 18,015.6 | 16,074.8 |
| Response writing that implementation | 8,465.0 | 6,384.8 | 6,145.2 |
| Later changes and checks | 923.8 | 1,028.6 | 2,104.2 |

These phases include reasoning in the corresponding responses. They are
descriptive, not a causal decomposition. A substantial implementation means a
modified source snapshot of at least 50 lines; thin wrappers and full unchanged
reference copies with an appended export are excluded. Copying an existing file
is not itself evidence of adapting it. See [phase-analysis.json](phase-analysis.json)
and [the reproducible analysis](analyze_phases.py).

The fastest high-effort Codex run adapted the existing clustered reference and
reached correctness at 9,216 tokens. Its [583-line kernel](deepseek/runs/deepseek-codex-E-r1/bridge/kernel.py)
preserves the public implementation while adjusting shape configuration and
launch geometry. Most direct successes instead construct a smaller one-SM
implementation; for example [L-r6's verified kernel](deepseek/runs/deepseek-direct-L-r6/bridge/kernel.py).
Shorter resulting source does not necessarily require less generation to design.
The neutral instruction to try a small adaptation was not a reliable way to force
the cheaper strategy. Strategy selection remains an observable model behavior.

## Accounting and verification

All accepted kernels passed trusted synchronization/race checks, nine GPU cases,
and a fresh numerical recheck with matching source hashes and a different service
request ID. There were no human repairs. Terminal-only successes were N-r6 and
F-r2; they remain separately identified from in-budget successes.

Tool milestones are joined to complete provider responses by function name and
arguments in order. This avoids streaming timestamp bias and counts each response
once. The full response producing the last accepted call is charged, even if a
streamed tool starts before the usage record arrives. Post-success commentary
remains in operational totals. For terminal-only success, output after rejected
over-budget calls also belongs to the primary count because verification occurs
only after the episode ends.

Known operational output per verified final artifact is 26,258.8 tokens for L and
24,610.6 for F. L includes 4,149 known output tokens from its interrupted L-r2
attempt; the lost response's output is unknown, so its operational cost is a lower
bound. Model failures and incomplete infrastructure attempts are not quietly
discarded from cost accounting.

The proxy recorded 1,587 requests: 1,585 completed responses and two interrupted
responses with unknown usage, indices 255 and 282. Complete direct history and
reasoning-state preservation passed the audit. A credential scan found zero
matches in 10,153 retained API files. See [audit.json](deepseek/audit.json).

The account balance fell from **$33.60 to $32.31**, a **$1.29** decrease. The
conservative peak/all-input-uncached bound, including reserved unknown costs, was
$25.34, below the $32 cap. That conservative bound is not the bill. The proxy is
stopped. See [spending.json](spending.json).

## Local-model transfer

All **33 local episodes** are complete, with **0/33 strict native-MMA task
successes**: GPT-OSS-120B 0/15, Qwen3-Coder-30B-A3B 0/9 and Qwen3-Coder-Next 0/9.
All original sampled-token/log-probability/mask alignment checks pass. No completed
model failure was replaced. The three repetitions per treatment are a pilot,
not a general impossibility result.

| Model | Instruction / effort treatment | Task successes | Wrote source | Any draft emits PTX | Mean generated tokens, including failures |
|---|---|---:|---:|---:|---:|
| GPT-OSS-120B | Historical instructions | 0/3 | 3/3 | 1/3 | 13,815 |
| GPT-OSS-120B | Retained coding profile | 0/3 | 2/3 | 1/3 | 9,397 |
| GPT-OSS-120B | Neutral coding profile | 0/3 | 2/3 | 0/3 | 15,087 |
| GPT-OSS-120B | Retained / low effort | 0/3 | 3/3 | 0/3 | 3,783 |
| GPT-OSS-120B | Neutral / low effort | 0/3 | 3/3 | 0/3 | 2,778 |
| Qwen3-Coder-30B-A3B | Historical instructions | 0/3 | 3/3 | 1/3 | 8,125 |
| Qwen3-Coder-30B-A3B | Retained coding profile | 0/3 | 3/3 | 0/3 | 9,515 |
| Qwen3-Coder-30B-A3B | Neutral coding profile | 0/3 | 3/3 | 0/3 | 9,952 |
| Qwen3-Coder-Next | Historical instructions | 0/3 | 3/3 | 0/3 | 8,584 |
| Qwen3-Coder-Next | Retained coding profile | 0/3 | 3/3 | 0/3 | 16,687 |
| Qwen3-Coder-Next | Neutral coding profile | 0/3 | 2/3 | 0/3 | 40,563 |

All GPT-OSS treatments use high reasoning effort unless explicitly marked low; Qwen Coder uses its non-thinking template. Token means include failures and are **not tokens to success**. Source writing includes an unchanged reference copy. PTX compilation is audited after the rollout and does not imply a model-observed milestone, launchability, eligibility or numerical correctness.

30/33 episodes wrote a source artifact;
3/33 emitted at least one draft that
the post-rollout audit can compile to PTX. **None** emitted PTX combining native
`tcgen05` MMA, the requested 128 shapes and BF16 types. These
audits examine every distinct archived candidate, not just the final submission.
One GPT-OSS scalar artifact passes the full GPU numerical suite twice in a
separate diagnostic, described below. It remains ineligible for this task.

All 33/33 episodes issued a knowledge-base lookup;
32/33 issued commands containing a discovered
GEMM-reference filename. This records observed access, not comprehension.
Only 7 of 1364 actions were unparsed.
The recurring obstacles are source/export compatibility, launch geometry,
invented or misapplied APIs and incomplete adaptation. Tool syntax alone does
not explain the remaining capability gap. Detailed command counts and final
failure categories are in [local-behavior-summary.json](local-behavior-summary.json).

Termination counts are 26 turn_limit, 1 context_limit, 6 model_finished_without_submit.
In particular, five of six GPT-OSS low-effort runs explicitly finished early;
low effort is not a universal improvement. One Qwen-Next run generated 104,397
tokens before its configured context filled without completing a source file.
The others generally ended at the tool budget or chose to finish, rather than
encountering an assumed 24K-token model limit.

The instruction changes **did not establish a transfer improvement in native
kernel success** under this local stack. Compilation also occurs in historical
instruction controls, so it cannot all be credited to the richer profile.
All recorded task rewards remain −1. The scalar diagnostic demonstrates why
that uniform reward hides some useful numerical progress; it does not show that
the present strict reward already supplies such progress as an RL signal.



## Scope of the local comparison

All local arms retain the historical sampler: temperature 0.6, top-p 0.95 and
top-k 20, using the same native Transformers backend as the previous local study.
Only the instruction treatment and the explicitly labeled GPT-OSS reasoning
setting vary. This tests whether the improvements transfer under that existing
stack; it does not compare every model's best possible inference configuration.
For example, Qwen Coder's saved checkpoint generation configuration differs from
these experiment settings. A sampling or serving-backend ablation would be a
separate experiment, not a conclusion established by this comparison.

The native local controller also retains its own tool schema and observation
format. It already serializes the direct observation object; it does not add the
extra nested MCP content envelope removed from the earlier API controller. It
still uses JSON tool content inside the native chat frame rather than the API
bridge's text rendering.
The native `--show-progress` wrapper is enabled by default and **was enabled
in every recorded local configuration**. Delivered observations report remaining
turns, remaining context and whether a verified candidate exists; the API bridge
also reports its remaining-call budget. Lack of budget feedback is therefore not
an explanation for these local failures. The local runs are still not a
byte-identical Responses-controller transplant. They test
instruction/effort transfer on the existing training-compatible native controller,
with current editing tools and terminal evaluation. Remaining transport and
serving differences are limits on a weights-only interpretation.

The Qwen-Next expert-memory chunking probe compares complete model logits with
and without that optimization and passes. It does not chunk recurrent prefill.
Native sampled-token alignment is audited separately. These checks reduce known
implementation confounds, but do not prove equivalence to every external model
server or establish that every failure is caused by model weights alone.

A longer context window does not guarantee useful progress. The configured local
window is 131,072 tokens; the recorded active-context and continuation counts
show whether a particular failure actually exhausted it. An 8,192-token sampling
chunk is not a hard episode output cap.


## Concrete local failure examples

- [gptoss-retained-60](local/runs/gptoss-retained-60/result.json) ended with a native final response claiming that it had
  created `kernel.py`. Its trace contains the proposed factory wrapper in
  reasoning, but no file-writing action; there was no final source. This was an
  explicit model stop, not a parser or context-limit stop.
- [gptoss-neutral-60](local/runs/gptoss-neutral-60/result.json) used 28,013 generated tokens and ended at the 48-turn limit
  with 77,984 active-context tokens. It copied the full public reference and
  appended the 128-shape export. The unchanged tile/launch configuration produced
  `grid dimension 0 must be positive, got 0`. A longer physical context window
  would not address that particular termination or adaptation error by itself.
- [gptoss-neutrallow-60](local/runs/gptoss-neutrallow-60/result.json) requested eight evaluations, made repairs, and then
  explicitly finished without success. It did not simply lack an opportunity
  to see compiler/checker feedback.
- [coder-next-neutral-60](local/runs/coder-next-neutral-60/result.json) generated **104,397 tokens** and exhausted the configured
  **131,072-token context** with no complete kernel file. Its last model turn
  continued across successive 8,192-token chunks while repeating an unfinished
  kernel-writing command. The complete sampled prefix was preserved and the
  alignment audit passed. This is distinct from a written but uncompilable
  submission; a larger context window alone is not demonstrated to fix it.

These examples describe observable actions and outputs. They do not infer the
models' private intent or prove a single cause for all failures.


## A compilation milestone that still fails the task

[gptoss-retained-61](local/runs/gptoss-retained-61/result.json) is materially
different from the early all-uncompilable cases. Its final
[scalar PTX kernel](local/runs/gptoss-retained-61/last_kernel.py) compiles for B200,
and the trusted synchronization and race checks are clean. Terminal evaluation
reaches the independent GPU worker, which rejects the source **before numerical
GPU execution** because it has no required BF16 tensor-core MMA. The current
reward remains −1. Its docstring incorrectly claims that scalar arithmetic
satisfies the task's requirements.

The final source was written after **14,816 generated tokens**. Compilation was
confirmed by terminal evaluation, not by a model-issued compile/evaluate call:
the model used all 48 turns on `run_command`, with two explicit synchronization
checks. The all-draft audit additionally finds a compilable earlier scalar
version written at **14,296 tokens**. That earlier cost is a post-rollout
source milestone, not an observation delivered to the agent.

An independent CPU NumSim probe of the unchanged final source passes the
asymmetric-permutation case with zero error; see the
[diagnostic report](local/scalar-diagnostic/gptoss-retained-61/result.json).
The initial CPU diagnostic omitted the ordinary offline Cargo bootstrap; that
setup failure is retained separately, and the rerun uses the same registry
bootstrap as every actual rollout.

A separate [GPU numerical diagnostic](local/scalar-diagnostic/gptoss-retained-61/gpu-numerics-only/summary.json)
then tests the unchanged source against the **full nine-case suite twice**, with
fresh independent input seeds and service requests. **Both passes succeed.**
The scalar kernel takes 0.07138 ms versus approximately 0.03903 ms for the native
reference, about **1.83× slower**. This establishes numerical correctness on that
suite, not native-MMA eligibility.

Only an isolated diagnostic copy of the worker delays the native-instruction
rejection so that the numerical cases can execute. The
[exact diff](local/scalar-diagnostic/gptoss-retained-61/gpu-numerics-only/diagnostic-worker.diff)
and uploaded source hashes are retained. The diagnostic has its own task ID,
explicitly keeps `eligible=false`, and leaves the production evaluator, rollout
outcomes and rewards unchanged. No model candidate was edited and no diagnostic
feedback was returned to the model.

This is an important limitation on the blanket claim that older models cannot
produce a correct kernel: this run **does** produce a correct scalar GEMM, but
fails the required implementation contract. A correctness-first curriculum could
admit such kernels before requiring tensor-core use. Counterfactually retaining
the current speed formula while removing only the MMA eligibility gate would
give this artifact **+0.5**, versus its actual **−1**; the lower speed clamp makes
that a correctness signal, not a useful speed gradient in this latency range.
This single run also does not establish that the instruction profile caused the
partial improvement. A new correctness-first condition would need fresh rollouts
with a matching task statement and reward.
That calculation is not a changed reward or an RL training result. We have not
relaxed the benchmark or counted this diagnostic as a successful native-MMA
rollout.


[gptoss-control-62](local/runs/gptoss-control-62/result.json) provides a second,
different compilation milestone. Its final scalar source compiles in the
independent post-rollout dump audit, but its trusted CPU-check process was killed
(`cpu_check_execution`); no clean checker result or GPU numerical verdict was
obtained. It therefore does not qualify for the numerics-only diagnostic above.
Compilation alone is not counted as correctness, and this control result also
prevents attributing all compilation progress to the long instruction profile.
A killed checker is an inconclusive execution outcome, not a demonstrated
numerical mismatch or race verdict; it must not be attributed solely to model
capability. The recorded episode is retained unchanged.


## Another compilable source with an incomplete checker verdict

[coder30-control-61](local/runs/coder30-control-61/result.json) emits scalar TIRx
that the post-rollout audit lowers to PTX. Its first such draft was written at
8,613 generated tokens, and its final source at 10,714 tokens. This is a historical
instruction control, so compilation progress is not unique to the new profiles.
The final source requests 16,384 threads in a single block and contains no
`tcgen05` MMA. Trusted synchronization and race checks both return **incomplete**:
NumSim does not support the reachable `For(kind=THREAD_BINDING)` node.
PTX generation alone therefore establishes neither a launchable nor a correct
kernel. This source is not cleared for a GPU numerical diagnostic, and its
recorded task outcome and reward remain failure / −1.


## Partial checks mistaken for complete validation

[coder30-control-62](local/runs/coder30-control-62/result.json) passes the single
CPU NumSim asymmetric-permutation probe and Synccheck, then repeatedly declares
all requirements satisfied. It never calls the provided evaluator and spends
its last turns echoing a success claim and running `exit 0`. The actual terminal
Racecheck reports unordered write/write races, and the independent PTX audit
fails on a `uint16`/`bfloat16` store-type mismatch; the source also lacks the
required tensor-core MMA. A CPU numerical probe and clean synchronization report do not
establish race freedom or the independent GPU contract. The controller's delivered
progress explicitly said `has_verified_candidate=false` throughout these claims.
This is a validation/tool-selection error, not a malformed-call failure or absent
budget feedback. No GPU diagnostic is run for a source with known races.


## Infrastructure accounting and archive provenance

Two interrupted provider responses and four local pre-generation launch/load
failures are retained separately from the 68 completed model episodes. Local
records cover a CUDA-unavailable GPU, two idle-check races, and an external GPU
allocation causing OOM during Qwen-Next weight loading. Identical local
conditions/seeds were retried only before generation; no completed model failure
was resampled. See [the infrastructure records](local/infrastructure/) and
[dated study amendments](study-plan.json). The old and new scheduler handoff logs
are retained; active episodes were not interrupted when waiting launchers changed.

All 33 actual native initial token sequences passed the
[instruction/task/tool delivery audit](native-prompt-audit.json). All 192 archived
local draft instances, comprising 179 distinct source hashes, were examined by
the [post-rollout compilation audit](local/posthoc-drafts/index.json). Compilation
results were not fed back into model trajectories. Historical rollout sources
remain with each run; the final source snapshot and the input-invariance check
for the custom-instruction robustness fix are retained separately.

The [previous-archive audit](previous-archive-integrity.json) verifies 28 existing
sealed archives against their recorded hashes. They were not rewritten. The new
archive's member-by-member verification is recorded in
[trajectory-manifest.json](trajectory-manifest.json).
