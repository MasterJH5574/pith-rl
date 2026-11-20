# Why DeepSeek uses more generated tokens in our direct controller

The observed gap is primarily **more reasoning before acting**, not substantially
more emitted code, malformed tool calls, lost history, or a smaller context
window. In successful attempts, the direct controller averages 32,854 generated
tokens to first correctness versus 13,498 through Codex. Of the 19,356-token
difference, **95.6% is additional reasoning**. About **86.4% of the gap occurs
before or in the request that writes the first substantial implementation**.

Reducing direct-controller usage toward the Codex range is a plausible target.
It has not yet been demonstrated by changing the controller. This analysis
identifies measured behavior and testable interventions, not a causal proof that
one instruction or serialization change will produce a particular saving.

This is an offline reanalysis of the [sealed nine-run study](../deepseek-rollouts-20261025/README.md).
No new inference, API spending, kernel edits, or rollout-controller changes were
performed. The existing study archive and its checksums remain unchanged.

## Token accounting

These numbers use provider-reported output and reasoning counts through the first
correct GPU evaluation. They exclude final explanations after success. The
direct failure is reported separately rather than averaged into successful
milestones. Both arms use the same DeepSeek alias/tokenizer family.

| Successful-attempt mean | DeepSeek through Codex (3) | DeepSeek direct (2) | Difference |
|---|---:|---:|---:|
| Reasoning tokens | 8,203 | 26,705 | +18,501 |
| Other generated tokens: commands, source, messages | 5,294 | 6,150 | +855 |
| Total generated tokens | 13,498 | 32,854 | +19,356 |

The failed direct attempt generated 42,421 tokens, including 35,344 reasoning
tokens. Including complete episodes and the failed attempt, the observed total
generated tokens per verified success are 14.0K for Codex and 54.1K for direct.
That is a descriptive efficiency statistic for this small pilot, not an estimate
of a stable population success rate. All three Codex-hosted successes occurred
before 20K generated tokens; neither direct success did.

Output tokens are not input billing. Re-sending old reasoning/tool results
increases input processing; it does not itself count the same text again as
newly generated output. The audit reconciles output counts to each unique API
response and does not count cached input as generated tokens.

## Where the difference appears

| Generated tokens, successful-attempt mean | Codex | Direct |
|---|---:|---:|
| Requests before first substantial implementation | 9,696 | 19,382 |
| Request that writes that implementation, including its reasoning | 2,053 | 9,097 |
| Subsequent repairs and validation through correctness | 1,749 | 4,376 |

These are auditable request boundaries, not a classifier that declares every
research token wasteful. Early unchanged factory probes/reference copies are
excluded from the substantial-implementation milestone. The relevant first
implementation calls are Codex 32/14/13 and direct 37/47/38. Source files and
tool arguments verify those boundaries. Combined write-and-check commands can
also contain checks within the same request.

| Attempt | Strategy | First substantial implementation call | Largest single reasoning response | Correct? |
|---|---|---:|---:|---|
| Codex 1 | Small single-CTA kernel | 32 | 1,226 | Yes |
| Codex 2 | Adapt public two-CTA kernel | 14 | 1,142 | Yes |
| Codex 3 | Adapt public two-CTA kernel | 13 | 1,304 | Yes |
| Direct 1 | Small single-CTA kernel | 37 | 8,000 | Yes |
| Direct 2 | Small single-CTA kernel | 47 | 12,330 | No |
| Direct 3 | Small single-CTA kernel | 38 | 6,030 | Yes |

The direct implementation-writing responses alone consume 10,069 / 14,264 /
8,125 generated tokens, of which 8,000 / 12,330 / 6,030 are reasoning. In contrast,
the three Codex implementation-writing responses use 2,980 / 1,258 / 1,920 total
tokens. No Codex-hosted response in these attempts exceeds 2K reasoning tokens;
the direct attempts have 4 / 6 / 4 such responses. The direct runs repeatedly
consider implementation alternatives and unresolved API/descriptor/synchronization
details before executing a candidate. Much of the difference is within requests,
not merely a higher number of requests.

For example, direct attempt 1 used only 34 API responses in its full episode,
while Codex attempt 1 used 45. The direct episode nevertheless generated almost
twice as many tokens. Fewer HTTP/tool round trips alone would not close that gap.

## Concrete trace findings

**Finding the reference works.** The Codex runs first refer to the relevant
GEMM source by calls 5/3/3; the direct runs by calls 7/5/6. All receive the exact
same 3,278-character task prompt. Public reuse is explicitly encouraged in both.
There is no evidence that the direct model lacked the reference, permission to
reuse it, a working Torch installation, or the native checkers.

**Acting on the reference differs.** Codex attempts 2 and 3 immediately tested
the existing factory at 128, observed the zero-grid failure, and stayed with
copying and adapting it. Direct attempt 1 also tested that factory but then
switched to a small rewrite. All three direct attempts ultimately chose a small
single-CTA implementation and read substantial low-level API source to build it.
The rewrite requires decisions about loads, shared-memory layout/descriptors,
MMA issue, barriers, TMEM reads and stores that the existing reference already
implements. That provides a concrete explanation for some extra work.

Strategy is only part of the story. Codex attempt 1 used the same broad single-CTA
approach and reached correctness at 17,004 generated tokens, versus 32,736 and
32,972 for the successful direct attempts. Those are 125-, 121- and 137-line
final kernels, respectively. A larger submitted source is not the explanation.
This is a descriptive comparison of independently sampled runs, not a matched-seed
strategy intervention.

**Late experiments leave little repair budget.** Direct attempt 2 found the
reference by call 5 but wrote its implementation only at call 47. Its attempted
NumSim load then reported 12 implicit shared-memory loads forbidden by the
low-level IR contract. Call 48 edited the code, but an ad hoc `factory_contract`
import from `/workspace` failed because `/opt` was not on that Python path. The
documented absolute-path harness command remained usable. The episode ended at
the call cap, without native compilation or GPU evaluation.

Direct attempt 3 encountered the same implicit-load error category at call 40,
repaired it at 41, compiled at 42 and passed the GPU judge at 45. This supports
reserving room for experimentation and repair. It does not prove that forcing a
draft at a particular turn would fix every failure.

**Real semantic repair is possible.** Direct attempt 1 used NumSim to identify
an invalid TMEM warp-lane access, inspected its PTX/mapping, fixed the offset,
and passed both CPU checkers and GPU numerics. The model can convert concrete
feedback into useful corrections. The opportunity is to reach such feedback
earlier rather than treating extended up-front deliberation as sufficient.

## What differs in the actual requests

| Component | Through Codex | Direct controller | Interpretation |
|---|---|---|---|
| Task text | Same 3,278 characters | Same | Task instructions alone do not explain the gap |
| General coding instructions | 16,979-character developer message | 168-character system message | Substantial behavioral/profile difference |
| Other initial context | 3,999-character skill catalog and environment metadata | None | Extra prompt context exists; it is not all useful |
| Task tools | MCP namespace plus generic Codex tools | Three top-level function tools | Presentation differs; actual shell/checker capabilities are shared |
| Tool results | Text content blocks, with tool output directly in them | JSON-serialized MCP envelope containing another JSON string | Direct adds an unnecessary escaping layer |
| Reasoning history | Full prior reasoning content retained | Full prior reasoning content retained | No evidence of a lost-history/rethinking bug |
| Effort/output limit | `high`, 32768 | `high`, 32768 | No configured smaller Codex output limit explains the difference |
| Completed responses/context | No output cutoff or compaction | No output cutoff/context exhaustion | Not a truncation rescue advantage |

The Codex coding instructions emphasize minimal focused changes, avoiding
unnecessary complexity, specific validation, concise communication, and avoiding
unnecessary rereads. The direct system instruction essentially identifies the
agent and says to use tools and repair failed evaluations. The shared task
already recommends reuse and focused lookups, so this is reinforcement and
broader coding policy, not a missing permission to copy.

These instructions are a plausible cause of the more action-oriented behavior;
the existing samples do not isolate their effect. Codex also includes unrelated
skills/tool-discovery overhead. Its three attempts made 4/3/11 non-task protocol
calls (resource discovery, a goal query, or a failed input request). We should not
copy that overhead as an optimization. Both arms have the same functional
candidate-editing and evaluation abilities.

The direct loop calls `json.dumps(observation)` on an MCP response already holding
JSON text in its content block. Codex passes the content as text blocks instead.
Flattening the direct run's final retained tool-result history, without deleting
any result text, would remove 5.28% / 4.72% / 5.14% of its characters. That is a
measurable readability/input-size improvement, not evidence for a 2–3× reduction
in generated output. Its behavioral effect needs a rollout comparison.

The offline audit checked **all 218 rollout requests**: both controllers preserve
the complete content of every prior reasoning item. Codex removes some transport
metadata such as item IDs/status, not the reasoning text. There is no basis for
dropping reasoning history to imitate a supposed Codex memory advantage.

Some differing fields are unlikely explanations. DeepSeek documents that
`reasoning.summary` accepts a value but does not generate a summary, that
`parallel_tool_calls` is ignored, and that `prompt_cache_key` is unsupported.
It also treats `developer` messages as `user` messages and uses plain reasoning
content rather than encrypted reasoning state. Preserve actual roles/content
when testing parity; do not assume another provider's role or caching semantics.
These compatibility details come from the [DeepSeek Responses guide](https://api-docs.deepseek.com/guides/responses_api/).

## Recommended changes and a test that can answer the causal question

1. **Normalize text observations.** Return MCP text as Responses `input_text`
   content blocks, preserving result text, progress, truncation notices and
   errors. Keep every reasoning item and paired call ID. This closes a known
   representation difference and is small enough to validate independently.
2. **Test the coding instruction profile.** In the direct loop, use the archived
   Codex general coding instructions with their recorded message role as a
   diagnostic arm. Keep task, model effort, tools, budgets and judge fixed.
   This tests the instruction/profile difference without rewriting the harness.
   If it helps, derive a shorter task-neutral policy and test it separately.
3. **Use experiments to resolve uncertainty earlier.** A production policy should
   encourage testing a self-discovered candidate or the smallest relevant API
   probe once the model has enough information, then making local repairs from
   observed errors. A copied reference or any implementation strategy remains
   optional. Do not name the GEMM source or supply shape-specific adaptation code.
   Track whether research produces a runnable check, not just whether a file exists.
4. **Keep resource and correctness criteria explicit.** Record first candidate
   check, first compile, reasoning per response, last error, calls remaining,
   pass-by-token-budget, and total tokens per verified success including failures.
   Continue to require independent CPU checks, all nine GPU cases and recheck.

A useful first experiment is a 2×2 comparison within the direct controller:

| Arm | Instruction profile | Tool-result representation |
|---|---|---|
| A | Current minimal profile | Current nested JSON |
| B | Current minimal profile | Flattened text blocks |
| C | Archived Codex general coding profile/role | Current nested JSON |
| D | Archived Codex general coding profile/role | Flattened text blocks |

Retain the same top-level task functions in all four arms, full native history,
`high` effort, output/context budgets, 48 task calls, and empty workspace. The
profile arm changes wording and role as a named factor; if it wins, role and
wording can be separated afterward. Namespace/tool-schema parity can be another
independent follow-up if a gap remains. Repeat a contemporary Codex control to
detect API drift. Start with at least five independent episodes per arm, then
expand rather than claiming reliable equivalence from a few successes.

An initial engineering target is roughly **12–18K generated tokens to correctness**
and success reliability comparable to the repeated Codex control. This is a
target, not a forecast. Report all-attempt success by 20K generated tokens and
tokens per verified success so reduced generation cannot hide increased failures.
Confirm the resulting policy on additional allowed shapes before generalizing.

Do not start by reducing the output cap, deleting reasoning history, lowering
reasoning effort, adding a named reference/exporter, or forcing a turn-12 draft.
Those are different interventions and can suppress necessary work or change the
task. Lower effort or a draft deadline can be tested later as separate ablations.

The broader takeaway is that the current model and environment can already solve
the task. The remaining direct-controller gap is largely in how the model spends
its reasoning and chooses when to act. The traces support improving that policy;
they do not establish that open models inherently need twice as much reasoning
or that Codex has access to a missing kernel tool.

## Reproduction and supporting records

Run the offline analysis with:

```sh
python3 artifacts/tirx-b200/deepseek-controller-analysis-20261026/analyze.py
```

- [Machine-readable attribution, exact request references and action mappings](analysis.json)
- [Analysis implementation and phase definitions](analyze.py)
- [Codex-hosted representative request with the coding instructions](../deepseek-rollouts-20261025/api/0003-deepseek-codex-r1.request.json)
- [Direct implementation-writing response](../deepseek-rollouts-20261025/api/0065-deepseek-direct-r1.response.json)
- [Failed direct attempt, including all commands](../deepseek-rollouts-20261025/runs/deepseek-direct-r2/analysis.json)
- [Successful direct repair trace](../deepseek-rollouts-20261025/runs/deepseek-direct-r3/analysis.json)
- [Original study, kernels, complete archive and validation](../deepseek-rollouts-20261025/README.md)

All statistics are derived from sealed artifacts. Request IDs and tool arguments
join generated usage to actual actions, rather than re-tokenizing prose or
estimating reasoning from character lengths. The phase classification is manual
and explicit. Three Codex attempts versus two successful direct attempts are a
small, unpaired sample with strategy selection and prompt/protocol differences;
the proposed experiments are necessary to attribute causes and verify savings.
