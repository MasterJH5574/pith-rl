# Minimal compaction pilot — inference only

After promoting reward v2, we added one optional checkpoint at a completed
tool exchange in the local Qwen controller. New episodes can trigger at 80% of
context; the paired runner instead requests the handoff after a first-correct
checkpoint. A single token budget covers the summary and subsequent work. If
the note is empty, truncated, tool-shaped, cannot shrink the context, or cannot
fit, it does not replace the execution history. Sampled summary tokens still
consume budget. Full history is the default.

The auxiliary call uses the [frozen prompt](../../../setup/tirx-b200/prompts/compaction-v1.txt).
The coding instruction mandates tool calls, which conflicts with requesting a
note; the summary call therefore has a dedicated system preamble with no tools.
The sampled execution transcript is retained in its input. Reconstruction keeps
the objective, a small verified-result record from delivered feedback, the note
and up to two recent complete exchanges. Full evaluator and source records and
working files are separately preserved. The controller does not assume the note
is factual. A summary's interpretation never changes evaluator credit.

Closed execution and summary contexts retain the token IDs, sampled log
probabilities and loss masks; each backend generation retains exact input IDs
and output records. Alignment is checked across every logical segment, including
a rejected summary. The final Sample's flat token fields describe **only the last
segment**. These episodes are explicitly inference-only; trainer packing vs.
separate sequences is still undecided.

## What was tested

- A controlled tool conversation using the real 27B tokenizer checked accepted
  and deliberately truncated summaries. Acceptance shortened the active context;
  truncation kept the identical previous context while charging summary tokens.
  See [mechanical checks](check-final.log).
- In a CPU smoke with a real **Qwen3.5-0.8B** model, the early coding-preamble
  version attempted a tool action in the note. The final dedicated summary call
  returned a 330-token note and the next generation used 1,190 rather than 2,873
  input tokens. [Smoke result](small-model-final/result.json). The first three
  tool calls were fixtures, not an autonomous GEMM run. The note preserved a
  marker but interpreted a file-presence check too strongly. This demonstrates
  mechanics, not semantic fidelity or improvement in kernel performance.
- A [restored 27B acquisition](archive-boundary.log) retained its source hash and
  passed fresh CPU/GPU evaluation after a forced checkpoint. Active context went
  from 79,141 to 3,693 tokens; exact inputs, generated tokens, masks and log
  probabilities matched all 45 inference records. The 43 historical calls are
  real; the two new calls (note and submit) were scripted to isolate replay
  correctness. This ratio is not a learned-summary efficiency result.
- No 27B-generated full-history vs. compact-history performance estimate is
  claimed. All local inference GPUs were occupied at the [availability check](gpu-availability.csv).
  The separate external GPU judge was available for verification.

## Matched test when an idle inference GPU is available

Use the repository root, durable runtime and an idle local device distinct from
the judge. The runner checks device idleness before loading 27B. It restores
the same immutable first-correct workspace in two fresh sandboxes, uses the
same seed, latency-only feedback and total additional budget, and retains both
alignment reports. Pass a **new** output directory. Compare best rechecked
latency, total sampled tokens (including summary), and any repeated failures;
a single seed would be a pilot only.

```sh
source setup/tirx-b200/runtime-env.sh
CUDA_VISIBLE_DEVICES=GPU-... "$B200_PYTHON" setup/tirx-b200/run_compaction_pair.py \
  artifacts/tirx-b200/optimization-20261101/qwen-302 \
  "$B200_RUNTIME_ROOT/runs/compaction-pair-302"
```
