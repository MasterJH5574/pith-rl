# gpt-oss-120b no-starter trials

Neither completed trial produced an eligible native kernel. This strengthens the
bounded negative result beyond Qwen3.8-27B; it does not establish a universal
need for a starter, and it is not a comparison of model benchmark capability.

The cached checkpoint is `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, with MXFP4
experts, BF16 activations, Transformers 5.3.0 and FlexAttention (including sinks).
The image, prompt, options, package versions, model identity and inference-kernel
hashes are preserved. These trials used native Harmony, with exact sampled token
IDs and behavior log probabilities. Tool observations were masked and the native
incremental response frames were checked against full template rendering.

| Run | Reasoning / seed | Context / turn budget | Outcome |
|---|---|---|---|
| [High](runs/gptoss-no-starter-45-native/actions.md) | high / 45 | 49,152 / 40 | 28 generations; context exhausted; no kernel.py |
| [Medium](runs/gptoss-no-starter-46-medium/actions.md) | medium / 46 | 65,536 / 40 | 40 generations; invalid library-wrapper candidate; no GPU evaluation |

Both began without a task-specific starter. Both were asked to write a first
draft by turn 8, but neither met that request. The high run made 20 recorded
knowledge-base commands, including direct reads of tcgen05 PTX semantics. It
tried importing a library GEMM factory in a scratch script and encountered the
CPU image's lack of Torch, then exhausted context without writing kernel.py.
Its 10,928 sampled tokens and 37,403 observation tokens filled the context after
an 821-token prompt. Elapsed time was 1,093.57 seconds.

The medium run made 14 recorded knowledge-base commands. It attempted to use
`apply_patch`, recovered with a heredoc when that command was unavailable, and
wrote a wrapper around a library factory rather than an inline native kernel.
The wrapper also assumed the wrong factory API. Synccheck was invoked at turns
14, 25 and 29; the source failed the authoring contract or Python syntax before
checker simulation could run. Later edits stubbed Torch and repaired a syntax
error but retained the incompatible wrapper. No Racecheck, PTX dump or GPU
evaluation occurred. The [final source](runs/gptoss-no-starter-46-medium/last_kernel.py)
is retained as a failed artifact, not a working kernel. Elapsed time was 619.13
seconds, with 5,818 sampled tokens and 23,611 observation tokens.

At turn 30 the medium run explicitly gave up in a native final message. The old
controller treated that message as an invalid tool call and repeated an
inappropriate Qwen-format hint for ten more turns. Those original samples remain
unchanged. The controller now recognizes Harmony final messages as unsuccessful
episode completion when no candidate exists and uses format-neutral correction
hints. This reporting/control-flow defect did not create the earlier wrapper
failure, but the last ten turns are not additional independent attempts.

Two preliminary launches failed before generation: SDPA is unsupported by this
model, and a quantization configuration object needed explicit serialization.
Those setup failures are excluded from capability outcomes. The runtime now loads
packed weights directly onto the target accelerator and records their configuration.

Both completed trajectories passed the independent token/prefix/logprob/mask audit.
No operator supplied a kernel, edited the model's workspace, or substituted an
action. The [full archive](trajectories.tar.gz) includes all four runs, process
logs, implementation snapshots, command outputs and original inference records.
