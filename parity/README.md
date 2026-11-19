# Backend parity

A matched pair of launch scripts that run one training job twice, once on each value of `--train-backend`, so their training curves can be compared directly. slime's reference backend is Megatron; PithTrain is the second one, added in [#1](https://github.com/mlc-ai/pith-rl/pull/1). The pair lives in the tree because RL is hard to get right, and a backend that already agrees with the reference on SFT is a much smaller thing to debug when it later disagrees on a policy loss.

There are two pairs. The SFT pair is the one described below and is the one with results; the RL
pair reuses every convention it established and has its own section at the end. Asynchronous RL, on
both backends, is in [ASYNC.md](ASYNC.md).

| | |
| :--- | :--- |
| `run-qwen3-30B-A3B-sft-megatron.sh` | the Megatron arm, SFT |
| `run-qwen3-30B-A3B-sft-pithtrain.sh` | the PithTrain arm, SFT |
| `sft_qwen3_30b_a3b.py` | the `PithTrainActorCfg` the SFT PithTrain arm names to `--pithtrain-config` |
| `run-qwen3-30B-A3B-rl-megatron.sh` | the Megatron arm, GRPO |
| `run-qwen3-30B-A3B-rl-pithtrain.sh` | the PithTrain arm, GRPO |
| `rl_qwen3_30b_a3b.py` | the `PithTrainActorCfg` the RL PithTrain arm names to `--pithtrain-config` |
| `slurm_launch.sh` | forms the multi-node ray cluster and runs one arm of one pair |

## The configuration

Qwen3-30B-A3B-Base, OpenHermes-2.5, two nodes of eight H200, PP=2 / EP=8, `gbs=512`, 64 steps.

The batch is not a free choice. slime packs a step's samples into bins of `--max-tokens-per-gpu`, rounds the bin count up to a multiple of `align_to = dp_size * mb_group`, and splits bins to reach it. Micro-batch size is `total_tokens / target_K`, so a badly chosen batch shreds the GEMMs:

| | |
| ---: | :--- |
| `dp_size` | 16 GPUs / PP 2 = 8 |
| `mb_group` | `min_chunks(pp=2)` = 2·pp = 4 |
| `align_to` | 8 · 4 = 32 |
| bins at `gbs=512` | 512 samples / 21 per 8192-token bin = 25 |
| `target_K` | `ceil(25/32)·32` = 32, i.e. 4 micro-batches per rank |
| tokens per micro-batch | 512 · ~377 / 32 ≈ 6,000 |

At slime's default `gbs=128` the same arithmetic gives 7 bins rounded up to 32 — a 4.6x split down to ~758 tokens per micro-batch, which starves the expert GEMMs to ~47 rows each. `gbs=512` brings that to ~380 rows. Raising `gbs` further is a sawtooth, not a ramp: the peaks sit at `gbs = 672·k`, and overshooting one is worse than undershooting it.

## The contract

**`diff` the two scripts and only the backend blocks may appear.** `SFT_CONFIG` and `WANDB_CONFIG` are byte-identical in both files; everything from `INFRA_CONFIG` down is the backend. A change to the dataset, the batch schedule, the seed or the optimization settings goes into both files in the same edit.

Three alignments are load-bearing:

- **`--num-rollout` and `--lr-decay-iters` must be the same number.** PithTrain's schedule spans `training.max_steps`, which slime computes from the rollout arithmetic; Megatron's spans `--lr-decay-iters`. The Megatron arm reads `${SFT_CONFIG[num-rollout]}` so the two cannot drift.
- **VPP=2 on the Megatron arm mirrors DualPipeV.** DualPipeV gives every rank two model chunks, so slime reports `vpp_size = 2` and `mb_group = min_chunks(pp)` for it. Megatron only enters that code path with virtual pipelining on, so the arm passes `--num-layers-per-virtual-pipeline-stage 12` **and** `--microbatch-group-size-per-virtual-pipeline-stage 4`. Without the second flag Megatron uses its default of `pipeline_model_parallel_size`, the two arms compute different `align_to`, and they run different numbers of micro-batches over identical data.
- **The optimizer settings must match by hand.** Megatron takes `lr`, `min-lr`, `lr-warmup-fraction` and `weight-decay` as flags; PithTrain takes the same numbers in `sft_qwen3_30b_a3b.py`. Nothing enforces this.

## Differences that are deliberate

| difference | why |
| :--- | :--- |
| `PYTHONPATH` to Megatron-LM on the Megatron arm only | PithTrain is installed in the environment, not sourced from a path |
| `--ref-load` on the Megatron arm only | the backends read different checkpoint formats, `torch_dist` against `torch-dcp` |
| no `MODEL_CONFIG` or `OPTIM_CONFIG` on the PithTrain arm | the model shape is derived from the HuggingFace config, and the parallelism, optimizer and schedule live in the config object |

Megatron excludes 1-D parameters (norms, biases) from weight decay, and both pairs' PithTrain configs now do the same through a two-group AdamW defined in each config, with no decay on the 1-D parameters; PithTrain's own `make_adamw_optimizer` decays everything. The SFT results below predate this and ran with the norms decayed on the PithTrain arm, at most about 6e-5 relative on the norm weights at lr 1e-5 over 64 steps. Megatron still logs more groups (`train/lr-pg_{0,1,2}`) than PithTrain, since it also splits by other attributes, but the decay each parameter gets now matches.

## Environments

The two arms cannot share an interpreter. slime pins torch 2.11+cu129 for Megatron's TransformerEngine and FlashAttention stack; PithTrain needs 2.13+cu130. Each script opens with an import guard that fails immediately rather than deep inside the actor.

- **PithTrain** — `build_pithtrain.sh` builds it into `.venv`. Note that `deep_gemm`'s compiled extension needs a newer glibc than some hosts provide, and it arrives transitively through `pithtrain.operators.linear`, so importing `torch` successfully is not evidence the environment works. Import `pithtrain` to check.
- **Megatron** — the cheapest route is a venv with `--system-site-packages` on top of an NGC PyTorch container, which already carries torch, TransformerEngine, apex and flash-attn, plus slime's pinned Megatron-LM and its pure-python dependencies. Two pins matter: `numpy==1.26.4` and `scipy==1.17.1`, matching slime's Dockerfile. slime asserts numpy 1.x, and NVIDIA's `modelopt` needs numpy 2, so under the pin `modelopt` becomes half-importable and Megatron's `get_model` fails on it; shadowing `modelopt` out of the environment is the coherent fix, since slime never uses it and Megatron guards every use behind an `ImportError` check.

Under `--debug-train-only` no SGLang engine runs, so the Megatron side does not need SGLang installed at all: slime makes those imports lazy.

`PARITY_BIN` points `slurm_launch.sh` at the right `bin/`.

## Preparing the workspace

`WORKSPACE` points at a workspace root holding `checkpoints/` and `datasets/`.

1. **Dataset and weights** — `workspace/prep_data.py` builds `datasets/openhermes2_5.parquet` (ShareGPT `conversations` mapped onto OpenAI `messages`, which is what `--input-key messages` reads) and downloads `Qwen/Qwen3-30B-A3B-Base` into `checkpoints/qwen3-30b-a3b-base/hf-import`. The **base** model, not the instruct one.
2. **Megatron checkpoint** — `workspace/convert_torch_dist.sh` into `.../torch_dist`.
3. **PithTrain checkpoint** — `workspace/convert_dcp.py` into `.../torch-dcp/00000000`. The arm passes the checkpoint root, not the step directory; the newest step under `torch-dcp/` is loaded, so the same flag resumes a preempted run.

## Running

One arm at a time, on two nodes of an existing allocation. `slurm_launch.sh <backend> <task>` runs `run-qwen3-30B-A3B-<task>-<backend>.sh`. For a SLURM array task, resolve the numeric JobId first — passing `<array>_<task>` to `--jobid` reads the pending array parent and fails:

```bash
scontrol show job <array>_<task> | grep -oP '^JobId=\K[0-9]+'
```

Both arms land in wandb under `PithRL/parity-sft`, grouped `qwen3-30b-a3b-base-sft-megatron` and `qwen3-30b-a3b-base-sft-pithtrain`.

## Results, SFT

Qwen3-30B-A3B-Base, 64 steps, two nodes of eight H200.

### The backends agree

Loss over the 63 shared steps:

| | |
| :--- | ---: |
| mean absolute delta | 6.178e-4 |
| median absolute delta | 3.600e-4 |
| max absolute delta | 2.479e-3 |
| first quartile mean | 7.908e-4 |
| last quartile mean | 2.353e-4 |
| divergence, last quartile over first | 0.30x |

**The two backends agree.** Three things support that rather than one:

- The mean delta is 6.2e-4 against a **3.76e-4 run-to-run floor measured within PithTrain itself**, from two launches of identical config and seed. The backends differ by less than twice what one backend differs from itself, so the gap is at the scale of nondeterminism, not of a defect.
- **Divergence contracts**, 0.30x from first quartile to last. A systematic fault — wrong weights, wrong data order, wrong loss normalization — grows with the step count. This shrinks as the loss descends, which is the signature of noise.
- `rollout/total_lengths` reads **377.18** against **377.12**, independent confirmation that both arms consumed the same tokens in the same order.

Bitwise identity is not attainable and is not the claim: the backends use different attention and GEMM kernels, different reduction orders, and separate optimizer implementations, and MoE dispatch is nondeterministic even run to run within one backend.

## The RL pair

`run-qwen3-30B-A3B-rl-{megatron,pithtrain}.sh`, plain GRPO on dapo-math-17k graded by the `math`
verifier, colocated on two nodes of eight H200 at PP=2 / EP=8 with the trainer resident on the GPU,
8k responses, AIME 2024 evaluated every 8 steps. 512 steps of 64 prompts is 32,768 prompts, about
1.9 passes over the 17,398.

**The Base checkpoint, graded by `--rm-type math`.** `deepscaler` returns 0 unless the response
closes a `</think>` tag, which a base model does not write, so under it a base model gets all-zero
rewards, all-zero advantages and no gradient. `math` grades the boxed answer alone.

**Plain GRPO, the same on both arms.** Advantages normalized within each prompt's group of 8
samples, the PPO clip at 0.2 on both sides, no entropy bonus. None of DAPO's additions: no
clip-higher, no dynamic sampling, no overlong shaping. The one departure from DeepSeekMath's GRPO
is the KL term, which needs the log-probs of a frozen reference policy and so a second set of
weights and a second forward per step. Megatron keeps one when `--kl-coef` or `--use-kl-loss` asks
for it; PithTrain holds one set of weights and refuses both flags, so both arms run without it.

### The configuration

| | |
| ---: | :--- |
| samples per step | `--rollout-batch-size 64` x `--n-samples-per-prompt 8` = 512 |
| optimizer steps per step | 512 / `--global-batch-size 512` = **1** |
| longest single sample | `--sglang-context-length 8704`, the 512-token prompt cap plus the 8,192-token response |
| `--max-tokens-per-gpu` | 8,192 |
| `align_to` | dp 8 x `min_chunks(pp=2)` 4 = 32 |
| micro-batches per rank | `ceil(512 * L / 8192 / 32) * 32 / 8`, for mean sample length L |

dapo-math prompts are 153 tokens at the mean (p50 140, p90 212, max 1547) against responses of up
to 8192, so the prompt is under two percent of a sequence and the packing arithmetic is set by the
response length alone.

One optimizer step per rollout is not a throughput choice. With `--kl-coef 0` and no critic,
a single step per rollout makes the importance ratio identically 1, which is
what lets both backends skip the forward-only log-probability pass. Raising the step count changes
the objective, not just the schedule.

slime bins a step's samples to `--max-tokens-per-gpu` and then splits bins to reach a multiple of
`align_to`, but a sample longer than the budget gets a bin of its own and blows through it.
PithTrain sizes its rotary cache from `training.sequence_length` and indexes it without a bounds
check, so that failure surfaces as an `IndexError` inside `forward_posemb`. Hence
`sequence_length` in `rl_qwen3_30b_a3b.py` is 8704, the engine's context, not the packing budget.

The cap on a sample is the engine's, not the rollout's. `--rollout-max-context-len`, which looks
like the flag that would bound prompt plus response, is only validated: the rollout sends
`--rollout-max-response-len` as `max_new_tokens` unchanged. `--sglang-allow-auto-truncate` makes the
engine shorten each request's `max_new_tokens` to fit its context instead of rejecting it, so no
sample leaves the engine longer than 8,704 tokens.

`--rollout-max-prompt-len 512` drops the prompts longer than that from both arms alike.

### Checkpointing and resume

Both arms are resumable, and a relaunch of either script is a resume. `--load` and `--save` name
the same run directory, `checkpoints/qwen3-math-<backend>`, written every 16 steps and on the last.
`--start-rollout-id` is left unset, so slime takes the step counter from the checkpoint the backend
loaded and restores the dataset position saved with it. `WANDB_RUN_ID` and `WANDB_RESUME=allow`, set
in the Ray runtime environment, reattach the same run in `PithRL/parity-rl`, named
`qwen3-math-megatron` and `qwen3-math-pithtrain`, so a preempted run continues its own curves.

The first launch differs by backend. Megatron falls back to `--ref-load`, the base `torch_dist`,
while the run directory holds no checkpoint. PithTrain has no such fallback and loads the newest
step under `<load>/torch-dcp/`, so its script links the base `torch-dcp/00000000` into the run
directory as step 0. Its saves are numbered by completed steps, so the one after step 15 is
`00000016`, and it is the newest that loads.

A checkpoint is about 400 GiB on either arm, most of it fp32 Adam state, and neither backend prunes
old ones.

### The contract

Same as the SFT pair, one block wider. **`diff` the two scripts and only the header comment, the
backend blocks and the wandb group may appear.** `RL_CONFIG` and `SGLANG_CONFIG` are byte-identical
in both files, and `WANDB_CONFIG` is too except `wandb-group`; everything from `INFRA_CONFIG` down
is the backend.

`SGLANG_CONFIG` is shared rather than per-arm because the RL parity claim rests on the two arms
generating from identically configured engines — an engine difference moves the rewards, which is
the metric. Both arms keep the trainer resident (`--no-offload-train`), so both engines reserve
the same 0.45 of the GPU.

Three alignments are load-bearing, and only the first carries over from the SFT pair:

- **The optimizer settings must match by hand.** Megatron takes them as flags, PithTrain in the
  config object. Note `adam-beta2` is 0.999, not the 0.98 of `scripts/run-qwen3-30B-A3B.sh`:
  The AdamW in `rl_qwen3_30b_a3b.py` leaves its own betas, so 0.999 is the number the two arms both use. It
  also exempts the 1-D parameters from weight decay, as Megatron does. The 512-step runs predate
  that and decayed PithTrain's norm weights, about 5e-5 relative over the run at lr 1e-6.
- **The learning rate is constant on both arms**, `--lr-decay-style constant` against
  `make_constant_scheduler`. The SFT pair had to align `--num-rollout` with `--lr-decay-iters`
  because both schedules decayed; with a flat schedule there is nothing to align.
- **`--rollout-seed 42` on both arms.** It seeds the prompt shuffle and the prompt sampling. It
  does not make the two arms' *generations* identical — that is what makes the RL claim weaker.

### What the RL comparison can and cannot claim

The SFT pair compares loss curves, because both arms consume byte-identical data in the same
order. RL does not have that: the loss is computed over sampled rollouts, and two runs of the same
arm do not see the same responses. Comparing `train/loss` between the backends is close to
meaningless here.

The metrics that carry the comparison are **`rollout/rewards`** and **`train/grad_norm`**
trajectories. Read them as distributions over rollouts rather than pointwise: the
claim is that the two arms' reward curves rise together and their gradient norms live in the same
range, not that any single rollout agrees. Establish the run-to-run floor *within* one backend
first, as the SFT pair did, or there is nothing to compare the gap against.

### Deliberate differences, beyond the SFT pair's

| difference | why |
| :--- | :--- |
| `--ref-load` on the Megatron arm only | the base weights a fresh Megatron run starts from; PithTrain's come from the step-0 link under `--load` |
| no `--use-kl-loss` on either arm | PithTrain refuses it, having no reference policy, so both arms drop it |

**Rollout routing replay is on in both arms.** `--use-rollout-routing-replay` makes the trainer
route every token through the experts SGLang chose for it, so a near-tied router score cannot
send the trainer through a different FFN than the one that sampled the token. The two backends
implement it differently: Megatron keeps one FIFO per router, PithTrain keys a store by
`(micro-batch, layer)` because DualPipeV does not call the gates in 1F1B order.

That makes `train/train_rollout_logprob_abs_diff` the number this pair is really about. At one
optimizer step per rollout the training forward runs on exactly the weights SGLang sampled with,
so the per-token gap between the trainer's log-probs and SGLang's measures weight sync, routing
replay and the kernels together, on every step and at no extra forward. Both backends report it
unasked. A two-backend curve comparison cannot tell "both right" from "both wrong the same way";
this can, because SGLang is the third party.

### Preparing the workspace

The same `checkpoints/qwen3-30b-a3b-base/` tree as the SFT pair: `hf-import` from
`Qwen/Qwen3-30B-A3B-Base`, `torch_dist` for the Megatron arm, and `torch-dcp/00000000` for the
PithTrain arm, which `workspace/convert_dcp.py` writes from `hf-import`.

The datasets are `datasets/dapo-math-17k.jsonl` and `datasets/aime-2024.jsonl`, from
**`zhuzilin/dapo-math-17k` and `zhuzilin/aime-2024`**, which is what every slime reference points
at. Not `BytedTsinghua-SIA/DAPO-Math-17k`: the upstream repo is parquet in verl's nested schema
and converting it would put a transformation with no baseline behind it underneath the reward
signal. Both files already carry exactly `{prompt, label}` with `prompt` a one-message list, which
is what `--input-key prompt --label-key label --apply-chat-template` reads.

### Weight sync

Both arms pass `--update-weight-transport nccl`, which under `--colocate` means CUDA IPC: the
engine sharing a GPU with a training rank is handed a handle into that rank's memory and copies
the new weights out of it, with no filesystem and no network in between. This is slime's default
transport. The PithTrain backend refuses `--update-weight-transport disk`; without `--colocate` it
broadcasts over NCCL instead, which is how the asynchronous pair in [ASYNC.md](ASYNC.md) runs.

On the PithTrain side the transport is
[`update_weight_tensor.py`](../slime/backends/pithtrain_utils/update_weight_tensor.py). PithTrain's
canonical names are already HuggingFace names minus the `model.` prefix, so what remains is
placement. Each engine needs the whole model while each rank holds one pipeline stage, and SGLang's
`tp_worker` deserializes only `serialized_named_tensors[tp_rank]` and calls `load_weights` on it, so
a name missing from worker i's payload is never written. The transport therefore replicates each
bucket onto every rank, along the pipeline group and then the stage group, and every rank hands its
own engine the whole bucket.

Which rank holds which parameter is resolved by an `all_gather_object` of parameter names, not by
arithmetic on the mesh: experts are duplicated across the expert mesh's data-parallel degree and
partitioned only by the expert-parallel one. The same gather checks the union of all ranks against
`model.safetensors.index.json`, so a break in the naming convention fails at the first sync.

The transport publishes at the checkpoint's dtype. PithTrain's FSDP2 master parameters are fp32,
so an unshard yields tensors twice as wide as the bf16 checkpoint the engines serve.
`iter_hf_parameters` casts them on the device at the yield point, to the per-tensor dtypes read from
the source checkpoint's safetensors headers, so only bf16 bytes are broadcast and handed over IPC.

### Environments

The SFT pair ran under `--debug-train-only`, so no SGLang engine ever started and the two arms only had to import their own trainer. The RL pair drops that, and colocation puts SGLang engines in the same job as the trainer, which means one interpreter has to hold both the engine and the training backend.

For the PithTrain arm that was expected to be the blocking problem, and it is not. slime's reference base is `slimerl/sglang:v0.5.15.post1-cu129`, which pins torch 2.11, but **SGLang 0.5.18 moved the project to torch 2.13 / CUDA 13**, which is what PithTrain already requires. `sglang==0.5.20` with `sglang-kernel==0.4.7` installs on top of PithTrain's torch without moving it, and serves Qwen3-30B-A3B from the same interpreter that imports `pithtrain`. `build_pithtrain.sh` builds that environment into `.venv`, which serves both the SFT and RL pairs.

Two things are worth knowing before reproducing it. SGLang depends on `sgl-deep-gemm`, whose top-level package is also named `deep_gemm`, so installing it silently overwrites DeepSeek's `deep_gemm` that PithTrain uses and leaves one directory holding two different `_C` extensions — which still imports, and so fails late rather than loudly. And `XDG_CACHE_HOME` alone does not keep `$HOME` clean here: SGLang, flashinfer and torch each resolve `~/.cache` directly, so `SGLANG_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE` and `TORCH_HOME` have to be set too — and `SGLANG_JIT_CACHE_DIR` on top of them, because SGLang's JIT build directory resolves `~/.cache/sglang/jit` without consulting `SGLANG_CACHE_DIR`. Two runs sharing that directory is not only untidy: their `nvcc` invocations land in the same build directory and one of them dies with `Could not open output file`.

slime's five SGLang patches target 0.5.15.post1 and do not apply to 0.5.20 as they stand. The PithTrain arm carries a port of the two parts it uses, in `docker/patch/v0.5.20/` under slime's file names, applied by `build_pithtrain.sh`: from `sglang-release_hicache.patch`, repeatable memory release and resume, so a second resume of a memory type is a no-op instead of a `KeyError` that kills the engine; and from `sglang-deterministic.patch`, a synchronize after a CUDA IPC weight load, so the trainer's buffer is not freed while the engine's copies are in flight. The rest serve features this pair does not use: top-p replay, delta weight sync, the hierarchical cache, PD disaggregation, multimodal models, and GLM-5, DeepSeek and FP8 kernel paths. The per-hunk triage is in `workspace/sglang-patch-port/ledger/`.

Neither patch set makes Qwen3 bf16 inference deterministic. For this model that is upstream SGLang's `--enable-deterministic-inference`, which neither arm passes (`--sglang-enable-deterministic-inference` in slime), so both engines sample nondeterministically.

The Megatron arm runs in slime's published image, `slimerl/slime:nightly-dev-20260827a-cu129`, the tag matching `docker/version.txt`. It is imported with `enroot import docker://slimerl/slime:<tag>`. The step runs without the host MOFED mount (`MELLANOX_MOUNT_DRIVER`), because the image ships its own verbs libraries and NCCL segfaults in `ncclCommInitRank` when the host's are mounted over them. The image carries SGLang 0.5.15.post1 with slime's five patches, torch 2.11, TransformerEngine, apex and Megatron-LM at slime's pinned commit. The arm script puts the repository first on the Ray `PYTHONPATH`, so it shadows the copy of slime the image installs. The Megatron RL results in this document were produced in an equivalent hand-built environment on the Megatron-LM NGC container, which this image replaces.

The Megatron arm stays on **0.5.15.post1** while the PithTrain arm runs **0.5.20**, and staying is the right call rather than a concession: slime's five patches exist upstream only for 0.5.15, so moving it up would drop the parts of them the Megatron path uses. The deterministic patch's `sgl-kernel` hunk changes an FP8 quantization kernel, which a bf16 Qwen3 run does not use.

The consequence to record with any result: **rollout-side timings are not comparable across the arms; training-side ones are.** Note also that `--sglang-cuda-graph-bs`, which `scripts/run-qwen3-30B-A3B.sh` uses, is deprecated in 0.5.15.post1 in favour of `--cuda-graph-bs-decode`; it still works through a shim but will break on a future SGLang.

### Allocator settings

Neither colocated arm sets `SLIME_ENABLE_EXPANDABLE_SEGMENTS`, the same as the SFT pair. The PithTrain `ASYNC=1` arm sets it on the train actors through `--train-env-vars`.

[`train_actor.py`](../slime/ray/train_actor.py) asks for expandable segments on every train actor, but [`torch_accelerator.py`](../slime/utils/accelerator/torch_accelerator.py) gates the request on `SLIME_ENABLE_EXPANDABLE_SEGMENTS`, which defaults to `"0"` — and only the success path logs, so a disabled allocator is indistinguishable from a working one in the log.

Turning them on in the PithTrain arm was tried and backed out. It does remove the fragmentation that 8,192 tokens per GPU runs close to, but it breaks the CUDA IPC weight transport — every engine dies at the first sync with `pidfd_getfd: Operation not permitted` — and it costs 150-190 s on the first step and 20-60 s per rollout inside `sleep()`. What keeps the step on the device instead is `--log-probs-chunk-size`, 1024 on both arms, which bounds the transient fp32 copies of the logits the log-probability pass makes.

The async trainer has neither problem: its weights stay on the device and the sync is a NCCL broadcast. There, on the same node and the same batches (train-only replay of an async batch mix, mean 2380 tokens, cap 7808), expandable segments left the throughput unchanged (167 vs 170 TFLOPS, 20.4 vs 20.6 s per step) and cut the reserved-but-unallocated memory at the peak from 23 to 11 GiB. The async run that OOMs at its first step with many responses at the cap (117 GiB allocated + 13 GiB reserved-unallocated on GPU 0) trains all its steps with them on. Details in mlc-ai/pith-rl#7.

The step still runs at the edge of the device. Sampled every 5 s with nvidia-smi under the earlier configuration, with the PithTrain trainer offloaded and its engine at 0.7, PithTrain touches 139 of 139.8 GiB on every GPU and the caching allocator logs an out-of-memory retry on a few ranks once per step, which it recovers from; Megatron peaks at 136. A longer budget needs memory back before it needs anything else.
