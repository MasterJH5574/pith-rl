# Asynchronous RL on the PithTrain backend

PithTrain trains asynchronously the way slime v0.4.0 trains Megatron asynchronously: through
`train.py`, with the engines on GPUs of their own, the fully-async rollout worker generating while
the trainer steps, a NCCL broadcast of every new policy into the engines, and a PPO ratio taken
against the log-probs of the policy that actually sampled each token.

| | |
| :--- | :--- |
| `run-qwen3-30B-A3B-rl-{pithtrain,megatron}.sh` | the RL pair; `ASYNC=1` selects the asynchronous variant |
| `run-qwen3-30B-A3B-eval-aime-pithtrain.sh` | AIME 2024 with 64 samples per prompt on one HuggingFace checkpoint |
| `eval_qwen3_30b_a3b.py` | the config the eval script names: the RL config pointed at `EVAL_HF_CHECKPOINT` |
| `dcp_to_hf.py` | a PithTrain DCP checkpoint as a HuggingFace checkpoint SGLang can serve |
| `compare_rl_runs.py` | reward windows, in-run evals, step time and async health, from the run logs |
| `compare_parity_runs.py` | per-step deltas between runs on identical data: the SFT pair, the replay test |

## How slime v0.4.0 runs async RL

v0.4.0 deleted `train_async.py`, which overlapped one prefetched rollout with one training step. The
overlap now lives in the rollout function, and `train.py` is the only driver:

- `--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async` starts a
  background worker in the rollout manager that keeps a fixed pool of groups in flight across
  rollout boundaries. Each `generate(rollout_id)` takes `--rollout-batch-size` finished groups from
  its queue; the surplus stays queued.
- The engines need GPUs of their own (`--rollout-num-gpus`, no `--colocate`).
- After each step the driver calls `pause_rollout_admission`, the `update_weights` of the actor,
  then `resume_rollout_admission`. `--flush-cache-interval` decides the pause: a flushing sync
  aborts in-flight requests, which the worker requeues and resumes from their partial response, and
  drops the KV cache; any other sync pauses in place and lets them continue under the new weights.
- A sample can therefore be older than the policy being trained, and one response can span several
  policies. `--use-rollout-logprobs` makes the loss take the old log-probs from the per-token
  log-probs SGLang recorded, which are exact in both cases. Without it, one optimizer step per
  rollout takes them from the training forward itself and the ratio is identically 1.
- Evaluation keeps using `slime.rollout.sglang_rollout.generate_rollout` (`--eval-function-path`)
  on the same engines.

## What PithTrain needed

| change | where |
| :--- | :--- |
| A NCCL transport for engines on other GPUs: the sync plan and bucket replication of the IPC transport, then a broadcast from rank 0 into one group of every engine GPU; the pause follows `should_flush_cache`, as on Megatron | `slime/backends/pithtrain_utils/update_weight_distributed.py` |
| `_send` split into `_replicate_bucket` and the hand-off, the pause in `_pause_engines`; colocated behavior unchanged | `update_weight_tensor.py` |
| The transport chosen by `--colocate`; `update_weight_start_version` seeded from the start rollout | `actor.py` |
| `pithtrain.kernels.tune_kernels()` before and after the first training step | `actor.py` |
| Runs without `--colocate` accepted; an asynchronous rollout requires `--use-rollout-logprobs` and refuses `--colocate` | `arguments.py` |

The objective needed no change: `make_policy_objective` already took `old_log_probs` from
`rollout_log_probs` under `--use-rollout-logprobs`, mirroring `policy_loss_function`.

pith-train 74e8974 (#133) runs its SM90 BF16 expert GEMMs at a default launch config until
`tune_kernels()` installs a tuned one; pith-train pretraining calls it before the first step and
after it, and the actor now does the same. The tuning cache defaults to `~/.cache/pithtrain/tuning`
and `PITHTRAIN_TUNING_DIR` moves it. The first step of every launch also compiles the CuTe kernels,
so it takes a few minutes longer than later steps.

Four fixes in shared code apply to both backends:

- **SGLang 0.5.18+ answers `/get_weight_version` with a 404.** The fully-async path reads each
  engine version for the staleness metrics; `get_weight_version` now reads `/model_info` and falls
  back to the old endpoint for 0.5.15.
- **A failed router registration was silent.** The router adds a worker in a background job that
  can fail after `POST /workers` returns, leaving an engine that receives weight updates but no
  requests. Registration now waits for the worker to appear in `GET /workers` and re-posts.
- **`GenerateState` shared one `asyncio.Semaphore` across event loops.** The worker generates on
  the event loop of its own thread and evaluation on the global one; each loop now gets its own
  semaphore and pacer.
- **The global `httpx` client was shared across event loops the same way.** Each loop now gets its
  own client.

## The configuration

`ASYNC=1` changes the RL scripts in one block, the same in both arms:

| | sync | `ASYNC=1` |
| ---: | :--- | :--- |
| GPUs | 16, trainer and engines colocated | 8 trainer + 8 engines, one node each |
| trainer | PP=2 (DualPipeV on PithTrain) / EP=8, 8192 tokens per GPU | PP=2 / EP=4, 4096 tokens per GPU |
| engines | 4 x TP=4, `mem-fraction-static` 0.45 | 2 x TP=4, 0.8 |
| rollout | all 512 samples finish before training | fully-async worker, 64 groups (512 requests) in flight |
| weight sync | CUDA IPC | NCCL broadcast from rank 0 |
| old log-probs | training forward (ratio 1) | SGLang behavior log-probs |
| checkpoints, wandb | `qwen3-math-<backend>`, `parity-rl` | `qwen3-math-async-<backend>`, `parity-rl-async` |

`--sglang-server-concurrency 256` over two engines is 512 requests, one step worth of groups, and
the worker queues at most as many finished groups, so a sample is at most a few policies old;
`rollout/staleness/*` reports it per step.

The results below were measured on four nodes: 16 trainer GPUs at PP=2 / EP=8 and 16 engine GPUs as
4 x TP=4 with `--sglang-server-concurrency 128`. The script runs the two-node form above.

## Running and reproducing

The workspace is the one in [README.md](README.md#preparing-the-workspace). The PithTrain arm runs
in the CUDA 13 container on the `.venv` that `build_pithtrain.sh` builds. With pith-train 74e8974
that needs `quack-kernels==0.6.5` and `nvidia-cutlass-dsl` 4.8.1 over the SGLang pins (0.6.4 and
4.6.2); on any other quack version pith-train silently falls back from its SM90 BF16 expert kernels
to `F.grouped_mm`, and the script restores them after the SGLang install. pith-train 74e8974 ships no
`uv.lock`, so its `uv sync --locked` step needs one generated first. The Megatron arm runs in the
slime image with `straw-queue` on `EXTRA_PYTHONPATH`, since the image predates it.

From the root of this repository, 64 steps on each arm, checkpoints every 8 steps:

```bash
NUM_ROLLOUT=64 SAVE_INTERVAL=8 srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 \
    parity/slurm_launch.sh pithtrain rl                      # sync, 2 nodes
ASYNC=1 NUM_ROLLOUT=64 SAVE_INTERVAL=8 srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 \
    parity/slurm_launch.sh pithtrain rl                      # async, 2 nodes; or: megatron rl
```

Set `NUM_ROLLOUT` on every arm: the scripts default to 512 steps. A relaunch resumes from the last
checkpoint. `slurm_launch.sh` writes its done marker under `logging/`, which must exist.

Score the step-64 checkpoints on one node each:

```bash
python parity/dcp_to_hf.py <run>/torch-dcp/00000064 <hf out> <workspace>/checkpoints/qwen3-30b-a3b-base/hf-import
EVAL_HF_CHECKPOINT=<hf out> srun --jobid=<id> -N1 --ntasks-per-node=1 --gpus-per-node=8 -W 0 \
    parity/slurm_launch.sh pithtrain eval-aime
```

Compare the runs from their logs (pass every log of a resumed run, in order):

```bash
python parity/compare_rl_runs.py sync=<log>[,<log>...] async=<log>[,<log>...] async-megatron=<log>
```

The SFT pair and the RL replay test in [README.md](README.md) compare with
`compare_parity_runs.py --metric train/loss` and `--metric train/entropy_loss` respectively.

## Results in brief

Qwen3-30B-A3B-Base, 64 steps of 64 prompts x 8 samples, pith-train 74e8974, H200:

- **Learning.** Async PithTrain is within noise of sync on AIME 2024 at step 64 (64 samples per
  prompt; two async/sync pairs came out in opposite orders, pooled 0.170 against 0.168), and its
  training reward runs 1-1.5 s.e. below sync (0.356 against 0.368 over steps 32-63), the same on the
  Megatron async arm. Staleness averages 1.7 policies, `pg_clipfrac` about 0.001.
- **Throughput.** 21.2 s per step async against 59.7 s sync, 24.1 against 8.6 samples per second:
  2.8x per step and 1.4x per GPU on twice the GPUs. Training takes 4.0 s per step async (Megatron
  8.9 s); the async step is bound by the four engines, whose queue ran empty on most steps.
- **Parity.** On the SFT pair PithTrain and Megatron differ by no more than two PithTrain runs differ
  from each other; on the replay test entropy differs by 0.10-0.12%, as on the earlier pith-train,
  and the per-token log-prob gap to SGLang is unchanged by the new kernels.

## Credits

The split of `_send` into `_replicate_bucket` and the hand-off, and the idea of a NCCL subclass of
the IPC transport that broadcasts from rank 0, come from `origin/async/pithtrain-one-batch` by
Ruihang Lai, and were verified here on Qwen3-30B-A3B over four nodes.
