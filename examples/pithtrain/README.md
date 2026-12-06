# PithTrain backend

Train Qwen3-30B-A3B-Base with [PithTrain](https://github.com/mlc-ai/pith-train) as the training backend,
on two nodes of eight H200 GPUs under SLURM.

| | |
| :--- | :--- |
| `run-qwen3-30B-A3B-rl.sh` | GRPO on dapo-math-17k, evaluated on AIME 2024; `ASYNC=1` for asynchronous RL |
| `rl_qwen3_30b_a3b.py` | the PithTrain config of the RL run: mesh, optimizer, sequence length |
| `slurm_launch.sh` | forms the ray cluster across the nodes of a SLURM step and runs the example |
| `dcp_to_hf.py` | converts a trained PithTrain checkpoint into a HuggingFace checkpoint |

The PithTrain backend is selected with `--train-backend pithtrain`, and `--pithtrain-config` names a
`PithTrainActorCfg` by dotted path, for example `examples.pithtrain.rl_qwen3_30b_a3b.cfg`. Parallelism,
optimizer and learning-rate schedule live in that config object; batch sizes, step counts and
checkpoint locations come from the usual slime flags.

## 1. Build the environment

Clone PithTrain (this release is tested with commit `74e8974`), then build one virtual environment
holding PithTrain, SGLang and slime. Run it on a compute node inside a CUDA 13 container:

```bash
git clone https://github.com/mlc-ai/pith-train.git ~/pith-train
git -C ~/pith-train checkout 74e8974
PITHTRAIN_DIR=~/pith-train bash build_pithtrain.sh
source .venv/bin/activate
```

## 2. Prepare the workspace

The scripts read data and checkpoints from `$WORKSPACE`:

```
$WORKSPACE/
├── checkpoints/qwen3-30b-a3b-base/
│   ├── hf-import/              # HuggingFace weights
│   └── torch-dcp/00000000/     # the same weights as a PithTrain checkpoint
└── datasets/
    ├── dapo-math-17k.jsonl
    └── aime-2024.jsonl
```

- **Checkpoint**: PithTrain's [convert_checkpoint](https://github.com/mlc-ai/pith-train/tree/74e8974/examples/convert_checkpoint)
  example downloads Qwen3-30B-A3B-Base and writes both directories under the PithTrain checkout's
  `workspace/checkpoints/`. Run it there, then move or link the result into `$WORKSPACE/checkpoints/`:
  ```bash
  (cd ~/pith-train && bash examples/convert_checkpoint/launch.sh qwen3-30b-a3b-base)
  ln -s ~/pith-train/workspace/checkpoints/qwen3-30b-a3b-base $WORKSPACE/checkpoints/
  ```
- **Data**:
  ```bash
  hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir $WORKSPACE/datasets
  hf download --repo-type dataset zhuzilin/aime-2024 --local-dir $WORKSPACE/datasets
  ```

## 3. Run

From the repository root, inside a SLURM allocation of two nodes:

```bash
export WORKSPACE=/path/to/workspace
srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 examples/pithtrain/slurm_launch.sh
```

- `ASYNC=1` runs asynchronous RL: the trainer on one node, two SGLang engines on the other, generating
  while the trainer steps.
- `TRAIN_NODES=1` trains on one node (PP=2, EP=4) colocated with the engines; launch it with `-N1`.

Runs are resumable: relaunching the same command continues from the newest checkpoint under `--load`.
To serve or evaluate a trained step, convert it with
`python examples/pithtrain/dcp_to_hf.py <torch-dcp/step dir> <out dir> <hf-import dir>`.
