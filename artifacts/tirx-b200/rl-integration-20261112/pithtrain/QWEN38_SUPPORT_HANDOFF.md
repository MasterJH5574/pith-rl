# Dense Qwen3.8-27B support — 2026-11-12

Worktree: `/raid/user_data/ruihangl/pith-train-qwen38-support`  
Branch: `codex/qwen38-27b-support`, based on `origin/main` `543b1c9b` (v0.1.4).  
Original checkout and shared environments were not changed. Changes are uncommitted and unpublished.

## Status

Implemented and CPU-validated; **GPU execution, compiled GPU gradients, pipeline parity and real-checkpoint inference are still pending**. All local GPUs were occupied; the parent agent explicitly withheld GPU use. Do not switch the RL backend to this implementation until those gates pass. Megatron is the parent's first integration backend.

The checkpoint `/raid/catalyst/models/Qwen3.8-27B` declares `qwen3_5` / `qwen3_5_text`. Implementation names therefore use Qwen35. Its 851 text tensors (26,895,998,464 parameters) all match the new model's names and shapes, checked against actual safetensors headers without allocating the model weights. The 348 vision/MTP tensors have no text-training counterpart and are deliberately excluded.

## Changes

- `pithtrain/models/qwen35.py`: dense SwiGLU decoder and model, sharing the existing Qwen3.5 attention/DeltaNet, rotary and V-pipeline machinery. No experts/router are instantiated. Compiled stages remain full-graph.
- `modules/training.py`: dense dispatch and extraction of text configuration from Qwen3.5 multimodal configs, retaining existing FSDP machinery.
- `modules/hf_converters/qwen35.py`: HF text-tower import, DCP export, and streaming HF shard copy plans. Accepts standalone text or nested multimodal input, indexed shards or a single safetensors file. Export uses the public nested text-tower weight namespace, like the existing MoE converter; the conversion command does not generate a complete HF model/config/vision tower.
- `operators/gated_delta_rule.py`: dense 27B has **16 key / 48 value heads**, outside existing kernels' supported 32-value-head geometry. Materialize the three value heads per key, split into 32-head tiles, pad the tail, and concatenate outputs. Autograd sums the repeated key gradients. Kernel capability guards remain unchanged. This trades extra copies/work (64 computed value heads for 48 useful heads) for reuse of supported kernel shapes. CP on SM100 follows the existing per-tile CP path; CP on SM90 is not supported by this fallback's 32-key-head tiles. Neither has GPU validation yet.
- `models/qwen35_moe.py`: decoder-class override for shared model plumbing; two correctness findings from HF comparison: use HF/FLA's `x * rsqrt(sum(x*x) + 1e-6)` instead of `F.normalize` (the old epsilon is materially different for small vectors); avoid losing the last position for odd sequence lengths at CP=1. RoPE cache uses `training.PARAM_DTYPE` (still BF16 by default), permitting an FP32 CPU comparison without changing production precision.
- `kernels/arch.py` / `compile_options.py`: permit CPU-only metadata/model inspection without initializing CUDA; actual GPU kernels retain device/geometry checks.
- Full text config: `examples/pretrain_lm/qwen3.5-27b/config.json`. Tiny GPU pipeline fixture preserving the actual 16/48/128 DeltaNet geometry: `tests/configs/qwen35_dense/config.json`.

## Validation

Environment used read-only: `/raid/user_data/ruihangl/pith-train/.venv/bin/python` (Torch 2.10.0+cu130, Transformers 5.3.0). **This is older than latest main's declared Torch >=2.13 requirement; CPU success does not establish runtime compatibility.** CUDA was hidden for all CPU tests.

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' timeout 120 \
  /raid/user_data/ruihangl/pith-train/.venv/bin/python -m pytest \
  tests/test_qwen35.py tests/test_import_layers.py -q --disable-warnings
```

Tests cover full tiny hybrid model logits and every parameter gradient against HF using CPU reference implementations for GPU-only operators; exact full-size meta-model parameter names/shapes and V-stage partition; independent recurrence output/gradient equivalence for 48-head tiling at batch 1 and 2; checkpoint round trips for nested sharded and standalone single-file input; streaming copy-plan mapping; shared normalization equivalence against both HF dense and MoE families; odd/even/packed CP1 rotary positions; import/dependency layering.

Final result: **14 passed**, 5 warnings, 41.06 seconds; saved in `validation/cpu-tests.txt`. Shared normalization now explicitly matches both HF dense and MoE families, including gradients (within one FP32 rounding step). Existing even-length CP1 rotary values are unchanged; the additional odd-length and packed-position tests pass. Full GPU MoE regression remains pending. The pipeline test CLI imports successfully with CUDA hidden and lists both new configs. Ruff checks, formatting of new Python files, and `git diff --check` all pass.

## Next gates (coordinate GPU UUID with parent first)

Use a permanent, isolated environment matching latest PithTrain dependencies (Torch >=2.13, CUDA 13.2 and the pinned TIRx/FA4 libraries). Do not change an environment serving inference or pre-RL evaluation. Check `nvidia-smi` immediately before every GPU launch. Export the coordinated idle GPU UUID(s), not a stale numeric index.

1. Existing 32-head operator regression plus new 48-head forward/backward/compiled cases, at aligned/ragged lengths and batch 1/2:

   `timeout 120 python -m pytest tests/operators/test_gated_delta_rule_dense.py -q`

   To isolate the new path first: add `-k dense_qwen35_48_value_heads`. Underlying kernel guards are intentionally still false for raw 48-head input. The operator must tile before calling them.

2. Tiny BF16 pipeline reference-vs-compiled parity, forward-only, backward and canonical weight export. Use the existing test harness directly, since its shell launcher hardcodes eight GPUs:

   `timeout 120 torchrun --standalone --nproc-per-node=1 tests/test_dualpipev.py --pp-size 1 --ep-size 1 --model tests/configs/qwen35_dense/config.json`

3. Packed sequences (`PACKED_SEQLEN=1`) on the same one-GPU case; then two-GPU PP=2 and DP/FSDP cases. CP=2/SM100 needs a specific correctness check before relying on that path; packed+CP remains unsupported in the shared Qwen3.5 model.

4. Regression of the existing MoE hybrid model, especially gated-delta packed isolation (`tests/test_gated_deltanet_packed.py`) and its one-GPU pipeline fixture. The normalization fix affects both families; it is intentional and matches HF but must not bypass pipeline regression.

5. Real 27B checkpoint streaming load, selected HF/PithTrain logits/log-probability comparison, and a bounded training backward/optimizer smoke. This is needed before switching from Megatron. CPU metadata matching is not a substitute for loading the weights and exercising the real kernels.

No GPU, inference, backward, optimizer or distributed parity result is claimed yet. FP8 and broader multi-GPU performance are also unverified.
