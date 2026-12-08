# `T.fma` / `txl.fma` CUDA codegen failure (tvm-tirx)

Repro (no GPU needed; CUDA source generation only):

    python repro_fma.py        # native TIRx, tvm-tirx 0.1.0, 3b42a814 and main e416cb7
    python repro_fma_txl.py    # the same through tirx-lite (tirx-kernels 0.1.3 + tvm-tirx 0.1.0)

Unpatched, both fail in `codegen.Build` with
`RuntimeError: Unresolved call ir.Op(... name="prim.fma" ...)  Error in codegen: cuda`.

Root cause: tvm-tirx, not tirx-kernels. `txl.fma` is plain forwarding to `T.fma` (`prim.fma`).
The CUDA source backend has no `cuda.FLowerIntrinsic` (or default rule) for `prim.fma`
(`src/backend/cuda/codegen/intrin_rule_cuda.cc`; only llvm/nvptx/rocm/hexagon/webgpu register
one), and `CodeGenC` cannot print an unlowered `prim.fma` call.

Fix (`0001-cuda-fma.patch`, against apache/tvm-tirx 3b42a814; applies unchanged to main e416cb7):
`CodeGenCUDA::Dispatch_` prints `fmaf` / `fma` / `__hfma` for scalar f32 / f64 / f16 and bf16.
It deliberately does not register a `cuda.FLowerIntrinsic`: `LowerIntrin` picks up any target
fma rule and then rewrites every floating `a * b + c` into a forced fma, which would change
rounding for all CUDA kernels. Adds `tests/python/backend/cuda/codegen/test_fma.py` (the four
dtypes, and a check that `a * b + c` is not turned into `fmaf`).

Verified by building patched 3b42a814 from source in the v11 image on a cpuonly node:
test_fma.py 5 passed; test_fastmath.py non-GPU cases 2 passed.
Where it should land: apache/tvm-tirx (upstream PR only on the user's say-so).
