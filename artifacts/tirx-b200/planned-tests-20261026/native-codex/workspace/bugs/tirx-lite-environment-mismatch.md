# Installed TIRx-lite expects newer TVM IR types

Candidate v002 fails to trace at `txl.local_scalar(..., init=...)` because
TIRx-lite's `assign` tests `tvm.ir.TensorLoad`, absent from local TVM 0.26.dev0.
Actual: `AttributeError: module 'tvm.ir' has no attribute 'TensorLoad'`.
Expected: the documented local scalar API traces successfully.

Executed reproduction:

```sh
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python -c 'import runpy; runpy.run_path("candidates/v002/kernel.py")'
```

See `../logs/v002-trace.log` for the full traceback. Candidate v002 is preserved
unchanged. No installed packages were patched. Candidate v003 uses direct
TIRx syntax and compiles successfully through the native TIRx pipeline in the
remote TVM 0.27.0 environment. The initial `import tirx` probe also failed;
the installed compiler is exposed as `tvm.tirx`.
