# Local Synccheck and Racecheck abort before returning a verdict

Both public `tirx_harness.synccheck` and `tirx_harness.racecheck` abort with
exit status 134 (SIGABRT) in this supplied Python environment. This happens
on candidate v003 and also on the self-contained 32-element copy reproducer.
Expected: a clean report for the race-free copy, or a recoverable error.
Actual: a non-unwinding Rust panic:

```
thread '<unnamed>' panicked at thirdparty/tvm-rust-ext/src/analysis.rs:140:9:
global function `sym.Analyzer` is not registered
panic in a function that cannot unwind
thread caused non-unwinding panic. aborting.
```

Reproduce from the workspace (both commands were executed):

```sh
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python bugs/reproduce_checker_abort.py synccheck
CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python bugs/reproduce_checker_abort.py racecheck
```

Full outputs: `synccheck-reproduction.log`, `racecheck-reproduction.log` beside
this report. Original candidate outputs: `../logs/v003-synccheck.log` and
`../logs/v003-racecheck.log`. Package versions: `../logs/environment.json`.
Neither checker produced a verdict. These failures are not clean results.

A recovery attempt through the native kcoral client also failed: the remote
Python environment has no `tirx_harness` module. Reproduce with
`CUDA_VISIBLE_DEVICES='' /tmp/ruihangl-b200/harness-env/bin/python remote_checks.py`.
Its captured tracebacks are in `../artifacts/v003/remote_checks.json`.

Independent validation succeeded: native compilation and execution on a
remote NVIDIA B200, exact numerical agreement on 13 input cases, preservation
of both inputs, output poisoning and guard checks, a same-case rerun, and
Compute Sanitizer memcheck with `ERROR SUMMARY: 0 errors`.
