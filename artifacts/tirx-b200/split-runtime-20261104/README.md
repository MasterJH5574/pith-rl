# Split TIRx migration — November 4, 2026

A trusted 128³ BF16 GEMM written against the split API compiled locally. Kcoral compiled the same kernel source for sm_100a and ran it on the dedicated B200 in an isolated unprivileged worker. All 16,384 outputs matched CPU FP32 accumulation rounded to BF16 on one asymmetric, seeded integer-valued input pair. This is a compiler/launch smoke test, not the nine-case rollout oracle, a throughput comparison, or a reward. [Source](gemm_smoke.py) · [GPU response and device identity](gpu-smoke.json).

## Installations on permanent disk

- Fresh Apache [tvm-tirx](https://github.com/apache/tvm-tirx) clone at `/raid/user_data/ruihangl/tvm-tirx`, revision `df86f9879`. Its wheel and installation are in `split-20261104/tirx-wheel` and `head-env` under the runtime root below.
- The active judge uses the immediately preceding TIRx revision `00163899f872f413a0fd6678755fb4147f7b7372`. A separate worktree and CUDA 13.2 source build match that revision. Use `/raid/user_data/ruihangl/pith-rl-runtime/split-20261104/tirx-env/bin/python` for future standalone TIRx integration. The compiler wheel is in `judge-wheel/`. [Judge packages](judge-packages.json).
- Full Apache TVM at `/raid/user_data/ruihangl/tvm` was fast-forwarded from `f20fa692d5` to `cbb1e12fe0` on the upstream main line. Its own Python dependency pins standalone TIRx 0.1.0a4. Use the independent `tvm-env/bin/python` under the runtime root for full TVM. Its native build directory is `tvm-build/` and its wheel directory is `tvm-release/`. Existing untracked files and the older build directory were retained.
- Runtime root for these builds and logs: `/raid/user_data/ruihangl/pith-rl-runtime/split-20261104`. [Build identities and checksums](builds.json) · [local TIRx compilation](local-compile.json) · [full TVM Relax compile and execution](tvm-smoke.log).

In a new shell, source `/raid/user_data/ruihangl/pith-rl-runtime/split-20261104/activate-tirx.sh` for standalone TIRx, or `activate-tvm.sh` from the same directory for full TVM. These clear inherited legacy Python paths which otherwise select the old build.

## Native safety checker

Tested [TIRx-harness PR #38](https://github.com/mlc-ai/TIRx-harness/pull/38) at `6eae728845fe1e17777cad48c8cf7d074eee3ec1`. Built its original native checker in its pinned alpha environment. Ran the same two upstream tests in separate processes. One test expects a cross-lane memory race; the other expects a clean verdict after warp synchronization.

| Runtime | Result |
|---|---|
| PR's pinned `apache-tvm-tirx==0.1.0a5` | Both tests passed. [Original output](checker-alpha.log) |
| Judge-matched `0.1.0b0`, same native checker | Both errored during layout analysis before producing the expected verdicts. The installed `LayoutApplyWithShape` expects four arguments; the call supplies three. [Original output](checker-beta.log) |

A separate compile-time probe used the Rust bindings from the judge's exact commit and its FFI submodule. The PR frontend also needs source changes to build against these bindings. Missing structural-visitor imports and the removed `as_node` accessor recur in the errors. Full log: `/raid/user_data/ruihangl/pith-rl-runtime/split-20261104/logs/frontend-judge-check.log`. The pristine PR checkout is `alpha-harness/`. The modified source experiment is isolated in `tirx-harness/`.

The legacy application also needs migration. Its reference kernel uses `@T.prim_func`, and an archived attention kernel passes launch settings to the old `@txl.kernel` decorator. Alias-only trials failed on those interfaces. After a beta-compatible checker exists, port the maintained task exports, reference, model-facing guide, sandbox and tool entry points to the split API. Exercise the actual rollout evaluator with positive GEMM and attention controls and a deliberately racy control, then resume the pending studies. No historical rollout sweep is required. No new rollout or training was launched in this migration test.

[Main handoff and experiment queue](../HANDOFF.md)
