# API version and CPU checker notes

The CPU checks model these float32 scalar math intrinsics: `txl.exp`, `txl.exp2`, `txl.log`, `txl.log2`,
`txl.log1p`, `txl.sqrt`, `txl.rsqrt`, `txl.tanh`, `txl.pow`, `txl.erf`, `txl.sigmoid`, `txl.fabs`,
`txl.max`, `txl.min`, `txl.Select` and `txl.if_then_else`, and the PTX math instructions (`ex2`, `lg2`,
`rcp`, `sqrt`, `rsqrt`, `tanh`, `div`, `fma`). Unsupported CPU analysis does not establish a numerical
failure. Full reports remain on disk. Use the installed rc0 APIs. Export `@T.function` with `T.Tensor`
parameters, then declare launch geometry with `T.device_entry(launch=T.cuda.LaunchConfig(...))`. For
TIRx-lite use `@txl.kernel()` with `txl.Tensor` parameters and an explicit `txl.device_entry` inside the
body. The former `@T.prim_func`, `T.Buffer`, `txl.gptr` and launch arguments on `@txl.kernel` are
removed in this version. Use documented `T.cuda.cta_sync()` / PTX barriers for synchronization.

The native rc0 checker does not support vectorized For nodes yet. Our adapter scalarizes only simple,
independent stores into ordinary contiguous tensors. It rejects opaque calls, unproved aliases and
read/write overlap. Large literal loops are refolded only when fully expanding the result reproduces the
original IR. GPU compilation always uses your original function. evaluate runs synccheck and racecheck.
If one is unsupported or does not finish there, the GPU tests still run, but a kernel that passes them
is not scored. Compilation alone cannot establish safety. Review-level findings do not block evaluate by
themselves; a finding that proves a defect does. GPU alignment faults return feedback. Other
infrastructure errors remain distinct from an incorrect kernel. Check generated instruction widths and
pointer alignment.

A synccheck or racecheck result has a `status` (`passed` or `failed`) and the checker's own
`report.verdict`: `clean`, `review`, `error` or `incomplete`. `review` findings are possible defects
that the checker does not count as proof, such as a read of bytes nothing wrote before it
(`uninitialized_read`): by themselves they fail neither the check nor evaluate, whose GPU tests decide.
Each one still names an access to inspect: fix it, or confirm that the access is intended (for example
padding that is read and then discarded). `incomplete` means the analysis did not finish; it is not
`clean`.
