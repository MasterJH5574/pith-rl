# API version and CPU checker notes

The CPU checks model these float32 scalar math intrinsics: `txl.exp`, `txl.exp2`, `txl.log`, `txl.log2`,
`txl.log1p`, `txl.sqrt`, `txl.rsqrt`, `txl.tanh`, `txl.pow`, `txl.erf`, `txl.sigmoid`, `txl.fabs`,
`txl.max`, `txl.min`, `txl.Select` and `txl.if_then_else`, and the PTX math instructions (`ex2`, `lg2`,
`rcp`, `sqrt`, `rsqrt`, `tanh`, `div`, `fma`). Unsupported CPU analysis does not establish a numerical
failure. Reports are saved on disk, with long lists and texts cut. Use the installed rc0 APIs. Export
`@txl.kernel()` with `txl.Tensor` parameters and an explicit `txl.device_entry` inside the body. The former
`@T.prim_func`, `T.Buffer`, `txl.gptr` and launch arguments on `@txl.kernel` are removed in this version.
Use documented `T.cuda.cta_sync()` / PTX barriers for synchronization.

The native rc0 checker does not support vectorized For nodes yet. Our adapter scalarizes only simple,
independent stores into ordinary contiguous tensors. It rejects opaque calls, unproved aliases and
read/write overlap. Large literal loops are refolded only when fully expanding the result reproduces the
original IR. GPU compilation always uses your original function. evaluate runs synccheck and racecheck. If
one is unsupported or does not finish there, the GPU tests still run, but a kernel that passes them is not
scored. Compilation alone cannot establish safety. Review-level findings do not block evaluate by
themselves; a finding that proves a defect does. GPU alignment faults return feedback. Other infrastructure
errors remain distinct from an incorrect kernel. An alignment fault is an access whose address is not a
multiple of its width.

A synccheck or racecheck result has a `status` (`passed`, `failed`, `no verdict`, or `unfinished` for a
check that was stopped) and the checker's own `report.verdict`: `clean`, `review`, `error` or `incomplete`,
or null for a check that was stopped. `review` findings are possible defects that the checker does not
count as proof, such as a read of bytes nothing wrote before it (`uninitialized_read`): by themselves they
fail neither the check nor evaluate, whose GPU tests decide. Such an access can be intended, for example
padding that is read and then discarded. `incomplete` means the check reached no verdict; it is not
`clean`.
