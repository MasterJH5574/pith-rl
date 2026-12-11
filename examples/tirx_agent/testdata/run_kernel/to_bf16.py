import tirx_kernels.tirx_lite as txl


@txl.kernel()
def to_bf16(X: txl.Tensor((4, 16), "float32"), Y: txl.Tensor((4, 16), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    t = txl.thread_id()
    r = t // 8
    c = (t % 8) * 2
    lo = txl.local_scalar("float32")
    hi = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(lo, X.ptr_to([r, c]))
    txl.ptx.ld.global_.f32(hi, X.ptr_to([r, c + 1]))
    packed = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(packed, hi, lo)
    txl.ptx.st.global_.b32(Y.ptr_to([r, c]), packed)
