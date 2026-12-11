import tirx_kernels.tirx_lite as txl


@txl.kernel()
def reverse_nosync(X: txl.Tensor((64,), "float32"), Y: txl.Tensor((64,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64))
    t = txl.thread_id()
    smem = txl.smem_pool()
    buf = smem.alloc([64], "float32")
    v = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    txl.ptx.st.shared.f32(buf.ptr_to([t]), v)
    w = txl.local_scalar("float32")
    txl.ptx.ld.shared.f32(w, buf.ptr_to([63 - t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), w)
