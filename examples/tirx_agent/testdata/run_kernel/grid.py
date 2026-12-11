import tirx_kernels.tirx_lite as txl


@txl.kernel()
def grid(Y: txl.Tensor((4, 32), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=4, block=32))
    b = txl.cta_id()
    t = txl.thread_id()
    v = txl.cast(b * 100 + t, "float32")
    txl.ptx.st.global_.f32(Y.ptr_to([b, t]), v)
