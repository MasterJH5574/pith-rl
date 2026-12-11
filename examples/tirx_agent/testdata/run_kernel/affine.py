import tirx_kernels.tirx_lite as txl


@txl.kernel()
def affine(X: txl.Tensor((8, 8), "float32"), Y: txl.Tensor((8, 8), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64))
    t = txl.thread_id()
    v = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(v, X.ptr_to([t // 8, t % 8]))
    w = txl.local_scalar("float32")
    txl.ptx.mul.f32(w, v, txl.float32(2.0))
    z = txl.local_scalar("float32")
    txl.ptx.add.f32(z, w, txl.float32(1.0))
    txl.ptx.st.global_.f32(Y.ptr_to([t // 8, t % 8]), z)
