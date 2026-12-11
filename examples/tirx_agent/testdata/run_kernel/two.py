import tirx_kernels.tirx_lite as txl


@txl.kernel()
def first(Y: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    txl.ptx.st.global_.f32(Y.ptr_to([txl.thread_id()]), txl.float32(1.0))


@txl.kernel()
def second(Y: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    txl.ptx.st.global_.f32(Y.ptr_to([txl.thread_id()]), txl.float32(2.0))
