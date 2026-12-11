import tirx_kernels.tirx_lite as txl


# Never terminates while X[0] == 0: each thread re-reads X[0] with a volatile load. Operator test
# input for the runner's time limit and GPU check; not a sample to show the model.
@txl.kernel()
def hang(X: txl.Tensor((1,), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    v = txl.local_scalar("int32")
    txl.ptx.ld.volatile.global_.s32(v, X.ptr_to([0]))
    with txl.while_(v == 0):
        txl.ptx.ld.volatile.global_.s32(v, X.ptr_to([0]))
