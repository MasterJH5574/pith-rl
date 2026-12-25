from tvm_tirx.script import tirx as T
@T.function
def gemm(A: T.Tensor((128,128), "bfloat16"), B: T.Tensor((128,128), "bfloat16"), C: T.Tensor((128,128), "bfloat16")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    t = T.cuda.thread_idx("x")
    s = T.alloc_shared((64,), "bfloat16")
    for j in T.vectorized(2):
        s[t*2+j] = A[(t*2+j)//8,(t*2+j)%8]
    for j in T.serial(2):
        C[(t*2+j)//8,(t*2+j)%8] = s[((t+16)%32)*2+j]
