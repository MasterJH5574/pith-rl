import tirx_kernels.tirx_lite as txl


# Each lane writes its lane id into the four elements a candidate ownership map gives it.
@txl.kernel()
def fragment(Y: txl.Tensor((16, 8), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    lane = txl.cast(txl.thread_id(), "int32")
    row = lane // 4
    col = (lane % 4) * 2
    for dr in (0, 8):
        for dc in (0, 1):
            txl.ptx.st.global_.s32(Y.ptr_to([row + dr, col + dc]), lane)
