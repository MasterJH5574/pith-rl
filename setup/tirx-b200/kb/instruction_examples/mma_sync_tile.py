"""One mma.sync tile: a single warp computes C = A @ B.T, A [16, 16] and B [8, 16] BF16, C [16, 8] FP32.

mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 takes its operands from registers. With
g = lane // 4 and t = lane % 4, each 32-bit A or B register holds two BF16 values of one row,
columns 2t and 2t + 1 (the lower column in the low 16 bits), and each lane holds:
  a0 = A[g, 2t:2t+2]    a1 = A[g+8, 2t:2t+2]    a2 = A[g, 2t+8:2t+10]    a3 = A[g+8, 2t+8:2t+10]
  b0 = B[g, 2t:2t+2]    b1 = B[g, 2t+8:2t+10]   (B is stored N x K, so row n of B is column n of B.T)
  c0 = C[g, 2t]    c1 = C[g, 2t+1]    c2 = C[g+8, 2t]    c3 = C[g+8, 2t+1]
The accumulators start at zero and the four FP32 results are stored as they are.
"""
import tirx_kernels.tirx_lite as txl

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"


@txl.kernel()
def mma_tile(A: txl.Tensor((16, 16), "bfloat16"), B: txl.Tensor((8, 16), "bfloat16"),
             C: txl.Tensor((16, 8), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    lane = txl.lane_id()
    g = lane // 4
    t = lane % 4
    a = txl.alloc_local((4,), "uint32")
    b = txl.alloc_local((2,), "uint32")
    c = txl.alloc_local((4,), "float32")
    txl.ptx.ld.global_.b32(a[0], A.ptr_to([g, 2 * t]))
    txl.ptx.ld.global_.b32(a[1], A.ptr_to([g + 8, 2 * t]))
    txl.ptx.ld.global_.b32(a[2], A.ptr_to([g, 2 * t + 8]))
    txl.ptx.ld.global_.b32(a[3], A.ptr_to([g + 8, 2 * t + 8]))
    txl.ptx.ld.global_.b32(b[0], B.ptr_to([g, 2 * t]))
    txl.ptx.ld.global_.b32(b[1], B.ptr_to([g, 2 * t + 8]))
    for i in range(4):
        txl.ptx.mov.b32(c[i], txl.float32(0.0))
    txl.ptx[MMA](c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3])
    txl.ptx.st.global_.f32(C.ptr_to([g, 2 * t]), c[0])
    txl.ptx.st.global_.f32(C.ptr_to([g, 2 * t + 1]), c[1])
    txl.ptx.st.global_.f32(C.ptr_to([g + 8, 2 * t]), c[2])
    txl.ptx.st.global_.f32(C.ptr_to([g + 8, 2 * t + 1]), c[3])
