"""ldmatrix: one warp loads four 8x8 BF16 matrices from shared memory into registers.

M [16, 16] is first copied to shared memory (16 bytes per lane). ldmatrix.sync.aligned.m8n8.x4
.shared.b16 then reads four 8x8 matrices: lane l supplies the address of row l % 8 of matrix
l // 8. Here matrix i is the block at rows 8 (i % 2) .. +7, columns 8 (i // 2) .. +7. Every lane
receives one 32-bit register per matrix: register i of lane l holds row l // 4, columns
2 (l % 4) and 2 (l % 4) + 1 of matrix i, the lower column in the low 16 bits. OUT[l, i] is that
register, so OUT shows which lane holds which elements; with M[r, c] = 16 r + c every BF16 half
of OUT names its own row and column.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 16


@txl.kernel()
def ldmatrix_x4(M: txl.Tensor((ROWS, 16), "bfloat16"), OUT: txl.Tensor((32, 4), "uint32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    lane = txl.lane_id()
    tile = txl.smem_pool().alloc([ROWS, 16], "bfloat16", align=128)
    v = txl.alloc_local((4,), "uint32")
    # Stage M: lane l copies row l // 2, columns 8 (l % 2) .. +7.
    txl.ptx.ld.global_.v4.b32(v[0], v[1], v[2], v[3], M.ptr_to([lane // 2, 8 * (lane % 2)]))
    txl.ptx.st.shared.v4.b32(tile.ptr_to([lane // 2, 8 * (lane % 2)]), v[0], v[1], v[2], v[3])
    txl.cuda.cta_sync()
    matrix = lane // 8
    row = 8 * (matrix % 2) + lane % 8
    r = txl.alloc_local((4,), "uint32")
    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(r[0], r[1], r[2], r[3],
                                                     tile.ptr_to([row, 8 * (matrix // 2)]))
    txl.ptx.st.global_.v4.b32(OUT.ptr_to([lane, 0]), r[0], r[1], r[2], r[3])
