"""Operator-only reference kernel for shape m16_n4096_k14336 of gemv_decode (Llama 3.1 8B: the MLP down
projection, intermediate 14336 to hidden 4096, at decode batch 16); never exposed to rollout
workspaces. rl/controls/gemv_decode.py with this shape's constants; its docstring follows.

Operator-only reference kernel for gemv_decode; never exposed to rollout workspaces.

Written for this task (the row has no tirx_kernels port), with the fragment layout and mma.sync call of
rl/controls/gdn_prefill.py: C^T = B A^T on BF16 mma.sync.m16n8k16 with FP32 accumulators. A CTA owns
GROUPS blocks of 16 rows of B and splits K over SLICES warps per block, so 512 threads read B at once.
A lane loads 16 bytes (8 K values) of two rows of B and of two rows of A per 32 K values, straight from
global memory into registers: the sum over k may take K in any order, so the lanes of one quarter of a
warp share a run of 8 consecutive K values in both operands, which serves two MMAs without a shuffle or a
shared-memory copy. Each trip issues UNROLL such steps' loads before their MMAs. The slices' partial
sums meet in shared memory after one barrier, and each output is stored once.
"""
import tirx_kernels.tirx_lite as txl

M = 16
N = 4096
K = 14336
GROUPS = 2
SLICES = 8
UNROLL = 4
STEP = 32
WARPS = GROUPS * SLICES
ROWS_PER_CTA = GROUPS * 16
SLICE_K = K // SLICES
TRIPS = SLICE_K // (UNROLL * STEP)
OUTS = 8 // SLICES
MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"


def load16(words, base, pointer):
    txl.ptx.ld.global_.v4.b32(words[base], words[base + 1], words[base + 2], words[base + 3], pointer)


@txl.kernel()
def gemv_decode(A: txl.Tensor((M, K), "bfloat16"), B: txl.Tensor((N, K), "bfloat16"),
                C: txl.Tensor((M, N), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=N // ROWS_PER_CTA, block=WARPS * 32))
    tid = txl.thread_id()
    warp = tid // 32
    lane = tid % 32
    group = warp // SLICES
    part = warp % SLICES
    g = lane // 4
    t4 = lane % 4
    n0 = txl.cta_id() * ROWS_PER_CTA + group * 16
    smem = txl.smem_pool()
    partial = smem.alloc((SLICES, GROUPS, 32, 8), "float32", align=16)
    smem.commit()

    b_words = txl.alloc_local([UNROLL * 8], "uint32")
    a_words = txl.alloc_local([UNROLL * 8], "uint32")
    # acc[4 t + 2 half + j]: row g + 8 half of the block's 16 rows of B, row 8 t + 2 t4 + j of A.
    acc = txl.alloc_local([8], "float32")
    for e in range(8):
        txl.assign(acc[e], txl.float32(0.0))
    with txl.serial(TRIPS) as trip:
        for u in range(UNROLL):
            k = part * SLICE_K + (trip * UNROLL + u) * STEP + t4 * 8
            for half in range(2):
                load16(b_words, u * 8 + half * 4, B.ptr_to([n0 + g + half * 8, k]))
                load16(a_words, u * 8 + half * 4, A.ptr_to([g + half * 8, k]))
        for u in range(UNROLL):
            for w in (0, 2):
                b = u * 8 + w
                for t in range(2):
                    a = b + t * 4
                    d = [acc[t * 4 + e] for e in range(4)]
                    txl.ptx[MMA](*d, b_words[b], b_words[b + 4], b_words[b + 1], b_words[b + 5],
                                 a_words[a], a_words[a + 1], *d)

    for t in range(2):
        txl.ptx.st.shared.v4.f32(partial.ptr_to([part, group, lane, t * 4]), *[acc[t * 4 + e] for e in range(4)])
    txl.ptx.bar.sync(txl.uint32(0))
    # The warps of a block share its 8 outputs per lane.
    total = txl.local_scalar("float32")
    value = txl.local_scalar("float32")
    half_word = txl.local_scalar("uint16")
    for i in range(OUTS):
        e = part * OUTS + i
        txl.ptx.ld.shared.f32(total, partial.ptr_to([0, group, lane, e]))
        for p in range(1, SLICES - 1):
            txl.ptx.ld.shared.f32(value, partial.ptr_to([p, group, lane, e]))
            txl.ptx.add.f32(total, total, value)
        txl.ptx.cvt.rn.bf16.f32(half_word, total)
        txl.ptx.st.global_.b16(C.ptr_to([(e // 4) * 8 + t4 * 2 + e % 2, n0 + g + ((e % 4) // 2) * 8]), half_word)
