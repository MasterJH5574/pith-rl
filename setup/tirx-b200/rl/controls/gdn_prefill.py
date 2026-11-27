"""Operator-only reference kernel for gdn_prefill; never exposed to rollout workspaces.

The chunked gated delta rule of the public ports in tirx_kernels 0.1.3,
  tirx_kernels/ported/flashinfer/gdn_prefill/gdn_prefill_sm100.py (FlashInfer's Blackwell kernel)
  and tirx_kernels/ported/cudnn/linear_attention/gdn_prefill_f16.py (cuDNN's, BF16 I/O, gates
  from A_log and dt_bias, sigmoid beta, FP32 state),
written as a small single-kernel version for the task contract (the ports are warp-specialized
tcgen05/TMEM pipelines over a host prologue, per-sequence TensorMaps and work tables in global
workspace, which the contract's single writable buffer and 100 KB source limit do not allow).
It keeps their algorithm and precision: 64-token chunks, log2 gate prefix sums, the UT transform
(I + A)^-1 of the strictly lower beta-and-decay-weighted K K^T, W and U from it, V_new = U - W S,
the output scale (Gamma Q S + (Q K^T * decay) V_new) and the state update
S <- Gamma_C S + (K * decay to the chunk end)^T V_new, every matrix product on BF16 operands with
FP32 accumulation (mma.sync m16n8k16 instead of tcgen05.mma) and the state itself in FP32.
One CTA of 128 threads per (sequence, head) walks the sequence's chunks; the state lives in the
four warps' mma accumulators (warp w owns state rows v = 32w .. 32w+31) and a BF16 copy in shared
memory serves as the B operand of W S and Q S. The inverse is a forward substitution in FP32
shared memory (the ports invert 8x8 blocks with mma.sync), rounded to BF16 for W and U.
Contract: Q, K, V [4096,16,128], A, B [4096,16], A_LOG, DT_BIAS [16], CU_SEQLENS [4], S0
[3,16,128,128], OUT bytes: BF16 outputs [4096,16,128], then FP32 final states [3,16,128,128].
"""
import tirx_kernels.tirx_lite as txl

NS = 3
TT = 4096
HEADS = 16
DIM = 128
CHUNK = 64
THREADS = 128
OUTPUT_BYTES = 16777216
OUT_BYTES = 19922944
SCALE = 0.08838834764831845
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
# Shared-memory byte offsets (BF16 unless noted):
OFF_Q = 0            # Q chunk [64][128]
OFF_K = 16384        # K chunk [64][128]
OFF_KBT = 32768      # (beta Gamma K)^T [128][64]
OFF_VBT = 49152      # (beta V)^T [128][64]
OFF_KDT = 65536      # (exp2(G_last - G) K)^T [128][64]
OFF_H = 81920        # state copy h[v][k] [128][128]
OFF_A32 = 114688     # A [64][64] FP32
OFF_T32 = 131072     # (I + A)^-1 [64][64] FP32
OFF_TB = 147456      # (I + A)^-1 [64][64]
OFF_P = 155648       # Q K^T * decay, lower [64][64]
OFF_W = 163840       # W [64][128]
OFF_U = 180224       # U [64][128] FP32
OFF_VNT = 212992     # V_new^T [128][64]
OFF_LG = 229376      # log2 g [64] FP32
OFF_G = 229632       # prefix sums of log2 g [64] FP32
OFF_EG = 229888      # exp2(G) [64] FP32
OFF_BETA = 230144    # beta [64] FP32
ARENA = 230400


def lds_u32(shared, offset):
    word = txl.local_scalar("uint32")
    txl.ptx.ld.shared.b32(word, shared.ptr_to([offset]))
    return word


def lds_f32(shared, offset):
    return txl.reinterpret(lds_u32(shared, offset), ty="float32")


def sts_f32(shared, offset, value):
    txl.ptx.st.shared.b32(shared.ptr_to([offset]), txl.reinterpret(value, ty="uint32"))


def pack_bf16(lo, hi):
    packed = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(packed, hi, lo)
    return packed


def bf16_bits(value):
    return txl.cast(txl.bitwise_and(pack_bf16(value, value), txl.uint32(0xFFFF)), "uint16")


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def widen(bits):
    return txl.reinterpret(txl.shift_left(txl.cast(bits, "uint32"), txl.uint32(16)), ty="float32")


def exp2(value):
    result = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(result, value)
    return result


def zero_acc(acc, count):
    for e in range(count):
        txl.ptx.mov.b32(acc[e], txl.float32(0.0))


def mma_k(shared, acc, base, a_off, a_stride, r0, b_off, b_stride, n0, k0, ksteps, g, t4):
    """acc[base:base+4] += A[r0:r0+16, k0:k0+16 ksteps] B[k0.., n0:n0+8]: A row-major at a_off
    (row stride a_stride bytes), B stored n-major (B^T row-major) at b_off."""
    for ks in range(ksteps):
        col = (k0 + ks * 16 + t4 * 2) * 2
        a0 = lds_u32(shared, a_off + (r0 + g) * a_stride + col)
        a1 = lds_u32(shared, a_off + (r0 + g + 8) * a_stride + col)
        a2 = lds_u32(shared, a_off + (r0 + g) * a_stride + col + 16)
        a3 = lds_u32(shared, a_off + (r0 + g + 8) * a_stride + col + 16)
        b0 = lds_u32(shared, b_off + (n0 + g) * b_stride + col)
        b1 = lds_u32(shared, b_off + (n0 + g) * b_stride + col + 16)
        txl.ptx[MMA](acc[base], acc[base + 1], acc[base + 2], acc[base + 3], a0, a1, a2, a3, b0, b1,
                     acc[base], acc[base + 1], acc[base + 2], acc[base + 3])


@txl.kernel()
def gdn_prefill(Q: txl.Tensor((TT, HEADS, DIM), "bfloat16"), K: txl.Tensor((TT, HEADS, DIM), "bfloat16"),
                V: txl.Tensor((TT, HEADS, DIM), "bfloat16"), A: txl.Tensor((TT, HEADS), "bfloat16"),
                B: txl.Tensor((TT, HEADS), "bfloat16"), A_LOG: txl.Tensor((HEADS,), "float32"),
                DT_BIAS: txl.Tensor((HEADS,), "float32"), CU_SEQLENS: txl.Tensor((NS + 1,), "int32"),
                S0: txl.Tensor((NS, HEADS, DIM, DIM), "float32"), OUT: txl.Tensor((OUT_BYTES,), "uint8")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=NS * HEADS, block=THREADS))
    cta = txl.cta_id()
    n = cta // HEADS
    h = cta % HEADS
    tid = txl.thread_id()
    warp = tid // 32
    lane = tid % 32
    g = lane // 4
    t4 = lane % 4
    shared = txl.smem_pool().alloc((ARENA,), "uint8")

    bounds = txl.alloc_local([2], "int32")
    txl.ptx.ld.global_.s32(bounds[0], CU_SEQLENS.ptr_to([n]))
    txl.ptx.ld.global_.s32(bounds[1], CU_SEQLENS.ptr_to([n + 1]))
    seq_start = bounds[0]
    seq_end = bounds[1]
    params = txl.alloc_local([2], "uint32")
    txl.ptx.ld.global_.b32(params[0], A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.b32(params[1], DT_BIAS.ptr_to([h]))
    decay_rate = exp2(txl.reinterpret(params[0], ty="float32") * txl.float32(LOG2E))
    dt_bias = txl.reinterpret(params[1], ty="float32")

    # The state h[v][k] in mma accumulator layout: tile (mt, nt) covers rows 32 warp + 16 mt + (g, g+8)
    # and columns 8 nt + 2 t4 + (0, 1).
    state = txl.alloc_local([128], "float32")
    for mt in range(2):
        for nt in range(16):
            for half in range(2):
                row = warp * 32 + mt * 16 + g + half * 8
                col = nt * 8 + t4 * 2
                base = (mt * 16 + nt) * 4 + half * 2
                txl.ptx.ld.global_.v2.f32(state[base], state[base + 1], S0.ptr_to([n, h, row, col]))
                txl.ptx.st.shared.b32(shared.ptr_to([OFF_H + (row * DIM + col) * 2]),
                                      pack_bf16(state[base], state[base + 1]))
    txl.ptx.bar.sync(txl.uint32(0))

    with txl.serial((seq_end - seq_start + CHUNK - 1) // CHUNK) as chunk:
        chunk_start = seq_start + chunk * CHUNK
        # (a) gates of the chunk's tokens; padding tokens get log2 g = 0 and beta = 0.
        with txl.if_(tid < CHUNK), txl.then_():
            lg = txl.local_scalar("float32", init=txl.float32(0.0))
            beta = txl.local_scalar("float32", init=txl.float32(0.0))
            with txl.if_(chunk_start + tid < seq_end), txl.then_():
                bits = txl.alloc_local([2], "uint16")
                txl.ptx.ld.global_.b16(bits[0], A.ptr_to([chunk_start + tid, h]))
                txl.ptx.ld.global_.b16(bits[1], B.ptr_to([chunk_start + tid, h]))
                x = widen(bits[0]) + dt_bias
                soft = txl.local_scalar("float32")
                txl.ptx.lg2.approx.ftz.f32(soft, exp2(x * txl.float32(LOG2E)) + txl.float32(1.0))
                softplus = txl.if_then_else(x <= txl.float32(20.0), soft * txl.float32(LN2), x)
                txl.assign(lg, decay_rate * softplus * txl.float32(-LOG2E))
                denominator = exp2(widen(bits[1]) * txl.float32(-LOG2E)) + txl.float32(1.0)
                txl.ptx.div.rn.f32(beta, txl.float32(1.0), denominator)
            sts_f32(shared, OFF_LG + tid * 4, lg)
            sts_f32(shared, OFF_BETA + tid * 4, beta)
        txl.ptx.bar.sync(txl.uint32(0))
        with txl.if_(tid == 0), txl.then_():
            running = txl.local_scalar("float32", init=txl.float32(0.0))
            for i in range(CHUNK):
                txl.ptx.add.f32(running, running, lds_f32(shared, OFF_LG + i * 4))
                sts_f32(shared, OFF_G + i * 4, running)
                sts_f32(shared, OFF_EG + i * 4, exp2(running))
        txl.ptx.bar.sync(txl.uint32(0))

        # (b) Q, K row-major; (beta Gamma K)^T, (beta V)^T and (decay-to-end K)^T transposed.
        g_last = lds_f32(shared, OFF_G + (CHUNK - 1) * 4)
        for r in range(8):
            row = tid // 16 + r * 8
            col = (tid % 16) * 8
            token = chunk_start + row
            beta_row = lds_f32(shared, OFF_BETA + row * 4)
            kb_scale = beta_row * lds_f32(shared, OFF_EG + row * 4)
            kd_scale = exp2(g_last - lds_f32(shared, OFF_G + row * 4))
            for which in range(3):
                words = txl.alloc_local([4], "uint32")
                for e in range(4):
                    txl.ptx.mov.b32(words[e], txl.uint32(0))
                with txl.if_(token < seq_end), txl.then_():
                    source = (Q, K, V)[which]
                    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], source.ptr_to([token, h, col]))
                if which < 2:
                    txl.ptx.st.shared.v4.b32(shared.ptr_to([(OFF_Q, OFF_K)[which] + (row * DIM + col) * 2]),
                                             words[0], words[1], words[2], words[3])
                for e in range(8):
                    value = low_half(words[e // 2]) if e % 2 == 0 else high_half(words[e // 2])
                    if which == 1:
                        txl.ptx.st.shared.b16(shared.ptr_to([OFF_KBT + ((col + e) * CHUNK + row) * 2]),
                                              bf16_bits(value * kb_scale))
                        txl.ptx.st.shared.b16(shared.ptr_to([OFF_KDT + ((col + e) * CHUNK + row) * 2]),
                                              bf16_bits(value * kd_scale))
                    if which == 2:
                        txl.ptx.st.shared.b16(shared.ptr_to([OFF_VBT + ((col + e) * CHUNK + row) * 2]),
                                              bf16_bits(value * beta_row))
        for r in range(32):
            index = tid + r * THREADS
            sts_f32(shared, OFF_T32 + index * 4,
                    txl.if_then_else(index // CHUNK == index % CHUNK, txl.float32(1.0), txl.float32(0.0)))
        txl.ptx.bar.sync(txl.uint32(0))

        # (c) A = strictly lower beta_i (k_i . k_j) 2^(G_i - G_j); P = lower (q_i . k_j) 2^(G_i - G_j).
        r0 = warp * 16
        with txl.serial(8) as nt:
            acc = txl.alloc_local([8], "float32")
            zero_acc(acc, 8)
            mma_k(shared, acc, 0, OFF_K, DIM * 2, r0, OFF_K, DIM * 2, nt * 8, 0, 8, g, t4)
            mma_k(shared, acc, 4, OFF_Q, DIM * 2, r0, OFF_K, DIM * 2, nt * 8, 0, 8, g, t4)
            for half in range(2):
                i = r0 + g + half * 8
                g_i = lds_f32(shared, OFF_G + i * 4)
                beta_i = lds_f32(shared, OFF_BETA + i * 4)
                p = txl.alloc_local([2], "float32")
                for e in range(2):
                    j = nt * 8 + t4 * 2 + e
                    gap = g_i - lds_f32(shared, OFF_G + j * 4)
                    decay = exp2(txl.if_then_else(gap < txl.float32(0.0), gap, txl.float32(0.0)))
                    sts_f32(shared, OFF_A32 + (i * CHUNK + j) * 4,
                            txl.if_then_else(i > j, beta_i * acc[half * 2 + e] * decay, txl.float32(0.0)))
                    txl.ptx.mov.b32(p[e], txl.if_then_else(i >= j, acc[4 + half * 2 + e] * decay, txl.float32(0.0)))
                txl.ptx.st.shared.b32(shared.ptr_to([OFF_P + (i * CHUNK + nt * 8 + t4 * 2) * 2]), pack_bf16(p[0], p[1]))
        txl.ptx.bar.sync(txl.uint32(0))

        # (d) T = (I + A)^-1 by forward substitution: T[i][m] = -sum_{m <= j < i} A[i][j] T[j][m].
        with txl.serial(CHUNK - 1) as step:
            i = step + 1
            with txl.if_(tid < i), txl.then_():
                total = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.serial(i - tid) as offset:
                    j = tid + offset
                    txl.ptx.fma.rn.f32(total, lds_f32(shared, OFF_A32 + (i * CHUNK + j) * 4),
                                       lds_f32(shared, OFF_T32 + (j * CHUNK + tid) * 4), total)
                sts_f32(shared, OFF_T32 + (i * CHUNK + tid) * 4, txl.float32(0.0) - total)
            txl.ptx.bar.sync(txl.uint32(0))
        for r in range(16):
            pair = tid + r * THREADS
            txl.ptx.st.shared.b32(shared.ptr_to([OFF_TB + pair * 4]),
                                  pack_bf16(lds_f32(shared, OFF_T32 + pair * 8), lds_f32(shared, OFF_T32 + pair * 8 + 4)))
        txl.ptx.bar.sync(txl.uint32(0))

        # (e) W = T (beta Gamma K), U = T (beta V).
        with txl.serial(16) as nt:
            acc = txl.alloc_local([8], "float32")
            zero_acc(acc, 8)
            mma_k(shared, acc, 0, OFF_TB, CHUNK * 2, r0, OFF_KBT, CHUNK * 2, nt * 8, 0, 4, g, t4)
            mma_k(shared, acc, 4, OFF_TB, CHUNK * 2, r0, OFF_VBT, CHUNK * 2, nt * 8, 0, 4, g, t4)
            for half in range(2):
                i = r0 + g + half * 8
                d = nt * 8 + t4 * 2
                txl.ptx.st.shared.b32(shared.ptr_to([OFF_W + (i * DIM + d) * 2]), pack_bf16(acc[half * 2], acc[half * 2 + 1]))
                sts_f32(shared, OFF_U + (i * DIM + d) * 4, acc[4 + half * 2])
                sts_f32(shared, OFF_U + (i * DIM + d + 1) * 4, acc[4 + half * 2 + 1])
        txl.ptx.bar.sync(txl.uint32(0))

        # (f) V_new = U - W S (S as h[v][k]), stored transposed.
        with txl.serial(16) as nt:
            acc = txl.alloc_local([4], "float32")
            zero_acc(acc, 4)
            mma_k(shared, acc, 0, OFF_W, DIM * 2, r0, OFF_H, DIM * 2, nt * 8, 0, 8, g, t4)
            for e in range(4):
                i = r0 + g + (e // 2) * 8
                v = nt * 8 + t4 * 2 + e % 2
                value = lds_f32(shared, OFF_U + (i * DIM + v) * 4) - acc[e]
                txl.ptx.st.shared.b16(shared.ptr_to([OFF_VNT + (v * CHUNK + i) * 2]), bf16_bits(value))
        txl.ptx.bar.sync(txl.uint32(0))

        # (g) O = SCALE (Gamma_i (Q S)_i + P V_new), stored as BF16 for the chunk's real tokens.
        with txl.serial(16) as nt:
            acc = txl.alloc_local([4], "float32")
            zero_acc(acc, 4)
            mma_k(shared, acc, 0, OFF_Q, DIM * 2, r0, OFF_H, DIM * 2, nt * 8, 0, 8, g, t4)
            for e in range(4):
                txl.ptx.mul.f32(acc[e], acc[e], lds_f32(shared, OFF_EG + (r0 + g + (e // 2) * 8) * 4))
            mma_k(shared, acc, 0, OFF_P, CHUNK * 2, r0, OFF_VNT, CHUNK * 2, nt * 8, 0, 4, g, t4)
            for half in range(2):
                token = chunk_start + r0 + g + half * 8
                with txl.if_(token < seq_end), txl.then_():
                    word = pack_bf16(acc[half * 2] * txl.float32(SCALE), acc[half * 2 + 1] * txl.float32(SCALE))
                    txl.ptx.st.global_.b32(OUT.ptr_to([((token * HEADS + h) * DIM + nt * 8 + t4 * 2) * 2]), word)
        # State: h <- Gamma_C h + V_new^T (decay-to-end K).
        eg_last = lds_f32(shared, OFF_EG + (CHUNK - 1) * 4)
        for e in range(128):
            txl.ptx.mul.f32(state[e], state[e], eg_last)
        for mt in range(2):
            for nt in range(16):
                mma_k(shared, state, (mt * 16 + nt) * 4, OFF_VNT, CHUNK * 2, warp * 32 + mt * 16,
                      OFF_KDT, CHUNK * 2, nt * 8, 0, 4, g, t4)
        txl.ptx.bar.sync(txl.uint32(0))
        for mt in range(2):
            for nt in range(16):
                for half in range(2):
                    row = warp * 32 + mt * 16 + g + half * 8
                    base = (mt * 16 + nt) * 4 + half * 2
                    txl.ptx.st.shared.b32(shared.ptr_to([OFF_H + (row * DIM + nt * 8 + t4 * 2) * 2]),
                                          pack_bf16(state[base], state[base + 1]))
        txl.ptx.bar.sync(txl.uint32(0))

    # Final state, FP32, after the outputs.
    for mt in range(2):
        for nt in range(16):
            for half in range(2):
                row = warp * 32 + mt * 16 + g + half * 8
                base = (mt * 16 + nt) * 4 + half * 2
                index = (((n * HEADS + h) * DIM + row) * DIM + nt * 8 + t4 * 2) * 4
                txl.ptx.st.global_.v2.b32(OUT.ptr_to([OUTPUT_BYTES + index]), txl.reinterpret(state[base], ty="uint32"),
                                          txl.reinterpret(state[base + 1], ty="uint32"))
