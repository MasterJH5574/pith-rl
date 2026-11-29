"""Operator-only reference kernel for kda_prefill; never exposed to rollout workspaces.

The chunked gated delta rule of the gdn_prefill control (rl/controls/gdn_prefill.py, after the
public ports in tirx_kernels 0.1.3 ported/flashinfer/gdn_prefill/gdn_prefill_sm100.py and
ported/cudnn/linear_attention/gdn_prefill_f16.py) with KDA's per-channel decay, in the chunked form
of flash-linear-attention's naive_chunk_kda (fla/ops/kda/naive.py): within a chunk of 16 tokens
with per-channel log2 prefix sums G[i][k],
  A[i][j] = beta_i sum_k k_ik k_jk 2^(G_ik - G_jk) (i > j),  P[i][j] = sum_k q_ik k_jk 2^(G_ik - G_jk) (i >= j),
each taken element by element in FP32 (the exponent G_ik - G_jk <= 0 never overflows; FLA computes
its diagonal sub-chunk blocks the same way), T = (I + A)^-1 by forward substitution in FP32,
W = T (beta k 2^G), U = T (beta v), V_new = U - W S, O = (q 2^G) S + P V_new and
S <- S diag(2^G_last) + V_new^T (k 2^(G_last - G)), every matrix product on BF16 operands with FP32
accumulation (mma.sync m16n8k16) and the state in FP32 in the four warps' accumulators (warp w owns
state rows v = 32w .. 32w+31) with a BF16 copy in shared memory as the B operand of W S and Q S.
q and k are L2-normalized per token (q times 1/sqrt(128)) by one warp each, the gates
g[k] = exp(-exp(A_log) * softplus(a[k] + dt_bias[k])) computed by thread k for its channel.
One CTA of 128 threads per (sequence, head) walks the sequence's chunks; it reads CU_SEQLENS and
masks the ragged last chunk (padding tokens get q = k = 0, beta = 0 and log g = 0).
Contract: Q, K, V [4096,16,128], A [4096,16,128], B [4096,16], A_LOG [16], DT_BIAS [16,128],
CU_SEQLENS [4], S0 [3,16,128,128], OUT bytes: BF16 outputs [4096,16,128], then FP32 final states
[3,16,128,128].
"""
import tirx_kernels.tirx_lite as txl

NS = 3
TT = 4096
HEADS = 16
DIM = 128
CHUNK = 16
THREADS = 128
OUTPUT_BYTES = 16777216
OUT_BYTES = 19922944
EPS = 1e-6
SCALE = 0.08838834764831845
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
# Shared-memory byte offsets (BF16 unless noted):
OFF_QN = 0           # normalized q (times SCALE) [16][128] FP32
OFF_KN = 8192        # normalized k [16][128] FP32
OFF_G = 16384        # per-channel prefix sums of log2 g [16][128] FP32
OFF_H = 24576        # state copy h[v][k] [128][128]
OFF_QG = 57344       # q 2^G [16][128]
OFF_W = 61440        # W [16][128]
OFF_KBT = 65536      # (beta k 2^G)^T [128][16]
OFF_VBT = 69632      # (beta v)^T [128][16]
OFF_KDT = 73728      # (k 2^(G_last - G))^T [128][16]
OFF_VNT = 77824      # V_new^T [128][16]
OFF_U = 81920        # U [16][128] FP32
OFF_A32 = 90112      # A [16][16] FP32
OFF_TB = 91136       # (I + A)^-1 [16][16]
OFF_P = 91648        # P [16][16]
OFF_BETA = 92160     # beta [16] FP32
ARENA = 92224


def lds_u32(shared, offset):
    word = txl.local_scalar("uint32")
    txl.ptx.ld.shared.b32(word, shared.ptr_to([offset]))
    return word


def lds_f32(shared, offset):
    return txl.reinterpret(lds_u32(shared, offset), ty="float32")


def sts_f32(shared, offset, value):
    word = txl.local_scalar("float32")
    txl.ptx.mov.b32(word, value)
    txl.ptx.st.shared.b32(shared.ptr_to([offset]), txl.reinterpret(word, ty="uint32"))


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


def butterfly_sum(value, widths):
    for lane_xor in widths:
        peer = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor),
                                   txl.uint32(31), txl.uint32(0xFFFFFFFF))
        total = txl.local_scalar("float32")
        txl.ptx.add.f32(total, value, txl.reinterpret(peer, ty="float32"))
        value = total
    return value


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


def normalize_row(source, token, valid, h, lane, shared, base, scale):
    """One warp: lanes own 4 consecutive elements of row (token, h); x * rsqrt(sum(x*x) + eps) * scale
    to shared FP32 (zeros for a padding token)."""
    words = txl.alloc_local([2], "uint32")
    txl.ptx.mov.b32(words[0], txl.uint32(0))
    txl.ptx.mov.b32(words[1], txl.uint32(0))
    with txl.if_(valid), txl.then_():
        txl.ptx.ld.global_.v2.b32(words[0], words[1], source.ptr_to([token, h, lane * 4]))
    values = txl.alloc_local([4], "float32")
    txl.ptx.mov.b32(values[0], low_half(words[0]))
    txl.ptx.mov.b32(values[1], high_half(words[0]))
    txl.ptx.mov.b32(values[2], low_half(words[1]))
    txl.ptx.mov.b32(values[3], high_half(words[1]))
    square_sum = txl.local_scalar("float32", init=txl.float32(0.0))
    for e in range(4):
        txl.ptx.fma.rn.f32(square_sum, values[e], values[e], square_sum)
    total = butterfly_sum(square_sum, (16, 8, 4, 2, 1))
    factor = txl.local_scalar("float32")
    txl.ptx.add.f32(factor, total, txl.float32(EPS))
    txl.ptx.rsqrt.approx.ftz.f32(factor, factor)
    if scale != 1.0:
        txl.ptx.mul.f32(factor, factor, txl.float32(scale))
    for e in range(4):
        sts_f32(shared, base + (lane * 4 + e) * 4, values[e] * factor)


@txl.kernel()
def kda_prefill(Q: txl.Tensor((TT, HEADS, DIM), "bfloat16"), K: txl.Tensor((TT, HEADS, DIM), "bfloat16"),
                V: txl.Tensor((TT, HEADS, DIM), "bfloat16"), A: txl.Tensor((TT, HEADS, DIM), "bfloat16"),
                B: txl.Tensor((TT, HEADS), "bfloat16"), A_LOG: txl.Tensor((HEADS,), "float32"),
                DT_BIAS: txl.Tensor((HEADS, DIM), "float32"), CU_SEQLENS: txl.Tensor((NS + 1,), "int32"),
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
    txl.ptx.ld.global_.b32(params[1], DT_BIAS.ptr_to([h, tid]))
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
        # (a) Warp w normalizes the q and k rows of tokens 4w .. 4w+3.
        for r in range(4):
            i = warp * 4 + r
            token = chunk_start + i
            normalize_row(Q, token, token < seq_end, h, lane, shared, OFF_QN + i * DIM * 4, SCALE)
            normalize_row(K, token, token < seq_end, h, lane, shared, OFF_KN + i * DIM * 4, 1.0)
        # Thread tid: log2 g of channel tid for the chunk's tokens and their prefix sums (0 for padding).
        prefix = txl.alloc_local([CHUNK], "float32")
        running = txl.local_scalar("float32", init=txl.float32(0.0))
        for i in range(CHUNK):
            token = chunk_start + i
            lg = txl.local_scalar("float32", init=txl.float32(0.0))
            with txl.if_(token < seq_end), txl.then_():
                bits = txl.alloc_local([1], "uint16")
                txl.ptx.ld.global_.b16(bits[0], A.ptr_to([token, h, tid]))
                x = widen(bits[0]) + dt_bias
                soft = txl.local_scalar("float32")
                txl.ptx.lg2.approx.ftz.f32(soft, exp2(x * txl.float32(LOG2E)) + txl.float32(1.0))
                softplus = txl.if_then_else(x <= txl.float32(20.0), soft * txl.float32(LN2), x)
                txl.assign(lg, decay_rate * softplus * txl.float32(-LOG2E))
            txl.ptx.add.f32(running, running, lg)
            txl.ptx.mov.b32(prefix[i], running)
            sts_f32(shared, OFF_G + (i * DIM + tid) * 4, running)
        with txl.if_(tid < CHUNK), txl.then_():
            beta = txl.local_scalar("float32", init=txl.float32(0.0))
            with txl.if_(chunk_start + tid < seq_end), txl.then_():
                bbits = txl.alloc_local([1], "uint16")
                txl.ptx.ld.global_.b16(bbits[0], B.ptr_to([chunk_start + tid, h]))
                denominator = exp2(widen(bbits[0]) * txl.float32(-LOG2E)) + txl.float32(1.0)
                txl.ptx.div.rn.f32(beta, txl.float32(1.0), denominator)
            sts_f32(shared, OFF_BETA + tid * 4, beta)
        txl.ptx.bar.sync(txl.uint32(0))

        # (b) Thread tid = channel k (and value column v = tid): q 2^G row-major, (beta k 2^G)^T,
        # (k 2^(G_last - G))^T and (beta v)^T transposed.
        for pair in range(CHUNK // 2):
            kb = txl.alloc_local([2], "float32")
            kd = txl.alloc_local([2], "float32")
            vb = txl.alloc_local([2], "float32")
            for e in range(2):
                i = pair * 2 + e
                token = chunk_start + i
                beta_i = lds_f32(shared, OFF_BETA + i * 4)
                decay_in = exp2(prefix[i])
                kn = lds_f32(shared, OFF_KN + (i * DIM + tid) * 4)
                qn = lds_f32(shared, OFF_QN + (i * DIM + tid) * 4)
                txl.ptx.st.shared.b16(shared.ptr_to([OFF_QG + (i * DIM + tid) * 2]), bf16_bits(qn * decay_in))
                txl.ptx.mov.b32(kb[e], beta_i * kn * decay_in)
                txl.ptx.mov.b32(kd[e], kn * exp2(prefix[CHUNK - 1] - prefix[i]))
                value = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(token < seq_end), txl.then_():
                    vbits = txl.alloc_local([1], "uint16")
                    txl.ptx.ld.global_.b16(vbits[0], V.ptr_to([token, h, tid]))
                    txl.assign(value, widen(vbits[0]))
                txl.ptx.mov.b32(vb[e], beta_i * value)
            txl.ptx.st.shared.b32(shared.ptr_to([OFF_KBT + (tid * CHUNK + pair * 2) * 2]), pack_bf16(kb[0], kb[1]))
            txl.ptx.st.shared.b32(shared.ptr_to([OFF_KDT + (tid * CHUNK + pair * 2) * 2]), pack_bf16(kd[0], kd[1]))
            txl.ptx.st.shared.b32(shared.ptr_to([OFF_VBT + (tid * CHUNK + pair * 2) * 2]), pack_bf16(vb[0], vb[1]))

        # (c) A and P element by element: thread tid takes row i = tid / 8 and channels 16 (tid % 8) ..
        # +15, the 8 lanes of a row sum by butterfly.
        row_i = tid // 8
        c0 = (tid % 8) * 16
        own_g = txl.alloc_local([16], "float32")
        own_k = txl.alloc_local([16], "float32")
        own_q = txl.alloc_local([16], "float32")
        for c in range(16):
            txl.ptx.mov.b32(own_g[c], lds_f32(shared, OFF_G + (row_i * DIM + c0 + c) * 4))
            txl.ptx.mov.b32(own_k[c], lds_f32(shared, OFF_KN + (row_i * DIM + c0 + c) * 4))
            txl.ptx.mov.b32(own_q[c], lds_f32(shared, OFF_QN + (row_i * DIM + c0 + c) * 4))
        beta_row = lds_f32(shared, OFF_BETA + row_i * 4)
        for j in range(CHUNK):
            a_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            p_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            for c in range(16):
                gap = own_g[c] - lds_f32(shared, OFF_G + (j * DIM + c0 + c) * 4)
                weighted = lds_f32(shared, OFF_KN + (j * DIM + c0 + c) * 4) * exp2(
                    txl.if_then_else(gap < txl.float32(0.0), gap, txl.float32(0.0)))
                txl.ptx.fma.rn.f32(a_sum, own_k[c], weighted, a_sum)
                txl.ptx.fma.rn.f32(p_sum, own_q[c], weighted, p_sum)
            a_total = butterfly_sum(a_sum, (4, 2, 1))
            p_total = butterfly_sum(p_sum, (4, 2, 1))
            with txl.if_(tid % 8 == 0), txl.then_():
                sts_f32(shared, OFF_A32 + (row_i * CHUNK + j) * 4,
                        txl.if_then_else(row_i > j, beta_row * a_total, txl.float32(0.0)))
                txl.ptx.st.shared.b16(shared.ptr_to([OFF_P + (row_i * CHUNK + j) * 2]),
                                      bf16_bits(txl.if_then_else(row_i >= j, p_total, txl.float32(0.0))))
        txl.ptx.bar.sync(txl.uint32(0))

        # (d) T = (I + A)^-1 by forward substitution in FP32: lane m of warp 0 owns column m,
        # T[i][m] = -sum_{j < i} A[i][j] T[j][m] (i > m), T[m][m] = 1, 0 above.
        with txl.if_(warp == 0), txl.then_():
            column = txl.alloc_local([CHUNK], "float32")
            for i in range(CHUNK):
                txl.ptx.mov.b32(column[i], txl.if_then_else(lane == i, txl.float32(1.0), txl.float32(0.0)))
            for i in range(1, CHUNK):
                total = txl.local_scalar("float32", init=txl.float32(0.0))
                for j in range(i):
                    txl.ptx.fma.rn.f32(total, lds_f32(shared, OFF_A32 + (i * CHUNK + j) * 4), column[j], total)
                txl.ptx.mov.b32(column[i], txl.if_then_else(lane == i, txl.float32(1.0), txl.float32(0.0) - total))
            with txl.if_(lane < CHUNK), txl.then_():
                for i in range(CHUNK):
                    txl.ptx.st.shared.b16(shared.ptr_to([OFF_TB + (i * CHUNK + lane) * 2]), bf16_bits(column[i]))
        txl.ptx.bar.sync(txl.uint32(0))

        # (e) W = T (beta k 2^G), U = T (beta v): warp w takes columns 32w .. 32w+31.
        for q4 in range(4):
            nt = warp * 4 + q4
            acc = txl.alloc_local([8], "float32")
            zero_acc(acc, 8)
            mma_k(shared, acc, 0, OFF_TB, CHUNK * 2, 0, OFF_KBT, CHUNK * 2, nt * 8, 0, 1, g, t4)
            mma_k(shared, acc, 4, OFF_TB, CHUNK * 2, 0, OFF_VBT, CHUNK * 2, nt * 8, 0, 1, g, t4)
            for half in range(2):
                i = g + half * 8
                d = nt * 8 + t4 * 2
                txl.ptx.st.shared.b32(shared.ptr_to([OFF_W + (i * DIM + d) * 2]), pack_bf16(acc[half * 2], acc[half * 2 + 1]))
                sts_f32(shared, OFF_U + (i * DIM + d) * 4, acc[4 + half * 2])
                sts_f32(shared, OFF_U + (i * DIM + d + 1) * 4, acc[4 + half * 2 + 1])
        txl.ptx.bar.sync(txl.uint32(0))

        # (f) V_new = U - W S (S as h[v][k]), stored transposed.
        for q4 in range(4):
            nt = warp * 4 + q4
            acc = txl.alloc_local([4], "float32")
            zero_acc(acc, 4)
            mma_k(shared, acc, 0, OFF_W, DIM * 2, 0, OFF_H, DIM * 2, nt * 8, 0, 8, g, t4)
            for e in range(4):
                i = g + (e // 2) * 8
                v = nt * 8 + t4 * 2 + e % 2
                residual = lds_f32(shared, OFF_U + (i * DIM + v) * 4) - acc[e]
                txl.ptx.st.shared.b16(shared.ptr_to([OFF_VNT + (v * CHUNK + i) * 2]), bf16_bits(residual))
        txl.ptx.bar.sync(txl.uint32(0))

        # (g) O = (q 2^G) S + P V_new, stored as BF16 for the chunk's real tokens.
        for q4 in range(4):
            nt = warp * 4 + q4
            acc = txl.alloc_local([4], "float32")
            zero_acc(acc, 4)
            mma_k(shared, acc, 0, OFF_QG, DIM * 2, 0, OFF_H, DIM * 2, nt * 8, 0, 8, g, t4)
            mma_k(shared, acc, 0, OFF_P, CHUNK * 2, 0, OFF_VNT, CHUNK * 2, nt * 8, 0, 1, g, t4)
            for half in range(2):
                token = chunk_start + g + half * 8
                with txl.if_(token < seq_end), txl.then_():
                    word = pack_bf16(acc[half * 2], acc[half * 2 + 1])
                    txl.ptx.st.global_.b32(OUT.ptr_to([((token * HEADS + h) * DIM + nt * 8 + t4 * 2) * 2]), word)
        # State: h <- h diag(2^G_last) + V_new^T (k 2^(G_last - G)).
        for nt in range(16):
            for e in range(2):
                decay_end = exp2(lds_f32(shared, OFF_G + ((CHUNK - 1) * DIM + nt * 8 + t4 * 2 + e) * 4))
                for mt in range(2):
                    for half in range(2):
                        index = (mt * 16 + nt) * 4 + half * 2 + e
                        txl.ptx.mul.f32(state[index], state[index], decay_end)
        for mt in range(2):
            for nt in range(16):
                mma_k(shared, state, (mt * 16 + nt) * 4, OFF_VNT, CHUNK * 2, warp * 32 + mt * 16,
                      OFF_KDT, CHUNK * 2, nt * 8, 0, 1, g, t4)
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
