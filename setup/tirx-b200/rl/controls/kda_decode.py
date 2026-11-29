"""Operator-only reference kernel for kda_decode; never exposed to rollout workspaces.

The control kernel of gdn_decode (rl/controls/gdn_decode.py, itself adapted from the public
FlashInfer port in tirx_kernels 0.1.3 ported/flashinfer/gdn_decode/gdn_decode_bf16_wide_vec_t1.py
with the FP32 state of gdn_decode_fp32_mtp_warp.py), with KDA's per-channel gate (the gate math of
tirx_kernels 0.1.3 ported/flashinfer/kda/recurrent_kda_decode_one_warp.py, Kimi Linear's softplus
mode): one CTA of 128 threads per (sequence, head); phase 0 has warp 0 L2-normalize q (times
1/sqrt(128)) and warp 1 normalize k, every thread t compute the gate of key channel t,
g[t] = exp(-exp(A_log) * softplus(a[t] + dt_bias[t])), and thread 96 compute beta = sigmoid(b), all
published through shared memory and one CTA barrier; phase 1 has eight 16-lane groups, each lane
owning 8 contiguous k columns (and their 8 gates), walk 16 state rows per group in four batches of
4 rows: decay each column by its gate, u = h.k by a 16-lane butterfly, the delta-rule update,
o = h.q by a second butterfly, store the row back in place.
Contract: Q, K, V [32,16,128], A [32,16,128], B [32,16], A_LOG [16], DT_BIAS [16,128],
S [32,16,128,132] in place (column 128 receives o[v], columns 129..131 are never touched), entry
kda_decode(Q, K, V, A, B, A_LOG, DT_BIAS, S). The approximate ex2/lg2/rsqrt are kept, so the
control also exercises the oracle's tolerance for them.
"""
import tirx_kernels.tirx_lite as txl

SEQS = 32
HEADS = 16
DIM = 128
ROW = 132
OUT = 128
THREADS = 128
GROUP = 16
ELEMS = 8
ROWS_PER_GROUP = 16
ILP = 4
EPS = 1e-6
SCALE = 0.08838834764831845
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def widen(bits):
    return txl.reinterpret(txl.shift_left(txl.cast(bits, "uint32"), txl.uint32(16)), ty="float32")


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def butterfly_sum(value, widths):
    for lane_xor in widths:
        peer = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor),
                                   txl.uint32(31), txl.uint32(0xFFFFFFFF))
        total = txl.local_scalar("float32")
        txl.ptx.add.f32(total, value, txl.reinterpret(peer, ty="float32"))
        value = total
    return value


def normalize_to_shared(source, n, h, lane, shared, base, scale):
    """One warp: lanes own 4 consecutive elements; x * rsqrt(sum(x*x) + eps) * scale to shared."""
    words = txl.alloc_local([2], "uint32")
    txl.ptx.ld.global_.v2.b32(words[0], words[1], source.ptr_to([n, h, lane * 4]))
    values = txl.alloc_local([4], "float32")
    txl.ptx.mov.b32(values[0], low_half(words[0]))
    txl.ptx.mov.b32(values[1], high_half(words[0]))
    txl.ptx.mov.b32(values[2], low_half(words[1]))
    txl.ptx.mov.b32(values[3], high_half(words[1]))
    square_sum = txl.local_scalar("float32", init=txl.float32(0.0))
    for i in range(4):
        txl.ptx.fma.rn.f32(square_sum, values[i], values[i], square_sum)
    total = butterfly_sum(square_sum, (16, 8, 4, 2, 1))
    shifted = txl.local_scalar("float32")
    txl.ptx.add.f32(shifted, total, txl.float32(EPS))
    factor = txl.local_scalar("float32")
    txl.ptx.rsqrt.approx.ftz.f32(factor, shifted)
    if scale != 1.0:
        txl.ptx.mul.f32(factor, factor, txl.float32(scale))
    for i in range(4):
        scaled = txl.local_scalar("float32")
        txl.ptx.mul.f32(scaled, values[i], factor)
        txl.ptx.st.shared.b32(shared.ptr_to([base + (lane * 4 + i) * 4]), txl.reinterpret(scaled, ty="uint32"))


def load_shared_f32(shared, offset):
    word = txl.local_scalar("uint32")
    txl.ptx.ld.shared.b32(word, shared.ptr_to([offset]))
    return txl.reinterpret(word, ty="float32")


@txl.kernel()
def kda_decode(Q: txl.Tensor((SEQS, HEADS, DIM), "bfloat16"), K: txl.Tensor((SEQS, HEADS, DIM), "bfloat16"),
               V: txl.Tensor((SEQS, HEADS, DIM), "bfloat16"), A: txl.Tensor((SEQS, HEADS, DIM), "bfloat16"),
               B: txl.Tensor((SEQS, HEADS), "bfloat16"), A_LOG: txl.Tensor((HEADS,), "float32"),
               DT_BIAS: txl.Tensor((HEADS, DIM), "float32"), S: txl.Tensor((SEQS, HEADS, DIM, ROW), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=SEQS * HEADS, block=THREADS))
    head = txl.cta_id()
    n = head // HEADS
    h = head % HEADS
    tid = txl.thread_id()
    warp = tid // 32
    lane = tid % 32
    # Shared bytes: q at 0, k at 512, the 128 channel gates g at 1024, beta at 1536.
    shared = txl.smem_pool().alloc((3 * DIM * 4 + 16,), "uint8")

    with txl.if_(warp == 0), txl.then_():
        normalize_to_shared(Q, n, h, lane, shared, 0, SCALE)
    with txl.if_(warp == 1), txl.then_():
        normalize_to_shared(K, n, h, lane, shared, DIM * 4, 1.0)
    # Every thread: the gate of key channel tid.
    gate_bits = txl.alloc_local([2], "uint16")
    txl.ptx.ld.global_.b16(gate_bits[0], A.ptr_to([n, h, tid]))
    gate_words = txl.alloc_local([2], "uint32")
    txl.ptx.ld.global_.b32(gate_words[0], A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.b32(gate_words[1], DT_BIAS.ptr_to([h, tid]))
    x = txl.local_scalar("float32")
    txl.ptx.add.f32(x, widen(gate_bits[0]), txl.reinterpret(gate_words[1], ty="float32"))
    # softplus(x) = ln2 * log2(1 + 2^(x log2 e)), or x itself above 20.
    t = txl.local_scalar("float32")
    txl.ptx.mul.f32(t, x, txl.float32(LOG2E))
    txl.ptx.ex2.approx.ftz.f32(t, t)
    txl.ptx.add.f32(t, t, txl.float32(1.0))
    txl.ptx.lg2.approx.ftz.f32(t, t)
    txl.ptx.mul.f32(t, t, txl.float32(LN2))
    softplus = txl.local_scalar("float32")
    txl.ptx.mov.b32(softplus, txl.if_then_else(x <= txl.float32(20.0), t, x))
    decay_rate = txl.local_scalar("float32")
    txl.ptx.mul.f32(decay_rate, txl.reinterpret(gate_words[0], ty="float32"), txl.float32(LOG2E))
    txl.ptx.ex2.approx.ftz.f32(decay_rate, decay_rate)
    exponent = txl.local_scalar("float32")
    txl.ptx.mul.f32(exponent, decay_rate, softplus)
    txl.ptx.mul.f32(exponent, exponent, txl.float32(-LOG2E))
    gate = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(gate, exponent)
    txl.ptx.st.shared.b32(shared.ptr_to([2 * DIM * 4 + tid * 4]), txl.reinterpret(gate, ty="uint32"))
    with txl.if_(tid == 96), txl.then_():
        bits = txl.alloc_local([1], "uint16")
        txl.ptx.ld.global_.b16(bits[0], B.ptr_to([n, h]))
        e = txl.local_scalar("float32")
        txl.ptx.mul.f32(e, widen(bits[0]), txl.float32(-LOG2E))
        txl.ptx.ex2.approx.ftz.f32(e, e)
        txl.ptx.add.f32(e, e, txl.float32(1.0))
        beta = txl.local_scalar("float32")
        txl.ptx.div.rn.f32(beta, txl.float32(1.0), e)
        txl.ptx.st.shared.b32(shared.ptr_to([3 * DIM * 4]), txl.reinterpret(beta, ty="uint32"))
    txl.ptx.bar.sync(txl.uint32(0))

    group = tid // GROUP
    k_start = (tid % GROUP) * ELEMS
    beta = load_shared_f32(shared, 3 * DIM * 4)
    kk = txl.alloc_local([ELEMS], "float32")
    qq = txl.alloc_local([ELEMS], "float32")
    gg = txl.alloc_local([ELEMS], "float32")
    for i in range(ELEMS):
        txl.ptx.mov.b32(kk[i], load_shared_f32(shared, DIM * 4 + (k_start + i) * 4))
        txl.ptx.mov.b32(qq[i], load_shared_f32(shared, (k_start + i) * 4))
        txl.ptx.mov.b32(gg[i], load_shared_f32(shared, 2 * DIM * 4 + (k_start + i) * 4))

    for batch in range(ROWS_PER_GROUP // ILP):
        first = group * ROWS_PER_GROUP + batch * ILP
        words = txl.alloc_local([ILP * ELEMS], "uint32")
        for r in range(ILP):
            for half in range(2):
                o = r * ELEMS + half * 4
                txl.ptx.ld.global_.v4.b32(words[o], words[o + 1], words[o + 2], words[o + 3],
                                          S.ptr_to([n, h, first + r, k_start + half * 4]))
        v_bits = txl.alloc_local([ILP], "uint16")
        for r in range(ILP):
            txl.ptx.ld.global_.b16(v_bits[r], V.ptr_to([n, h, first + r]))
        for r in range(ILP):
            state = txl.alloc_local([ELEMS], "float32")
            u = txl.local_scalar("float32", init=txl.float32(0.0))
            for i in range(ELEMS):
                txl.ptx.mul.f32(state[i], txl.reinterpret(words[r * ELEMS + i], ty="float32"), gg[i])
                txl.ptx.fma.rn.f32(u, state[i], kk[i], u)
            u_total = butterfly_sum(u, (8, 4, 2, 1))
            delta = txl.local_scalar("float32")
            txl.ptx.sub.f32(delta, widen(v_bits[r]), u_total)
            txl.ptx.mul.f32(delta, delta, beta)
            out = txl.local_scalar("float32", init=txl.float32(0.0))
            for i in range(ELEMS):
                txl.ptx.fma.rn.f32(state[i], kk[i], delta, state[i])
                txl.ptx.fma.rn.f32(out, state[i], qq[i], out)
            out_total = butterfly_sum(out, (8, 4, 2, 1))
            for half in range(2):
                o = half * 4
                txl.ptx.st.global_.v4.b32(S.ptr_to([n, h, first + r, k_start + o]),
                                          txl.reinterpret(state[o], ty="uint32"),
                                          txl.reinterpret(state[o + 1], ty="uint32"),
                                          txl.reinterpret(state[o + 2], ty="uint32"),
                                          txl.reinterpret(state[o + 3], ty="uint32"))
            with txl.if_(tid % GROUP == 0), txl.then_():
                txl.ptx.st.global_.b32(S.ptr_to([n, h, first + r, OUT]), txl.reinterpret(out_total, ty="uint32"))
