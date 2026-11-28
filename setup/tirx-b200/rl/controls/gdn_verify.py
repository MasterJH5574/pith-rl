"""Operator-only reference kernel for gdn_verify; never exposed to rollout workspaces.

Adapted from the public FlashInfer port in tirx_kernels 0.1.3,
  tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_fp32_mtp_warp.py (FP32 state, T = 4,
  use_qk_l2norm, num_heads = num_v_heads = 16, intermediate states cached, state update disabled),
at the configuration its picker chooses for 256 work units and T = 4 (tile_v 32, so four CTAs of
128 threads per (sequence, head), ILP_ROWS 4, V read from global memory): phase 0 L2-normalizes q (times
1/sqrt(128)) and k of every token and computes every token's g = exp(-exp(A_log) *
softplus(a + dt_bias)) and beta = sigmoid(b) into shared memory, then one CTA barrier; phase 1 has
each warp own 8 state rows of the CTA's 32, two batches of 4 rows, each lane 4 contiguous k columns: the rows stay in
registers across the 4 tokens, and per token the warp decays them, forms u = h.k with a 32-lane
butterfly, applies the delta-rule update, forms o = h.q with a second butterfly and stores the
intermediate state rows and o_t.
Changes for the task contract (Q, K, V [16,4,16,128], A, B [16,4,16], A_LOG, DT_BIAS [16],
S0 [16,16,128,128] read only, S [16,4,16,128,132] written, entry
gdn_verify(Q, K, V, A, B, A_LOG, DT_BIAS, S0, S)):
- phase 0 runs one token per warp (warp t normalizes q_t and k_t, its lane 0 computes g_t and
  beta_t) instead of the source's single producer warp looping over the tokens;
- the intermediate state of token t is row v of S[n, t, h] (row stride 132) and o_t[v] is an FP32
  value in its column 128, written by lane 0, instead of a separate intermediate pool and a BF16
  output tensor; columns 129..131 are never touched; the initial state is only read;
- no pool indices, packed strides, shared-memory V or packed f32x2 arithmetic; fixed shapes are
  literals; BF16 is widened by shifting its bits into the high half of an FP32 word (exact); beta
  uses div.rn.f32 instead of rcp.
The approximate ex2/lg2/rsqrt of the source are kept, so the control also exercises the oracle's
tolerance for them.
"""
import tirx_kernels.tirx_lite as txl

SEQS = 16
TOKENS = 4
HEADS = 16
DIM = 128
ROW = 132
OUT = 128
THREADS = 128
TILE_V = 32
V_TILES = 4
ROWS_PER_WARP = 8
ILP = 4
ELEMS = 4
EPS = 1e-6
SCALE = 0.08838834764831845
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
# Shared bytes: q of token t at t * 512, k at 2048 + t * 512, g at 4096 + 4 t, beta at 4112 + 4 t.
K_BASE = 2048
G_BASE = 4096
BETA_BASE = 4112


def widen(bits):
    return txl.reinterpret(txl.shift_left(txl.cast(bits, "uint32"), txl.uint32(16)), ty="float32")


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def butterfly_sum(value):
    for lane_xor in (16, 8, 4, 2, 1):
        peer = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor),
                                   txl.uint32(31), txl.uint32(0xFFFFFFFF))
        total = txl.local_scalar("float32")
        txl.ptx.add.f32(total, value, txl.reinterpret(peer, ty="float32"))
        value = total
    return value


def normalize_to_shared(source, n, t, h, lane, shared, base, scale):
    """One warp: lanes own 4 consecutive elements; x * rsqrt(sum(x*x) + eps) * scale to shared."""
    words = txl.alloc_local([2], "uint32")
    txl.ptx.ld.global_.v2.b32(words[0], words[1], source.ptr_to([n, t, h, lane * 4]))
    values = txl.alloc_local([4], "float32")
    txl.ptx.mov.b32(values[0], low_half(words[0]))
    txl.ptx.mov.b32(values[1], high_half(words[0]))
    txl.ptx.mov.b32(values[2], low_half(words[1]))
    txl.ptx.mov.b32(values[3], high_half(words[1]))
    square_sum = txl.local_scalar("float32", init=txl.float32(0.0))
    for i in range(4):
        txl.ptx.fma.rn.f32(square_sum, values[i], values[i], square_sum)
    total = butterfly_sum(square_sum)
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


def gates_to_shared(A, B, A_LOG, DT_BIAS, n, t, h, shared):
    """g_t and beta_t of (n, h) to shared memory (one thread)."""
    bits = txl.alloc_local([2], "uint16")
    txl.ptx.ld.global_.b16(bits[0], A.ptr_to([n, t, h]))
    txl.ptx.ld.global_.b16(bits[1], B.ptr_to([n, t, h]))
    words = txl.alloc_local([2], "uint32")
    txl.ptx.ld.global_.b32(words[0], A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.b32(words[1], DT_BIAS.ptr_to([h]))
    x = txl.local_scalar("float32")
    txl.ptx.add.f32(x, widen(bits[0]), txl.reinterpret(words[1], ty="float32"))
    # softplus(x) = ln2 * log2(1 + 2^(x log2 e)), or x itself above 20 (the source's threshold).
    s = txl.local_scalar("float32")
    txl.ptx.mul.f32(s, x, txl.float32(LOG2E))
    txl.ptx.ex2.approx.ftz.f32(s, s)
    txl.ptx.add.f32(s, s, txl.float32(1.0))
    txl.ptx.lg2.approx.ftz.f32(s, s)
    txl.ptx.mul.f32(s, s, txl.float32(LN2))
    softplus = txl.local_scalar("float32")
    txl.ptx.mov.b32(softplus, txl.if_then_else(x <= txl.float32(20.0), s, x))
    decay_rate = txl.local_scalar("float32")
    txl.ptx.mul.f32(decay_rate, txl.reinterpret(words[0], ty="float32"), txl.float32(LOG2E))
    txl.ptx.ex2.approx.ftz.f32(decay_rate, decay_rate)
    exponent = txl.local_scalar("float32")
    txl.ptx.mul.f32(exponent, decay_rate, softplus)
    txl.ptx.mul.f32(exponent, exponent, txl.float32(-LOG2E))
    g = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(g, exponent)
    txl.ptx.st.shared.b32(shared.ptr_to([G_BASE + t * 4]), txl.reinterpret(g, ty="uint32"))
    e = txl.local_scalar("float32")
    txl.ptx.mul.f32(e, widen(bits[1]), txl.float32(-LOG2E))
    txl.ptx.ex2.approx.ftz.f32(e, e)
    txl.ptx.add.f32(e, e, txl.float32(1.0))
    beta = txl.local_scalar("float32")
    txl.ptx.div.rn.f32(beta, txl.float32(1.0), e)
    txl.ptx.st.shared.b32(shared.ptr_to([BETA_BASE + t * 4]), txl.reinterpret(beta, ty="uint32"))


def load_shared_f32(shared, offset):
    word = txl.local_scalar("uint32")
    txl.ptx.ld.shared.b32(word, shared.ptr_to([offset]))
    return txl.reinterpret(word, ty="float32")


@txl.kernel()
def gdn_verify(Q: txl.Tensor((SEQS, TOKENS, HEADS, DIM), "bfloat16"),
               K: txl.Tensor((SEQS, TOKENS, HEADS, DIM), "bfloat16"),
               V: txl.Tensor((SEQS, TOKENS, HEADS, DIM), "bfloat16"),
               A: txl.Tensor((SEQS, TOKENS, HEADS), "bfloat16"), B: txl.Tensor((SEQS, TOKENS, HEADS), "bfloat16"),
               A_LOG: txl.Tensor((HEADS,), "float32"), DT_BIAS: txl.Tensor((HEADS,), "float32"),
               S0: txl.Tensor((SEQS, HEADS, DIM, DIM), "float32"),
               S: txl.Tensor((SEQS, TOKENS, HEADS, DIM, ROW), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=SEQS * HEADS * V_TILES, block=THREADS))
    cta = txl.cta_id()
    v_tile = cta % V_TILES
    head = cta // V_TILES
    n = head // HEADS
    h = head % HEADS
    tid = txl.thread_id()
    warp = tid // 32
    lane = tid % 32
    shared = txl.smem_pool().alloc((BETA_BASE + 16,), "uint8")

    # Phase 0: warp t prepares token t.
    for t in range(TOKENS):
        with txl.if_(warp == t), txl.then_():
            normalize_to_shared(Q, n, t, h, lane, shared, t * DIM * 4, SCALE)
            normalize_to_shared(K, n, t, h, lane, shared, K_BASE + t * DIM * 4, 1.0)
            with txl.if_(lane == 0), txl.then_():
                gates_to_shared(A, B, A_LOG, DT_BIAS, n, t, h, shared)
    txl.ptx.bar.sync(txl.uint32(0))

    # Phase 1: each warp walks its 8 rows in batches of ILP rows, keeping them across the tokens.
    k_start = lane * ELEMS
    for batch in range(ROWS_PER_WARP // ILP):
        first = v_tile * TILE_V + warp * ROWS_PER_WARP + batch * ILP
        state = txl.alloc_local([ILP * ELEMS], "float32")
        for r in range(ILP):
            words = txl.alloc_local([ELEMS], "uint32")
            txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], S0.ptr_to([n, h, first + r, k_start]))
            for i in range(ELEMS):
                txl.ptx.mov.b32(state[r * ELEMS + i], txl.reinterpret(words[i], ty="float32"))
        for t in range(TOKENS):
            kk = txl.alloc_local([ELEMS], "float32")
            qq = txl.alloc_local([ELEMS], "float32")
            for i in range(ELEMS):
                txl.ptx.mov.b32(kk[i], load_shared_f32(shared, K_BASE + t * DIM * 4 + (k_start + i) * 4))
                txl.ptx.mov.b32(qq[i], load_shared_f32(shared, t * DIM * 4 + (k_start + i) * 4))
            g = load_shared_f32(shared, G_BASE + t * 4)
            beta = load_shared_f32(shared, BETA_BASE + t * 4)
            v_bits = txl.alloc_local([ILP], "uint16")
            for r in range(ILP):
                txl.ptx.ld.global_.b16(v_bits[r], V.ptr_to([n, t, h, first + r]))
            for r in range(ILP):
                u = txl.local_scalar("float32", init=txl.float32(0.0))
                for i in range(ELEMS):
                    txl.ptx.mul.f32(state[r * ELEMS + i], state[r * ELEMS + i], g)
                    txl.ptx.fma.rn.f32(u, state[r * ELEMS + i], kk[i], u)
                u_total = butterfly_sum(u)
                delta = txl.local_scalar("float32")
                txl.ptx.sub.f32(delta, widen(v_bits[r]), u_total)
                txl.ptx.mul.f32(delta, delta, beta)
                out = txl.local_scalar("float32", init=txl.float32(0.0))
                for i in range(ELEMS):
                    txl.ptx.fma.rn.f32(state[r * ELEMS + i], kk[i], delta, state[r * ELEMS + i])
                    txl.ptx.fma.rn.f32(out, state[r * ELEMS + i], qq[i], out)
                out_total = butterfly_sum(out)
                o = r * ELEMS
                txl.ptx.st.global_.v4.b32(S.ptr_to([n, t, h, first + r, k_start]),
                                          txl.reinterpret(state[o], ty="uint32"),
                                          txl.reinterpret(state[o + 1], ty="uint32"),
                                          txl.reinterpret(state[o + 2], ty="uint32"),
                                          txl.reinterpret(state[o + 3], ty="uint32"))
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.global_.b32(S.ptr_to([n, t, h, first + r, OUT]), txl.reinterpret(out_total, ty="uint32"))
