import tirx_kernels.tirx_lite as txl

NSEQ = 32
NHEAD = 16
DIM = 128
STRIDE = 132
CTAS = (NSEQ * NHEAD) // 4
WARPS_PER_CTA = 4
THREADS = WARPS_PER_CTA * 32
DEPTH = 4
ROWS = DIM
INV_SQRT128 = 0.08838834764831845
EPS = 1e-6


def warp_bfly_add(x):
    for off in (16, 8, 4, 2, 1):
        y = txl.local_scalar("float32")
        txl.ptx.shfl_sync.bfly.b32(y, x, txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.ptx.add.f32(x, x, y)
    return x


@txl.kernel()
def gdn_decode(
    Q: txl.Tensor((NSEQ, NHEAD, DIM), "bfloat16"),
    K: txl.Tensor((NSEQ, NHEAD, DIM), "bfloat16"),
    V: txl.Tensor((NSEQ, NHEAD, DIM), "bfloat16"),
    A: txl.Tensor((NSEQ, NHEAD), "bfloat16"),
    B: txl.Tensor((NSEQ, NHEAD), "bfloat16"),
    A_LOG: txl.Tensor((NHEAD,), "float32"),
    DT_BIAS: txl.Tensor((NHEAD,), "float32"),
    S: txl.Tensor((NSEQ, NHEAD, DIM, STRIDE), "float32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=CTAS, block=THREADS))

    c = txl.cta_id()
    t = txl.thread_id()
    w = t >> 5
    lane = t & 31
    p = 4 * c + w
    h = p & 15
    n = p >> 4

    Q32 = Q.view(-1).view("uint32")
    K32 = K.view(-1).view("uint32")
    Vf = V.view(-1)
    Sf = S.view(-1)

    q4 = [txl.local_scalar("float32") for _ in range(4)]
    k4 = [txl.local_scalar("float32") for _ in range(4)]
    qn = [txl.local_scalar("float32") for _ in range(4)]
    kn = [txl.local_scalar("float32") for _ in range(4)]
    wg = [txl.local_scalar("float32") for _ in range(4)]
    qp = txl.local_scalar("float32", txl.float32(0.0))
    kp = txl.local_scalar("float32", txl.float32(0.0))

    for r in range(2):
        q16 = txl.local_scalar("uint32")
        k16 = txl.local_scalar("uint32")
        txl.ptx.ld.global_.u32(q16, Q32.ptr_to([p * 64 + 2 * lane + r]))
        txl.ptx.ld.global_.u32(k16, K32.ptr_to([p * 64 + 2 * lane + r]))
        for bb in range(2):
            hl = txl.local_scalar("float32")
            hh = txl.local_scalar("float32")
            txl.ptx.cvt.f32.bf16(hl, txl.cast(q16, "uint16"))
            txl.ptx.cvt.f32.bf16(hh, txl.cast(q16 >> 16, "uint16"))
            txl.assign(q4[2 * r + bb], hl if bb == 0 else hh)
            txl.ptx.fma.rn.f32(qp, q4[2 * r + bb], q4[2 * r + bb], qp)
            hl2 = txl.local_scalar("float32")
            hh2 = txl.local_scalar("float32")
            txl.ptx.cvt.f32.bf16(hl2, txl.cast(k16, "uint16"))
            txl.ptx.cvt.f32.bf16(hh2, txl.cast(k16 >> 16, "uint16"))
            txl.assign(k4[2 * r + bb], hl2 if bb == 0 else hh2)
            txl.ptx.fma.rn.f32(kp, k4[2 * r + bb], k4[2 * r + bb], kp)

    warp_bfly_add(qp)
    warp_bfly_add(kp)

    a16 = txl.local_scalar("uint16")
    b16 = txl.local_scalar("uint16")
    al = txl.local_scalar("float32")
    db = txl.local_scalar("float32")
    fa = txl.local_scalar("float32")
    fb = txl.local_scalar("float32")
    txl.ptx.ld.global_.b16(a16, A.ptr_to([n, h]))
    txl.ptx.ld.global_.b16(b16, B.ptr_to([n, h]))
    txl.ptx.ld.global_.f32(al, A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.f32(db, DT_BIAS.ptr_to([h]))
    txl.ptx.cvt.f32.bf16(fa, a16)
    txl.ptx.cvt.f32.bf16(fb, b16)
    x = fa + db
    ev = txl.exp(x)
    sp = txl.Select(x > txl.float32(20.0), x + txl.log1p(txl.exp(-x)), txl.log1p(ev))
    g = txl.exp(-txl.exp(al) * sp)
    beta = txl.sigmoid(fb)

    nq = txl.rsqrt(qp + txl.float32(EPS)) * txl.float32(INV_SQRT128)
    nk = txl.rsqrt(kp + txl.float32(EPS))

    for j in range(4):
        txl.assign(qn[j], q4[j] * nq)
        txl.assign(kn[j], k4[j] * nk)
        txl.assign(wg[j], kn[j] * g)

    kip = txl.local_scalar("float32", txl.float32(0.0))
    for j in range(4):
        txl.ptx.fma.rn.f32(kip, kn[j], qn[j], kip)
    warp_bfly_add(kip)

    base = p * (DIM * STRIDE)
    a = txl.alloc_local([DEPTH * 4], "float32")
    for r in range(DEPTH):
        off = base + r * STRIDE + 4 * lane
        txl.ptx.ld.global_.v4.f32(a[4 * r], a[4 * r + 1], a[4 * r + 2], a[4 * r + 3], Sf.ptr_to([off]))

    with txl.serial(ROWS) as j:
        s4 = (j & 3) * 4
        pu = txl.local_scalar("float32", txl.float32(0.0))
        pqu = txl.local_scalar("float32", txl.float32(0.0))
        for jc in range(4):
            txl.ptx.fma.rn.f32(pu, a[s4 + jc], wg[jc], pu)
            txl.ptx.fma.rn.f32(pqu, a[s4 + jc], qn[jc], pqu)
        warp_bfly_add(pu)
        warp_bfly_add(pqu)
        v16 = txl.local_scalar("uint16")
        vf = txl.local_scalar("float32")
        bu = txl.local_scalar("float32")
        om = txl.local_scalar("float32")
        txl.ptx.ld.global_.b16(v16, Vf.ptr_to([p * DIM + j]))
        txl.ptx.cvt.f32.bf16(vf, v16)
        txl.ptx.sub.f32(bu, vf, pu)
        txl.ptx.mul.f32(bu, bu, beta)
        for jc in range(4):
            m = txl.local_scalar("float32")
            txl.ptx.mul.f32(m, bu, kn[jc])
            txl.ptx.fma.rn.f32(a[s4 + jc], g, a[s4 + jc], m)
        txl.ptx.mul.f32(om, bu, kip)
        txl.ptx.fma.rn.f32(om, g, pqu, om)
        off = base + j * STRIDE + 4 * lane
        txl.ptx.st.global_.v4.f32(Sf.ptr_to([off]), a[s4], a[s4 + 1], a[s4 + 2], a[s4 + 3])
        txl.ptx.st.global_.f32(Sf.ptr_to([base + j * STRIDE + 128]), om, pred=(lane == 0))
        with txl.if_(j + DEPTH < ROWS), txl.then_():
            offn = base + (j + DEPTH) * STRIDE + 4 * lane
            txl.ptx.ld.global_.v4.f32(
                a[s4], a[s4 + 1], a[s4 + 2], a[s4 + 3], Sf.ptr_to([offn]))
