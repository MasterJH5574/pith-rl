import tirx_kernels.tirx_lite as txl

VN = 7
MSLOT = 0
RSLOT = 7168
DM2 = 8192
C0S = 10240
C1S = 17408
C2S = 24576
TOT = 31744


def _unpair(u, d_lo, d_hi):
    a = txl.local_scalar("uint32")
    b = txl.local_scalar("uint32")
    txl.ptx.and_.b32(a, u, txl.uint32(0xFFFF0000))
    txl.ptx.shl.b32(b, u, txl.uint32(16))
    txl.assign(d_lo, txl.reinterpret(b, ty=txl.float32))
    txl.assign(d_hi, txl.reinterpret(a, ty=txl.float32))


def _warp_sum(vals):
    for off in (16, 8, 4, 2, 1):
        for v in vals:
            u = txl.local_scalar("float32")
            txl.ptx.shfl_sync.bfly.b32(u, v, txl.uint32(off), txl.uint32(31),
                                       txl.uint32(0xFFFFFFFF))
            txl.ptx.add.f32(v, v, u)


def _bsum(sh, base, vals):
    n = len(vals)
    _warp_sum(vals)
    with txl.if_(txl.lane_id() == 0), txl.then_():
        for i in range(n):
            txl.ptx.st.shared.f32(sh.ptr_to([base + txl.warp_id() * n + i]), vals[i])
    txl.cuda.cta_sync()
    out = []
    for i in range(n):
        acc = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(acc, sh.ptr_to([base + i]))
        for j in range(1, 4):
            u = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(u, sh.ptr_to([base + j * n + i]))
            txl.ptx.add.f32(acc, acc, u)
        out.append(acc)
    return out


def _pack8(dst4, src8):
    for j in range(4):
        txl.ptx.cvt.rn.bf16x2.f32(dst4[j], src8[2 * j + 1], src8[2 * j])


@txl.kernel()
def attention_residual(
    prefix: txl.Tensor((2048, 7168), "bfloat16"),
    delta: txl.Tensor((2048, 7168), "bfloat16"),
    blocks: txl.Tensor((2048, 2, 7168), "bfloat16"),
    norm_w: txl.Tensor((7168,), "bfloat16"),
    qk_w: txl.Tensor((7168,), "bfloat16"),
    out_w: txl.Tensor((7168,), "bfloat16"),
    out: txl.Tensor((2, 2048, 7168), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=2048, block=128))
    t = txl.cta_id()
    tid = txl.thread_id()

    pf = prefix.view(-1)
    de = delta.view(-1)
    bax = blocks.view(-1)
    nw = norm_w.view(-1)
    qk = qk_w.view(-1)
    ow = out_w.view(-1)
    o0 = out.view(-1)
    o1 = out.view(-1)

    pool = txl.smem_pool()
    sh = pool.alloc([TOT], "float32")

    ab = txl.alloc_local([24], "uint32")
    p8 = txl.alloc_local([8], "float32")
    x8 = txl.alloc_local([8], "float32")
    y8 = txl.alloc_local([8], "float32")
    w8 = txl.alloc_local([8], "float32")
    z8 = txl.alloc_local([8], "float32")
    q8 = txl.alloc_local([8], "float32")
    owl = txl.alloc_local([8], "float32")
    od = txl.alloc_local([4], "uint32")

    ln2e = txl.float32(1.4426950408889634)
    invn = txl.float32(1.0 / 7168.0)
    eps = txl.float32(1e-5)

    dq0 = txl.local_scalar("float32", 0.0)
    dq1 = txl.local_scalar("float32", 0.0)
    dq2 = txl.local_scalar("float32", 0.0)
    ds0 = txl.local_scalar("float32", 0.0)
    ds1 = txl.local_scalar("float32", 0.0)
    ds2 = txl.local_scalar("float32", 0.0)

    row = t * 7168
    brow = 2 * t * 7168

    with txl.serial(VN) as v:
        idx = row + (v * 128 + tid) * 8
        w8g = (v * 128 + tid) * 8
        koff = w8g
        txl.ptx.ld.global_.v4.b32(ab[0], ab[1], ab[2], ab[3], pf.ptr_to([idx]))
        txl.ptx.ld.global_.v4.b32(ab[4], ab[5], ab[6], ab[7], de.ptr_to([idx]))
        txl.ptx.ld.global_.v4.b32(ab[8], ab[9], ab[10], ab[11], bax.ptr_to([brow + koff]))
        txl.ptx.ld.global_.v4.b32(ab[12], ab[13], ab[14], ab[15], bax.ptr_to([brow + 7168 + koff]))
        txl.ptx.ld.global_.v4.b32(ab[16], ab[17], ab[18], ab[19], nw.ptr_to([w8g]))
        txl.ptx.ld.global_.v4.b32(ab[20], ab[21], ab[22], ab[23], qk.ptr_to([w8g]))

        for k in range(4):
            _unpair(ab[k], p8[2 * k], p8[2 * k + 1])
            _unpair(ab[4 + k], y8[2 * k], y8[2 * k + 1])
            txl.ptx.add.f32(p8[2 * k], p8[2 * k], y8[2 * k])
            txl.ptx.add.f32(p8[2 * k + 1], p8[2 * k + 1], y8[2 * k + 1])

        for k in range(4):
            _unpair(ab[8 + k], x8[2 * k], x8[2 * k + 1])
            _unpair(ab[12 + k], w8[2 * k], w8[2 * k + 1])
            _unpair(ab[16 + k], z8[2 * k], z8[2 * k + 1])
            _unpair(ab[20 + k], q8[2 * k], q8[2 * k + 1])

        _pack8(od, p8)
        txl.ptx.st.global_.v4.b32(o0.ptr_to([idx]), od[0], od[1], od[2], od[3])

        for k in range(4):
            _unpair(od[k], p8[2 * k], p8[2 * k + 1])

        for k in range(8):
            off = (v * 128 + tid) * 8 + k
            w = txl.local_scalar("float32")
            txl.ptx.mul.f32(w, z8[k], q8[k])
            txl.ptx.fma.rn.f32(dq0, x8[k], w, dq0)
            txl.ptx.fma.rn.f32(ds0, x8[k], x8[k], ds0)
            txl.ptx.fma.rn.f32(dq1, w8[k], w, dq1)
            txl.ptx.fma.rn.f32(ds1, w8[k], w8[k], ds1)
            txl.ptx.fma.rn.f32(dq2, p8[k], w, dq2)
            txl.ptx.fma.rn.f32(ds2, p8[k], p8[k], ds2)
            txl.ptx.st.shared.f32(sh.ptr_to([C0S + off]), x8[k])
            txl.ptx.st.shared.f32(sh.ptr_to([C1S + off]), w8[k])
            txl.ptx.st.shared.f32(sh.ptr_to([C2S + off]), p8[k])

    tots = _bsum(sh, RSLOT, [dq0, dq1, dq2, ds0, ds1, ds2])
    dot = tots[0:3]
    sq = tots[3:6]

    s = []
    for i in range(3):
        m = txl.local_scalar("float32")
        txl.ptx.mul.f32(m, sq[i], invn)
        txl.ptx.add.f32(m, m, eps)
        r = txl.local_scalar("float32")
        txl.ptx.rsqrt.approx.f32(r, m)
        sv = txl.local_scalar("float32")
        txl.ptx.mul.f32(sv, dot[i], r)
        s.append(sv)

    smax = txl.max(txl.max(s[0], s[1]), s[2])
    e = []
    for i in range(3):
        d = txl.local_scalar("float32")
        txl.ptx.sub.f32(d, s[i], smax)
        txl.ptx.mul.f32(d, d, ln2e)
        ev = txl.local_scalar("float32")
        txl.ptx.ex2.approx.ftz.f32(ev, d)
        e.append(ev)
    esum = txl.local_scalar("float32")
    txl.ptx.add.f32(esum, e[0], e[1])
    txl.ptx.add.f32(esum, esum, e[2])
    er = txl.local_scalar("float32")
    txl.ptx.rcp.approx.f32(er, esum)
    qa = [txl.local_scalar("float32") for _ in range(3)]
    for i in range(3):
        txl.ptx.mul.f32(qa[i], e[i], er)

    dm = txl.local_scalar("float32", 0.0)
    with txl.serial(VN) as v:
        idx = row + (v * 128 + tid) * 8
        w8g = (v * 128 + tid) * 8
        txl.ptx.ld.global_.v4.b32(ab[0], ab[1], ab[2], ab[3], ow.ptr_to([w8g]))

        for k in range(4):
            _unpair(ab[k], owl[2 * k], owl[2 * k + 1])

        for k in range(8):
            off = (v * 128 + tid) * 8 + k
            a0 = txl.local_scalar("float32")
            a1 = txl.local_scalar("float32")
            a2 = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(a0, sh.ptr_to([C0S + off]))
            txl.ptx.ld.shared.f32(a1, sh.ptr_to([C1S + off]))
            txl.ptx.ld.shared.f32(a2, sh.ptr_to([C2S + off]))
            mv = txl.local_scalar("float32")
            txl.ptx.mul.f32(mv, qa[0], a0)
            txl.ptx.fma.rn.f32(mv, qa[1], a1, mv)
            txl.ptx.fma.rn.f32(mv, qa[2], a2, mv)
            txl.ptx.fma.rn.f32(dm, mv, mv, dm)
            ov = txl.local_scalar("float32")
            txl.ptx.mul.f32(ov, mv, owl[k])
            txl.ptx.st.shared.f32(sh.ptr_to([MSLOT + off]), ov)

    dmt = _bsum(sh, DM2, [dm])[0]
    ms = txl.local_scalar("float32")
    txl.ptx.mul.f32(ms, dmt, invn)
    txl.ptx.add.f32(ms, ms, eps)
    sc = txl.local_scalar("float32")
    txl.ptx.rsqrt.approx.f32(sc, ms)

    with txl.serial(VN) as v:
        idx = row + (v * 128 + tid) * 8
        for k in range(8):
            mv = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(mv, sh.ptr_to([MSLOT + (v * 128 + tid) * 8 + k]))
            txl.ptx.mul.f32(mv, mv, sc)
            txl.assign(p8[k], mv)
        _pack8(od, p8)
        txl.ptx.st.global_.v4.b32(o1.ptr_to([2048 * 7168 + idx]), od[0], od[1], od[2], od[3])
