import tirx_kernels.tirx_lite as txl

NT = 32768
NE = 256
LOG2E = 1.4426950408889634
NEGINF = float("-inf")


@txl.kernel()
def moe_routing(
    LOGITS: txl.Tensor((NT, NE), "float32"),
    BIAS: txl.Tensor((NE,), "float32"),
    OUT: txl.Tensor((NT, 2, 8), "int32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=NT // 256, block=256))
    t = txl.cta_id() * 256 + txl.thread_id()

    def sigmoid(x, m):
        txl.ptx.mul.f32(m, x, txl.float32(-LOG2E))
        txl.ptx.ex2.approx.ftz.f32(m, m)
        txl.ptx.add.f32(m, m, txl.float32(1.0))
        txl.ptx.rcp.approx.f32(m, m)

    c0 = txl.local_scalar("float32", init=NEGINF)
    c1 = txl.local_scalar("float32", init=NEGINF)
    gs = txl.alloc_local((8,), "float32")
    with txl.serial(8) as g:
        with txl.serial(8) as j:
            lv = txl.alloc_local((4,), "float32")
            bv = txl.alloc_local((4,), "float32")
            base = 32 * g + 4 * j
            txl.ptx.ld.global_.v4.f32(lv[0], lv[1], lv[2], lv[3], LOGITS.ptr_to([t, base]))
            txl.ptx.ld.global_.v4.f32(bv[0], bv[1], bv[2], bv[3], BIAS.ptr_to([base]))
            for i in range(4):
                sigmoid(lv[i], lv[i])
                txl.ptx.add.f32(lv[i], lv[i], bv[i])
                lo = txl.min(c0, lv[i])
                txl.assign(c1, txl.max(c1, lo))
                txl.assign(c0, txl.max(c0, lv[i]))
        txl.assign(gs[g], c0 + c1)
        txl.assign(c0, NEGINF)
        txl.assign(c1, NEGINF)

    selS = txl.alloc_local((4,), "float32")
    selG = txl.alloc_local((4,), "int32")
    for k in range(4):
        txl.assign(selS[k], NEGINF)
        txl.assign(selG[k], -1)
    with txl.serial(8) as gi:
        pos = txl.local_scalar("int32", init=8)
        with txl.serial(4) as jj:
            k = 3 - jj
            pref = (gs[gi] > selS[k]) | txl.and_(gs[gi] == selS[k], gi < selG[k])
            txl.assign(pos, txl.select(pref, txl.int32(k), pos))
        with txl.serial(3) as k:
            kk = 3 - k
            with txl.if_(pos < kk), txl.then_():
                txl.assign(selS[kk], selS[kk - 1])
                txl.assign(selG[kk], selG[kk - 1])
        with txl.if_(pos <= 3), txl.then_():
            txl.assign(selS[pos], gs[gi])
            txl.assign(selG[pos], gi)

    bs = txl.alloc_local((8,), "float32")
    be = txl.alloc_local((8,), "int32")
    for k in range(8):
        txl.assign(bs[k], NEGINF)
        txl.assign(be[k], -1)
    with txl.serial(4) as si:
        gp = selG[si]
        with txl.serial(8) as j:
            lv = txl.alloc_local((4,), "float32")
            bv = txl.alloc_local((4,), "float32")
            base = gp * 32 + 4 * j
            txl.ptx.ld.global_.v4.f32(lv[0], lv[1], lv[2], lv[3], LOGITS.ptr_to([t, base]))
            txl.ptx.ld.global_.v4.f32(bv[0], bv[1], bv[2], bv[3], BIAS.ptr_to([base]))
            for i in range(4):
                e = base + i
                sigmoid(lv[i], lv[i])
                txl.ptx.add.f32(lv[i], lv[i], bv[i])
                ce = lv[i]
                pos = txl.local_scalar("int32", init=8)
                with txl.serial(8) as k:
                    k2 = 7 - k
                    pref = (ce > bs[k2]) | txl.and_(ce == bs[k2], e < be[k2])
                    txl.assign(pos, txl.select(pref, txl.int32(k2), pos))
                with txl.serial(7) as k:
                    kk = 7 - k
                    with txl.if_(pos < kk), txl.then_():
                        txl.assign(bs[kk], bs[kk - 1])
                        txl.assign(be[kk], be[kk - 1])
                with txl.if_(pos <= 7), txl.then_():
                    txl.assign(bs[pos], ce)
                    txl.assign(be[pos], e)

    psum = txl.local_scalar("float32", init=0.0)
    pl = txl.alloc_local((8,), "float32")
    for k in range(8):
        txl.ptx.ld.global_.f32(pl[k], LOGITS.ptr_to([t, be[k]]))
    for k in range(8):
        sigmoid(pl[k], pl[k])
        txl.ptx.add.f32(psum, psum, pl[k])
    inv = txl.local_scalar("float32")
    txl.ptx.rcp.approx.f32(inv, psum)
    wl = txl.alloc_local((8,), "int32")
    for k in range(8):
        wx = txl.local_scalar("float32")
        txl.ptx.mul.f32(wx, pl[k], txl.float32(2.5))
        txl.ptx.mul.f32(wx, wx, inv)
        txl.assign(wl[k], txl.reinterpret(wx, ty="int32"))

    for m in range(2):
        txl.ptx.st.global_.v4.b32(
            OUT.ptr_to([t, 0, 4 * m]), be[4 * m + 0], be[4 * m + 1], be[4 * m + 2], be[4 * m + 3])
        txl.ptx.st.global_.v4.b32(
            OUT.ptr_to([t, 1, 4 * m]), wl[4 * m + 0], wl[4 * m + 1], wl[4 * m + 2], wl[4 * m + 3])
