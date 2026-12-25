import math
import tirx_kernels.tirx_lite as txl

T = 32768
NPB = 8
GRID = T // NPB
MASK32 = 0xFFFFFFFF
NG = txl.float32(-3.4028234663852886e38)


@txl.kernel()
def moe_routing(logits: txl.Tensor((T, 256), "float32"),
                bias: txl.Tensor((256,), "float32"),
                out: txl.Tensor((T, 2, 8), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=NPB * 32))
    t = txl.cast(txl.cta_id(), "int32") * NPB + (txl.thread_id() // 32)
    tl = txl.thread_id() % 32
    lu = txl.cast(tl, "uint32")

    def shf(d, a, b):
        txl.ptx.shfl_sync.bfly.b32(d, a, txl.uint32(b), txl.uint32(31), txl.uint32(MASK32))

    def shfb(sv):
        for off in (16, 8, 4, 2, 1):
            c = txl.local_scalar("float32")
            shf(c, sv, off)
            txl.ptx.add.f32(sv, sv, c)

    def red(v, idd):
        for off in (16, 8, 4, 2, 1):
            c = txl.local_scalar("float32")
            c2 = txl.local_scalar("uint32")
            shf(c, v, off)
            shf(c2, idd, off)
            with txl.if_((c > v) | ((c == v) & (c2 < idd))), txl.then_():
                txl.assign(v, c)
                txl.assign(idd, c2)

    SV = txl.alloc_local([8], "float32")
    PV = txl.alloc_local([8], "float32")
    SCR = txl.alloc_local([8], "float32")
    GL = txl.alloc_local([4], "uint32")

    hk0 = txl.local_scalar("uint32")
    hk1 = txl.local_scalar("uint32")
    hk2 = txl.local_scalar("uint32")
    hk3 = txl.local_scalar("uint32")
    txl.assign(hk0, txl.uint32(0))
    txl.assign(hk1, txl.uint32(0))
    txl.assign(hk2, txl.uint32(0))
    txl.assign(hk3, txl.uint32(0))
    myb = txl.local_scalar("uint32")
    txl.ptx.shl.b32(myb, txl.uint32(1), lu)

    # ---- stage 1: per group g (serial): s = sigmoid + bias on lane, group top-2 ----
    with txl.serial(8) as g:
        eg = txl.cast(g, "uint32")
        e = txl.local_scalar("uint32")
        txl.ptx.shl.b32(e, eg, txl.uint32(5))
        txl.ptx.or_.b32(e, e, lu)
        ei = txl.cast(e, "int32")
        x = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(x, logits.ptr_to([t, ei]))
        b = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(b, bias.ptr_to([ei]))
        y = txl.local_scalar("float32")
        txl.ptx.mul.f32(y, x, txl.float32(-1.4426950408889634))
        p = txl.local_scalar("float32")
        txl.ptx.ex2.approx.ftz.f32(p, y)
        txl.ptx.add.f32(p, p, txl.float32(1.0))
        txl.ptx.rcp.approx.ftz.f32(p, p)
        s = txl.local_scalar("float32")
        txl.ptx.add.f32(s, p, b)
        txl.ptx.st.local_.f32(SV.ptr_to([g]), s)
        txl.ptx.st.local_.f32(PV.ptr_to([g]), p)
        mv = txl.local_scalar("float32")
        ml = txl.local_scalar("uint32")
        txl.assign(mv, s)
        txl.assign(ml, lu)
        red(mv, ml)
        n0 = txl.local_scalar("float32")
        txl.assign(n0, txl.Select(ml == lu, NG, s))
        red(n0, ml)
        sm = txl.local_scalar("float32")
        txl.ptx.add.f32(sm, mv, n0)
        txl.ptx.st.local_.f32(SCR.ptr_to([g]), sm)

    # ---- stage 2: top-4 group scores -> GL ----
    xm = txl.local_scalar("uint32")
    txl.assign(xm, txl.uint32(0))
    vs = txl.local_scalar("float32")
    mxk = txl.local_scalar("uint32")
    txl.assign(vs, NG)
    txl.assign(mxk, txl.uint32(8))
    with txl.serial(4) as r:
        with txl.serial(8) as k:
            klu = txl.cast(k, "uint32")
            kc = txl.local_scalar("float32")
            txl.ptx.ld.local_.f32(kc, SCR.ptr_to([k]))
            kb = txl.local_scalar("uint32")
            txl.ptx.and_.b32(kb, xm, txl.uint32(1 << k))
            with txl.if_(((kc > vs) | ((kc == vs) & (klu < mxk))) & (kb == txl.uint32(0))), txl.then_():
                txl.assign(vs, kc)
                txl.assign(mxk, klu)
        bim = txl.local_scalar("uint32")
        txl.ptx.shl.b32(bim, txl.uint32(1), mxk)
        xob = txl.local_scalar("uint32")
        txl.ptx.or_.b32(xob, xm, bim)
        txl.assign(xm, xob)
        txl.ptx.st.local_.u32(GL.ptr_to([r]), mxk)
        txl.assign(vs, NG)
        txl.assign(mxk, txl.uint32(8))

    gl0 = txl.local_scalar("uint32")
    gl1 = txl.local_scalar("uint32")
    gl2 = txl.local_scalar("uint32")
    gl3 = txl.local_scalar("uint32")
    txl.ptx.ld.local_.u32(gl0, GL.ptr_to([0]))
    txl.ptx.ld.local_.u32(gl1, GL.ptr_to([1]))
    txl.ptx.ld.local_.u32(gl2, GL.ptr_to([2]))
    txl.ptx.ld.local_.u32(gl3, GL.ptr_to([3]))

    me = txl.local_scalar("uint32")
    txl.assign(me, txl.uint32(0))
    mp = txl.local_scalar("float32")
    txl.assign(mp, txl.float32(0.0))
    sump = txl.local_scalar("float32")
    txl.assign(sump, txl.float32(0.0))

    # ---- stage 3: 8 picks ----
    HKM = txl.alloc_local([4], "uint32")
    PARR = txl.alloc_local([8], "float32")
    hz = txl.local_scalar("uint32")
    txl.assign(hz, txl.uint32(0))
    for j in range(4):
        txl.ptx.st.local_.u32(HKM.ptr_to([j]), hz)
    lv = txl.local_scalar("float32")
    le = txl.local_scalar("uint32")
    pcs0 = txl.local_scalar("float32")
    pcs1 = txl.local_scalar("float32")
    pcs2 = txl.local_scalar("float32")
    pcs3 = txl.local_scalar("float32")
    pcand = txl.local_scalar("float32")
    with txl.serial(8) as q:
        txl.assign(lv, NG)
        txl.assign(le, txl.uint32(0))
        with txl.serial(4) as j:
            gj = txl.local_scalar("uint32")
            txl.ptx.ld.local_.u32(gj, GL.ptr_to([j]))
            av = txl.local_scalar("float32")
            txl.ptx.ld.local_.f32(av, SV.ptr_to([gj]))
            tkm = txl.local_scalar("uint32")
            txl.ptx.ld.local_.u32(tkm, HKM.ptr_to([j]))
            tmb = txl.local_scalar("uint32")
            txl.ptx.and_.b32(tmb, tkm, myb)
            ejs = txl.local_scalar("uint32")
            txl.ptx.shl.b32(ejs, gj, txl.uint32(5))
            txl.ptx.or_.b32(ejs, ejs, lu)
            with txl.if_(((av > lv) | ((av == lv) & (ejs < le))) & (tmb == txl.uint32(0))), txl.then_():
                txl.assign(lv, av)
                txl.assign(le, ejs)
        red(lv, le)
        ggg = txl.local_scalar("uint32")
        txl.ptx.shr.b32(ggg, le, txl.uint32(5))
        lll = txl.local_scalar("uint32")
        txl.ptx.and_.b32(lll, le, txl.uint32(31))
        btn = txl.local_scalar("uint32")
        txl.ptx.shl.b32(btn, txl.uint32(1), lll)
        glvs = (gl0, gl1, gl2, gl3)
        for j in range(4):
            hkmj = txl.local_scalar("uint32")
            txl.ptx.ld.local_.u32(hkmj, HKM.ptr_to([j]))
            nor = txl.local_scalar("uint32")
            txl.ptx.or_.b32(nor, hkmj, btn)
            with txl.if_(glvs[j] == ggg), txl.then_():
                txl.ptx.st.local_.u32(HKM.ptr_to([j]), nor)
        txl.ptx.ld.local_.f32(pcs0, PV.ptr_to([gl0]))
        txl.ptx.ld.local_.f32(pcs1, PV.ptr_to([gl1]))
        txl.ptx.ld.local_.f32(pcs2, PV.ptr_to([gl2]))
        txl.ptx.ld.local_.f32(pcs3, PV.ptr_to([gl3]))
        txl.assign(pcand, pcs0)
        with txl.if_(gl1 == ggg), txl.then_():
            txl.assign(pcand, pcs1)
        with txl.if_(gl2 == ggg), txl.then_():
            txl.assign(pcand, pcs2)
        with txl.if_(gl3 == ggg), txl.then_():
            txl.assign(pcand, pcs3)
        ws2 = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.idx.b32(ws2, txl.reinterpret(pcand, ty=txl.uint32), lll, txl.uint32(31), txl.uint32(MASK32))
        txl.assign(pcand, txl.reinterpret(ws2, ty=txl.float32))
        txl.ptx.st.local_.f32(PARR.ptr_to([q]), pcand)
        qq = txl.local_scalar("uint32")
        txl.assign(qq, txl.cast(q, "uint32"))
        with txl.if_(qq == lu), txl.then_():
            txl.assign(me, le)
    a0 = txl.local_scalar("float32")
    txl.ptx.ld.local_.f32(a0, PARR.ptr_to([0]))
    acc = a0
    for j in range(1, 8):
        pk = txl.local_scalar("float32")
        txl.ptx.ld.local_.f32(pk, PARR.ptr_to([j]))
        txl.ptx.add.f32(acc, acc, pk)
    low = txl.cast(tl, "int32")
    for i in range(8):
        parr = txl.local_scalar("float32")
        txl.ptx.ld.local_.f32(parr, PARR.ptr_to([i]))
        w1 = txl.local_scalar("float32")
        txl.ptx.mul.f32(w1, txl.float32(2.5), parr)
        w2 = txl.local_scalar("float32")
        txl.ptx.div.rn.f32(w2, w1, acc)
        with txl.if_(low == i), txl.then_():
            txl.ptx.st.global_.u32(out.ptr_to([t, 0, i]), me)
            txl.ptx.st.global_.u32(out.ptr_to([t, 1, i]), txl.reinterpret(w2, ty=txl.uint32))
