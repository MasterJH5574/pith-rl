import tirx_kernels.tirx_lite as txl

_L2E = txl.float32(1.4426950408889634)
_QUARTER = txl.float32(0.0625)
_MASK16 = txl.uint32(0xFFFF0000)
_ROUNDADJ1 = txl.uint32(0x00007FFF)
_TWO = txl.float32(2.0)


def _f32(v):
    return txl.local_scalar("float32", init=v)


def _b16x2_to_f32x2(word):
    return (txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32"),
            txl.reinterpret(txl.bitwise_and(word, _MASK16), ty="float32"))


@txl.kernel()
def paged_gqa_decode(
    Q: txl.Tensor((16, 16, 256), "bfloat16"),
    K_CACHE: txl.Tensor((576, 64, 4, 256), "bfloat16"),
    V_CACHE: txl.Tensor((576, 64, 4, 256), "bfloat16"),
    PAGE_TABLE: txl.Tensor((16, 64), "int32"),
    KV_LEN: txl.Tensor((16,), "int32"),
    O: txl.Tensor((16, 16, 256), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=64, block=128))

    lane = txl.lane_id()
    bid = txl.cta_id()
    b = bid >> 2
    g = bid & 3
    h = (g << 2) + txl.warp_id()

    n = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(n, KV_LEN.ptr_to([b]))
    n_pg = (txl.cast(n, "uint32") + txl.uint32(63)) >> txl.uint32(6)

    qb = txl.alloc_local((4,), "uint32")
    src = Q.ptr_to([b, h, 0])
    txl.ptx.ld.global_.nc.v4.b32(qb[0], qb[1], qb[2], qb[3],
                                 txl.ptx.addr(src, 8 * lane * 2))
    q = []
    for i in range(4):
        lo, hi = _b16x2_to_f32x2(qb[i])
        q.append(lo)
        q.append(hi)

    o = [_f32(txl.float32(0.0)) for _ in range(8)]
    m = _f32(txl.reinterpret(txl.uint32(0xFF800000), ty="float32"))
    l = _f32(txl.float32(0.0))

    kb = txl.alloc_local((4,), "uint32")
    vb = txl.alloc_local((4,), "uint32")

    with txl.serial(n_pg) as p:
        pidx = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(pidx, PAGE_TABLE.ptr_to([b, p]))
        with txl.serial(64) as rr:
            row = (p << txl.uint32(6)) + txl.cast(rr, "uint32")
            with txl.if_(row < txl.cast(n, "uint32")), txl.then_():
                krow = K_CACHE.ptr_to([pidx, rr, g, 8 * lane])
                vrow = V_CACHE.ptr_to([pidx, rr, g, 8 * lane])
                txl.ptx.ld.global_.nc.v4.b32(kb[0], kb[1], kb[2], kb[3], txl.ptx.addr(krow, 0))
                acc = _f32(txl.float32(0.0))
                for k in range(8):
                    v = txl.local_scalar("float32")
                    lo, hi = _b16x2_to_f32x2(kb[k >> 1])
                    txl.assign(v, lo if (k & 1) == 0 else hi)
                    txl.ptx.fma.rn.f32(acc, q[k], v, acc)
                s = acc
                for off in (16, 8, 4, 2, 1):
                    t = txl.local_scalar("float32")
                    txl.ptx.shfl_sync.bfly.b32(t, s, txl.uint32(off), txl.uint32(31),
                                               txl.uint32(0xFFFFFFFF))
                    txl.ptx.add.rn.f32(s, s, t)
                txl.ptx.mul.rn.f32(s, s, _QUARTER)
                newm = _f32(txl.max(m, s))
                arga = _f32((txl.cast(m, "float32") - txl.cast(newm, "float32")) * _L2E)
                txl.ptx.ex2.approx.ftz.f32(arga, arga)
                txl.assign(m, txl.max(m, newm))
                argp = _f32((txl.cast(s, "float32") - txl.cast(newm, "float32")) * _L2E)
                p01 = _f32(txl.float32(0.0))
                txl.ptx.ex2.approx.ftz.f32(p01, argp)
                u = txl.reinterpret(p01, ty="uint32")
                ub = txl.bitwise_and(u, _MASK16)
                ulsb = (u >> txl.uint32(16)) & txl.uint32(1)
                pb = txl.reinterpret(ub + _ROUNDADJ1 + ulsb, ty="float32")
                for k in range(8):
                    txl.ptx.mul.rn.f32(o[k], o[k], arga)
                txl.ptx.mul.rn.f32(l, l, arga)
                txl.ptx.add.rn.f32(l, l, pb)
                txl.ptx.ld.global_.nc.v4.b32(vb[0], vb[1], vb[2], vb[3], txl.ptx.addr(vrow, 0))
                for k in range(8):
                    v = txl.local_scalar("float32")
                    lo, hi = _b16x2_to_f32x2(vb[k >> 1])
                    txl.assign(v, lo if (k & 1) == 0 else hi)
                    txl.ptx.fma.rn.f32(o[k], pb, v, o[k])

    r = _f32(txl.float32(0.0))
    txl.ptx.rcp.approx.ftz.f32(r, l)
    err = _f32(txl.float32(0.0))
    txl.ptx.mul.rn.f32(err, l, r)
    txl.ptx.sub.rn.f32(err, _TWO, err)
    txl.ptx.mul.rn.f32(r, r, err)
    out = txl.alloc_local((4,), "uint32")
    for k in range(8):
        txl.ptx.mul.rn.f32(o[k], o[k], r)
    for w in range(4):
        txl.ptx.cvt.rn.bf16x2.f32(out[w], o[w * 2 + 1], o[w * 2])
    txl.ptx.st.global_.v4.b32(O.ptr_to([b, h, 8 * lane]), out[0], out[1], out[2], out[3])
