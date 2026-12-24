import math
import tirx_kernels.tirx_lite as txl

LN2 = 0.6931471805599453
LOG2E = 1.4426950408889634
INV_SQRT128 = 0.08838834764831845
FULL = 0xFFFFFFFF


def softplus_f32(d, x):
    txl.ptx.mul.f32(d, x, txl.float32(LOG2E))
    txl.ptx.ex2.approx.f32(d, d)
    txl.ptx.add.f32(d, txl.float32(1), d)
    txl.ptx.lg2.approx.f32(d, d)
    txl.ptx.mul.f32(d, d, txl.float32(LN2))


@txl.kernel()
def gdn_decode(
    Q: txl.Tensor((32, 16, 128), "bfloat16"),
    K: txl.Tensor((32, 16, 128), "bfloat16"),
    V: txl.Tensor((32, 16, 128), "bfloat16"),
    A: txl.Tensor((32, 16), "bfloat16"),
    B: txl.Tensor((32, 16), "bfloat16"),
    A_LOG: txl.Tensor((16,), "float32"),
    DT_BIAS: txl.Tensor((16,), "float32"),
    S: txl.Tensor((32, 16, 128, 132), "float32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=512, block=512))
    cid = txl.cta_id()
    n = (cid >> 4) & 31
    h = cid & 15
    t = txl.thread_id()
    v = t >> 2
    kc = t & 3

    pool = txl.smem_pool()
    QS = pool.alloc([128], "float32")
    KS = pool.alloc([128], "float32")
    UBUF = pool.alloc([512], "float32")
    OBUF = pool.alloc([512], "float32")
    uoff = v * 4 + kc

    with txl.if_(txl.warp_id() == 0), txl.then_():
        lane = txl.lane_id()
        k0 = lane * 4
        qj = [txl.local_scalar("uint16") for _ in range(4)]
        fj = [txl.local_scalar("float32") for _ in range(4)]
        kj = [txl.local_scalar("uint16") for _ in range(4)]
        fjj = [txl.local_scalar("float32") for _ in range(4)]
        for j in range(4):
            txl.ptx.ld.global_.b16(qj[j], Q.ptr_to([n, h, k0 + j]))
            txl.ptx.ld.global_.b16(kj[j], K.ptr_to([n, h, k0 + j]))
            txl.ptx.cvt.f32.bf16(fj[j], qj[j])
            txl.ptx.cvt.f32.bf16(fjj[j], kj[j])
        sq = txl.local_scalar("float32")
        sk = txl.local_scalar("float32")
        txl.ptx.mul.f32(sq, fj[0], fj[0])
        txl.ptx.fma.rn.f32(sq, fj[1], fj[1], sq)
        txl.ptx.fma.rn.f32(sq, fj[2], fj[2], sq)
        txl.ptx.fma.rn.f32(sq, fj[3], fj[3], sq)
        txl.ptx.mul.f32(sk, fjj[0], fjj[0])
        txl.ptx.fma.rn.f32(sk, fjj[1], fjj[1], sk)
        txl.ptx.fma.rn.f32(sk, fjj[2], fjj[2], sk)
        txl.ptx.fma.rn.f32(sk, fjj[3], fjj[3], sk)
        sh = txl.local_scalar("float32")
        for off in (16, 8, 4, 2, 1):
            txl.ptx.shfl_sync.bfly.b32(sh, sq, txl.uint32(off), txl.uint32(31), txl.uint32(FULL))
            txl.ptx.add.f32(sq, sq, sh)
            txl.ptx.shfl_sync.bfly.b32(sh, sk, txl.uint32(off), txl.uint32(31), txl.uint32(FULL))
            txl.ptx.add.f32(sk, sk, sh)
        qn = txl.local_scalar("float32")
        kn = txl.local_scalar("float32")
        txl.ptx.add.f32(qn, sq, txl.float32(1e-6))
        txl.ptx.rsqrt.approx.f32(qn, qn)
        txl.ptx.mul.f32(qn, qn, txl.float32(INV_SQRT128))
        txl.ptx.add.f32(kn, sk, txl.float32(1e-6))
        txl.ptx.rsqrt.approx.f32(kn, kn)
        for j in range(4):
            txl.ptx.mul.f32(sh, fj[j], qn)
            txl.ptx.st.shared.f32(QS.ptr_to([k0 + j]), sh)
            txl.ptx.mul.f32(sh, fjj[j], kn)
            txl.ptx.st.shared.f32(KS.ptr_to([k0 + j]), sh)

    aw = txl.local_scalar("uint16")
    bw = txl.local_scalar("uint16")
    xax = txl.local_scalar("float32")
    xbx = txl.local_scalar("float32")
    al = txl.local_scalar("float32")
    db = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(al, A_LOG.ptr_to([h]))
    txl.ptx.ld.global_.f32(db, DT_BIAS.ptr_to([h]))
    txl.ptx.ld.global_.b16(aw, A.ptr_to([n, h]))
    txl.ptx.ld.global_.b16(bw, B.ptr_to([n, h]))
    txl.ptx.cvt.f32.bf16(xax, aw)
    txl.ptx.cvt.f32.bf16(xbx, bw)
    txl.ptx.add.f32(xax, xax, db)
    softplus_f32(xax, xax)
    txl.ptx.mul.f32(al, al, txl.float32(LOG2E))
    txl.ptx.ex2.approx.f32(al, al)
    txl.ptx.mul.f32(al, al, xax)
    txl.ptx.neg.f32(al, al)
    txl.ptx.mul.f32(al, al, txl.float32(LOG2E))
    txl.ptx.ex2.approx.f32(al, al)
    txl.ptx.mul.f32(xbx, xbx, txl.float32(-LOG2E))
    txl.ptx.ex2.approx.f32(xbx, xbx)
    txl.ptx.add.f32(xbx, txl.float32(1), xbx)
    txl.ptx.rcp.approx.f32(xbx, xbx)

    txl.cuda.cta_sync()

    sv = [txl.local_scalar("float32") for _ in range(32)]
    kr = [txl.local_scalar("float32") for _ in range(32)]
    for j in range(8):
        base = 32 * kc + 4 * j
        txl.ptx.ld.global_.v4.f32(
            sv[4 * j], sv[4 * j + 1], sv[4 * j + 2], sv[4 * j + 3],
            S.ptr_to([n, h, v, base]),
        )
    for e in range(32):
        txl.ptx.mul.f32(sv[e], sv[e], al)
    kbase = 32 * kc
    ua = txl.local_scalar("float32")
    txl.ptx.add.f32(ua, txl.float32(0), txl.float32(0))
    for i in range(32):
        txl.ptx.ld.shared.f32(kr[i], KS.ptr_to([kbase + i]))
        txl.ptx.fma.rn.f32(ua, sv[i], kr[i], ua)
    txl.ptx.st.shared.f32(UBUF.ptr_to([uoff]), ua)

    txl.cuda.cta_sync()

    u0 = txl.local_scalar("float32")
    u1 = txl.local_scalar("float32")
    u2 = txl.local_scalar("float32")
    u3 = txl.local_scalar("float32")
    kbase4 = v * 4
    txl.ptx.ld.shared.f32(u0, UBUF.ptr_to([kbase4]))
    txl.ptx.ld.shared.f32(u1, UBUF.ptr_to([kbase4 + 1]))
    txl.ptx.ld.shared.f32(u2, UBUF.ptr_to([kbase4 + 2]))
    txl.ptx.ld.shared.f32(u3, UBUF.ptr_to([kbase4 + 3]))
    ut = txl.local_scalar("float32")
    txl.ptx.add.f32(ut, u0, u1)
    txl.ptx.add.f32(u0, u2, u3)
    txl.ptx.add.f32(ut, ut, u0)

    vw = txl.local_scalar("uint16")
    tv = txl.local_scalar("float32")
    dlt = txl.local_scalar("float32")
    txl.ptx.ld.global_.b16(vw, V.ptr_to([n, h, v]))
    txl.ptx.cvt.f32.bf16(tv, vw)
    txl.ptx.sub.f32(dlt, tv, ut)
    txl.ptx.mul.f32(dlt, dlt, xbx)

    for i in range(32):
        txl.ptx.fma.rn.f32(sv[i], dlt, kr[i], sv[i])
    oa = txl.local_scalar("float32")
    txl.ptx.add.f32(oa, txl.float32(0), txl.float32(0))
    for i in range(32):
        txl.ptx.ld.shared.f32(kr[i], QS.ptr_to([kbase + i]))
        txl.ptx.fma.rn.f32(oa, sv[i], kr[i], oa)
    txl.ptx.st.shared.f32(OBUF.ptr_to([uoff]), oa)

    txl.cuda.cta_sync()

    txl.ptx.ld.shared.f32(u0, OBUF.ptr_to([kbase4]))
    txl.ptx.ld.shared.f32(u1, OBUF.ptr_to([kbase4 + 1]))
    txl.ptx.ld.shared.f32(u2, OBUF.ptr_to([kbase4 + 2]))
    txl.ptx.ld.shared.f32(u3, OBUF.ptr_to([kbase4 + 3]))
    txl.ptx.add.f32(ut, u0, u1)
    txl.ptx.add.f32(u0, u2, u3)
    txl.ptx.add.f32(ut, ut, u0)

    txl.ptx.st.global_.f32(S.ptr_to([n, h, v, 128]), ut, pred=kc == 0)
    for j in range(8):
        base = 32 * kc + 4 * j
        txl.ptx.st.global_.v4.f32(S.ptr_to([n, h, v, base]), sv[4 * j], sv[4 * j + 1], sv[4 * j + 2], sv[4 * j + 3])
