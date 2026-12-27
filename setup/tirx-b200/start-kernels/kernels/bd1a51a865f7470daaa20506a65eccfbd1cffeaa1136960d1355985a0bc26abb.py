import math
import tirx_kernels.tirx_lite as txl

F2 = math.log2(math.e) / math.sqrt(128)


@txl.kernel()
def paged_gqa_decode(
    Q: txl.Tensor((64, 32, 128), "bfloat16"),
    KC: txl.Tensor((2176, 16, 8, 128), "bfloat16"),
    VC: txl.Tensor((2176, 16, 8, 128), "bfloat16"),
    PT: txl.Tensor((64, 128), "int32"),
    KL: txl.Tensor((64,), "int32"),
    O: txl.Tensor((64, 32, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=512, block=128))
    cta = txl.cta_id()
    b = cta // 8
    g = cta % 8
    t = txl.thread_id()
    q = t // 32
    h = g * 4 + q
    lane = t % 32
    d0 = lane * 4

    n = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(n, KL.ptr_to([b]))

    qa = txl.alloc_local([2], "uint32")
    txl.ptx.ld.global_.v2.b32(qa[0], qa[1], Q.ptr_to([b, h, d0]))
    sh = txl.local_scalar("uint32")
    q0 = txl.local_scalar("float32")
    q1 = txl.local_scalar("float32")
    q2 = txl.local_scalar("float32")
    q3 = txl.local_scalar("float32")
    txl.ptx.shl.b32(sh, qa[0], txl.uint32(16))
    txl.ptx.mov.f32(q0, txl.reinterpret(sh, ty=txl.float32))
    txl.ptx.and_.b32(sh, qa[0], txl.uint32(0xFFFF0000))
    txl.ptx.mov.f32(q1, txl.reinterpret(sh, ty=txl.float32))
    txl.ptx.shl.b32(sh, qa[1], txl.uint32(16))
    txl.ptx.mov.f32(q2, txl.reinterpret(sh, ty=txl.float32))
    txl.ptx.and_.b32(sh, qa[1], txl.uint32(0xFFFF0000))
    txl.ptx.mov.f32(q3, txl.reinterpret(sh, ty=txl.float32))
    f2c = txl.float32(F2)
    txl.ptx.mul.rn.f32(q0, q0, f2c)
    txl.ptx.mul.rn.f32(q1, q1, f2c)
    txl.ptx.mul.rn.f32(q2, q2, f2c)
    txl.ptx.mul.rn.f32(q3, q3, f2c)

    m = txl.local_scalar("float32")
    lsum = txl.local_scalar("float32")
    o0 = txl.local_scalar("float32")
    o1 = txl.local_scalar("float32")
    o2 = txl.local_scalar("float32")
    o3 = txl.local_scalar("float32")
    txl.ptx.mov.f32(m, txl.float32(-1e30))
    txl.ptx.mov.f32(lsum, txl.float32(0.0))
    txl.ptx.mov.f32(o0, txl.float32(0.0))
    txl.ptx.mov.f32(o1, txl.float32(0.0))
    txl.ptx.mov.f32(o2, txl.float32(0.0))
    txl.ptx.mov.f32(o3, txl.float32(0.0))

    ka = txl.alloc_local([32], "uint32")
    va = txl.alloc_local([32], "uint32")
    kx = txl.local_scalar("uint32")
    k0 = txl.local_scalar("float32")
    k1 = txl.local_scalar("float32")
    k2 = txl.local_scalar("float32")
    k3 = txl.local_scalar("float32")
    v0 = txl.local_scalar("float32")
    v1 = txl.local_scalar("float32")
    v2 = txl.local_scalar("float32")
    v3 = txl.local_scalar("float32")
    part = txl.local_scalar("float32")
    pm = txl.local_scalar("float32")
    r = txl.local_scalar("float32")
    p = txl.local_scalar("float32")
    pulm = txl.local_scalar("uint32")

    with txl.serial((n + 15) // 16) as ppage:
        page = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(page, PT.ptr_to([b, ppage]))
        for i in range(16):
            txl.ptx.ld.global_.v2.b32(ka[2 * i], ka[2 * i + 1], KC.ptr_to([page, i, g, d0]))
            txl.ptx.ld.global_.v2.b32(va[2 * i], va[2 * i + 1], VC.ptr_to([page, i, g, d0]))
        j0 = ppage * 16
        for i in range(16):
            j = j0 + i
            with txl.if_(j < n), txl.then_():
                txl.ptx.mov.b32(kx, ka[2 * i])
                txl.ptx.shl.b32(sh, kx, txl.uint32(16))
                txl.ptx.mov.f32(k0, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.and_.b32(sh, kx, txl.uint32(0xFFFF0000))
                txl.ptx.mov.f32(k1, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.mov.b32(kx, ka[2 * i + 1])
                txl.ptx.shl.b32(sh, kx, txl.uint32(16))
                txl.ptx.mov.f32(k2, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.and_.b32(sh, kx, txl.uint32(0xFFFF0000))
                txl.ptx.mov.f32(k3, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.mov.f32(part, txl.float32(0.0))
                txl.ptx.fma.rn.f32(part, q0, k0, part)
                txl.ptx.fma.rn.f32(part, q1, k1, part)
                txl.ptx.fma.rn.f32(part, q2, k2, part)
                txl.ptx.fma.rn.f32(part, q3, k3, part)
                for off in (16, 8, 4, 2, 1):
                    txl.ptx.shfl_sync.bfly.b32(pulm, txl.reinterpret(part, ty=txl.uint32),
                                               txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
                    txl.ptx.add.f32(pm, part, txl.reinterpret(pulm, ty=txl.float32))
                    txl.ptx.mov.f32(part, pm)
                mn = txl.max(part, m)
                txl.ptx.sub.f32(r, m, mn)
                txl.ptx.ex2.approx.f32(r, r)
                txl.ptx.sub.f32(p, part, mn)
                txl.ptx.ex2.approx.f32(p, p)
                txl.ptx.fma.rn.f32(lsum, r, lsum, p)
                txl.ptx.mov.f32(m, mn)
                txl.ptx.mov.b32(kx, va[2 * i])
                txl.ptx.shl.b32(sh, kx, txl.uint32(16))
                txl.ptx.mov.f32(v0, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.and_.b32(sh, kx, txl.uint32(0xFFFF0000))
                txl.ptx.mov.f32(v1, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.mov.b32(kx, va[2 * i + 1])
                txl.ptx.shl.b32(sh, kx, txl.uint32(16))
                txl.ptx.mov.f32(v2, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.and_.b32(sh, kx, txl.uint32(0xFFFF0000))
                txl.ptx.mov.f32(v3, txl.reinterpret(sh, ty=txl.float32))
                txl.ptx.mul.rn.f32(o0, o0, r)
                txl.ptx.mul.rn.f32(o1, o1, r)
                txl.ptx.mul.rn.f32(o2, o2, r)
                txl.ptx.mul.rn.f32(o3, o3, r)
                txl.ptx.fma.rn.f32(o0, p, v0, o0)
                txl.ptx.fma.rn.f32(o1, p, v1, o1)
                txl.ptx.fma.rn.f32(o2, p, v2, o2)
                txl.ptx.fma.rn.f32(o3, p, v3, o3)

    rl = txl.local_scalar("float32")
    txl.ptx.rcp.approx.f32(rl, lsum)
    r0 = txl.local_scalar("float32")
    r1 = txl.local_scalar("float32")
    r2 = txl.local_scalar("float32")
    r3 = txl.local_scalar("float32")
    txl.ptx.mul.rn.f32(r0, o0, rl)
    txl.ptx.mul.rn.f32(r1, o1, rl)
    txl.ptx.mul.rn.f32(r2, o2, rl)
    txl.ptx.mul.rn.f32(r3, o3, rl)
    ob = txl.alloc_local([2], "uint32")
    txl.ptx.cvt.rn.bf16x2.f32(ob[0], r1, r0)
    txl.ptx.cvt.rn.bf16x2.f32(ob[1], r3, r2)
    txl.ptx.st.global_.v2.b32(O.ptr_to([b, h, d0]), ob[0], ob[1])
