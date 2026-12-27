import tirx_kernels.tirx_lite as txl

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
CHUNKS = 5120 // 64


def _fetch2(Af, Bf, Sfbf, m0, n0, it, t, t4, tm4, ta, tb, ts):
    for i in range(4):
        u = i * 256 + t
        p = Af.ptr_to([(m0 * 128 + (u >> 3)) * 5120 + 64 * it + 8 * (u & 7)])
        txl.ptx.ld.global_.v4.b32(ta[i * 4], ta[i * 4 + 1], ta[i * 4 + 2], ta[i * 4 + 3], p)
    for j in range(2):
        n = t4 + 64 * j
        p = Bf.ptr_to([(n0 * 128 + n) * 2560 + 32 * it + 8 * tm4])
        txl.ptx.ld.global_.v2.b32(tb[2 * j], tb[2 * j + 1], p)
        ps = Sfbf.ptr_to([(n0 * 128 + n) * 320 + 4 * it])
        txl.ptx.ld.global_.b32(ts[j], ps)


def _dequant_group(b0, b1, slot, view, row, col, shift):
    s16 = txl.alloc_local((1,), "uint32")
    sb = (slot >> shift) & txl.uint32(0xFF)
    txl.ptx.cvt.rn.f16x2.e4m3x2(s16[0], txl.cast(sb, "uint16"))
    sf = txl.local_scalar("float32")
    txl.ptx.cvt.f32.f16(sf, txl.cast(s16[0] & txl.uint32(0xFFFF), "uint16"))
    wf = txl.alloc_local((16,), "float32")
    w = txl.local_scalar("uint32")
    for k in range(8):
        if k < 4:
            by = (b0 >> (8 * k)) & txl.uint32(0xFF)
        else:
            by = (b1 >> (8 * (k - 4))) & txl.uint32(0xFF)
        txl.ptx.cvt.rn.f16x2.e2m1x2(w, txl.cast(by, "uint8"))
        txl.ptx.cvt.f32.f16(wf[2 * k], txl.cast(w & txl.uint32(0xFFFF), "uint16"))
        txl.ptx.cvt.f32.f16(wf[2 * k + 1], txl.cast(w >> txl.uint32(16), "uint16"))
    for k in range(16):
        txl.ptx.mul.rn.f32(wf[k], wf[k], sf)
    pk = txl.alloc_local((8,), "uint32")
    for k in range(8):
        txl.ptx.cvt.rn.bf16x2.f32(pk[k], wf[2 * k + 1], wf[2 * k])
    txl.ptx.st.shared.v4.b32(view.ptr_to(row, col), pk[0], pk[1], pk[2], pk[3])
    txl.ptx.st.shared.v4.b32(view.ptr_to(row, col + 8), pk[4], pk[5], pk[6], pk[7])


@txl.kernel()
def gemm_bf16_nvfp4(A: txl.Tensor((128, 5120), "bfloat16"),
                    B: txl.Tensor((17920, 2560), "uint8"),
                    SFB: txl.Tensor((17920, 320), "uint8"),
                    GB: txl.Tensor((1,), "float32"),
                    D: txl.Tensor((128, 17920), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(140, 1), block=256))
    cta = txl.cta_id()
    n0, m0 = cta[0], cta[1]
    t = txl.thread_id()
    lane = txl.lane_id()
    mw = t % 128 // 32
    nw = t // 128
    g = lane // 4
    q = lane % 4
    t4 = t // 4
    tm4 = t % 4
    shift = 8 * tm4

    Af = A.view(-1)
    Bf = B.view(-1)
    Sfbf = SFB.view(-1)

    Sw = txl.SwizzleMode.SWIZZLE_128B_ATOM
    pool = txl.smem_pool()
    sA = pool.alloc((2, 128, 64), "bfloat16", swizzle=Sw, align=128)
    sW = pool.alloc((2, 128, 64), "bfloat16", swizzle=Sw, align=128)

    gb = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(gb, GB.ptr_to([0]))

    cur_a = txl.alloc_local((16,), "uint32")
    cur_b = txl.alloc_local((4,), "uint32")
    cur_s = txl.alloc_local((2,), "uint32")
    nxt_a = txl.alloc_local((16,), "uint32")
    nxt_b = txl.alloc_local((4,), "uint32")
    nxt_s = txl.alloc_local((2,), "uint32")

    acc = txl.alloc_local((64,), "float32")
    for i in range(64):
        txl.ptx.mov.b32(acc[i], txl.float32(0.0))

    _fetch2(Af, Bf, Sfbf, m0, n0, 0, t, t4, tm4, cur_a, cur_b, cur_s)
    with txl.serial(CHUNKS) as it:
        with txl.if_(it + 1 < CHUNKS), txl.then_():
            _fetch2(Af, Bf, Sfbf, m0, n0, it + 1, t, t4, tm4, nxt_a, nxt_b, nxt_s)
        stA = sA[it & 1]
        stW = sW[it & 1]
        for i in range(4):
            u = i * 256 + t
            txl.ptx.st.shared.v4.b32(
                stA.ptr_to(u >> 3, 8 * (u & 7)),
                cur_a[i * 4], cur_a[i * 4 + 1], cur_a[i * 4 + 2], cur_a[i * 4 + 3])
        _dequant_group(cur_b[0], cur_b[1], cur_s[0], stW, t4, 16 * tm4, shift)
        _dequant_group(cur_b[2], cur_b[3], cur_s[1], stW, t4 + 64, 16 * tm4, shift)
        txl.cuda.cta_sync()
        for kp in range(4):
            for mt in range(2):
                ra = txl.alloc_local((4,), "uint32")
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                    ra[0], ra[1], ra[2], ra[3],
                    stA.m8n8x4(mw * 32 + 16 * mt, 16 * kp, lane))
                for np in range(4):
                    rb = txl.alloc_local((4,), "uint32")
                    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                        rb[0], rb[1], rb[2], rb[3],
                        stW.m8n8x4(nw * 64 + 16 * np, 16 * kp, lane))
                    for e in range(2):
                        b0 = mt * 32 + (2 * np + e) * 4
                        txl.ptx[MMA](acc[b0], acc[b0 + 1], acc[b0 + 2], acc[b0 + 3],
                                     ra[0], ra[1], ra[2], ra[3],
                                     rb[e], rb[2 + e],
                                     acc[b0], acc[b0 + 1], acc[b0 + 2], acc[b0 + 3])
        for i in range(16):
            txl.assign(cur_a[i], nxt_a[i])
        for i in range(4):
            txl.assign(cur_b[i], nxt_b[i])
        txl.assign(cur_s[0], nxt_s[0])
        txl.assign(cur_s[1], nxt_s[1])

    rcp = txl.float32(1.0) / gb
    for mt in range(2):
        for nb in range(8):
            b0 = mt * 32 + nb * 4
            row = m0 * 128 + mw * 32 + 16 * mt + g
            col = n0 * 128 + nw * 64 + 8 * nb + 2 * q
            d0 = txl.local_scalar("uint32")
            txl.ptx.cvt.rn.bf16x2.f32(d0, acc[b0 + 1] * rcp, acc[b0] * rcp)
            txl.ptx.st.global_.b32(D.ptr_to([row, col]), d0)
            txl.ptx.cvt.rn.bf16x2.f32(d0, acc[b0 + 3] * rcp, acc[b0 + 2] * rcp)
            txl.ptx.st.global_.b32(D.ptr_to([row + 8, col]), d0)
