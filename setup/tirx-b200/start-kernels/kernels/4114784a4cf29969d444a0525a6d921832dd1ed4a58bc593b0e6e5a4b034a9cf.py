import tirx_kernels.tirx_lite as txl

DTYPE = "bfloat16"
ROWS = 128
HCOLS = 128
BLK_K = 64
S = 6
NIT = 5376 // BLK_K
STAGE_BYTES = (ROWS + HCOLS) * BLK_K * 2

MMA = "tcgen05.mma.cta_group::1.kind::f16"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
TMA2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
TMEM_LDS = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
TMALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
TMEOFREE = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"


def _bf_hi(w):
    return txl.reinterpret(w & txl.uint32(0xFFFF0000), ty=txl.float32)


def _bf_lo(w):
    return txl.reinterpret((w & 0xFFFF) << 16, ty=txl.float32)


def _v_epilogue(xf, OUT, tok, head_in):
    pk = txl.alloc_local((4,), "uint32")
    for g in range(16):
        with txl.unroll(4) as m:
            txl.ptx.cvt.rn.bf16x2.f32(pk[m], xf[8 * g + 2 * m + 1], xf[8 * g + 2 * m])
        txl.ptx.st.global_.v4.b32(OUT.ptr_to([tok, head_in, 2, 8 * g]), pk[0], pk[1], pk[2], pk[3])


def _qk_epilogue(xf, wt, COS_SIN, POSITIONS, OUT, tok, head_in, kind):
    pos = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(pos, POSITIONS.ptr_to([tok]))

    wv = txl.alloc_local((64,), "uint32")
    for j in range(16):
        txl.ptx.ld.global_.nc.v4.b32(*[wv[4 * j + q] for q in range(4)], wt.ptr_to([8 * j]))

    ss = txl.local_scalar("float32")
    txl.ptx.mul.rn.f32(ss, xf[0], xf[0])
    with txl.unroll(127) as j:
        txl.ptx.fma.rn.f32(ss, xf[j + 1], xf[j + 1], ss)
    rr = txl.local_scalar("float32")
    txl.ptx.rsqrt.approx.ftz.f32(rr, ss * (1.0 / 128.0) + 1e-5)
    for jj in range(64):
        wh = _bf_hi(wv[jj])
        wl = _bf_lo(wv[jj])
        txl.assign(xf[2 * jj], xf[2 * jj] * wl * rr)
        txl.assign(xf[2 * jj + 1], xf[2 * jj + 1] * wh * rr)
    for i8 in range(6):
        b = 8 * i8
        cv = txl.alloc_local((4,), "uint32")
        sv = txl.alloc_local((4,), "uint32")
        txl.ptx.ld.global_.nc.v4.b32(cv[0], cv[1], cv[2], cv[3], COS_SIN.ptr_to([pos, b]))
        txl.ptx.ld.global_.nc.v4.b32(sv[0], sv[1], sv[2], sv[3], COS_SIN.ptr_to([pos, 48 + b]))
        pk = txl.alloc_local((4,), "uint32")
        pk2 = txl.alloc_local((4,), "uint32")
        for k in range(4):
            ce = _bf_lo(cv[k]); co = _bf_hi(cv[k])
            se = _bf_lo(sv[k]); so = _bf_hi(sv[k])
            a_e = xf[b + 2 * k]; a_o = xf[b + 2 * k + 1]
            e_e = xf[48 + b + 2 * k]; e_o = xf[48 + b + 2 * k + 1]
            txl.ptx.cvt.rn.bf16x2.f32(pk[k], a_o * co - e_o * so, a_e * ce - e_e * se)
            txl.ptx.cvt.rn.bf16x2.f32(pk2[k], e_o * co + a_o * so, e_e * ce + a_e * se)
        pl = OUT.ptr_to([tok, head_in, kind, b])
        ph = OUT.ptr_to([tok, head_in, kind, 48 + b])
        txl.ptx.st.global_.v4.b32(pl, pk[0], pk[1], pk[2], pk[3])
        txl.ptx.st.global_.v4.b32(ph, pk2[0], pk2[1], pk2[2], pk2[3])
    for g in range(4):
        pk4 = txl.alloc_local((4,), "uint32")
        with txl.unroll(4) as m:
            txl.ptx.cvt.rn.bf16x2.f32(pk4[m], xf[96 + 8 * g + 2 * m + 1], xf[96 + 8 * g + 2 * m])
        txl.ptx.st.global_.v4.b32(OUT.ptr_to([tok, head_in, kind, 96 + 8 * g]),
                                   pk4[0], pk4[1], pk4[2], pk4[3])
@txl.kernel()
def video_qkv_projection(A: txl.Tensor((512, 5376), DTYPE),
                         W: txl.Tensor((6144, 5376), DTYPE),
                         Q_NORM_W: txl.Tensor((128,), DTYPE),
                         K_NORM_W: txl.Tensor((128,), DTYPE),
                         COS_SIN: txl.Tensor((4096, 96), DTYPE),
                         POSITIONS: txl.Tensor((512,), "int32"),
                         OUT: txl.Tensor((512, 16, 3, 128), DTYPE)):
    a_map = txl.stack_alloca("tensormap", 1)
    w_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(a_map, DTYPE, 2, A.data, 5376, 512, 10752, BLK_K, ROWS,
                                   1, 1, 0, 3, 2, 0)
    txl.cu_tensor_map_encode_tiled(w_map, DTYPE, 2, W.data, 5376, 6144, 10752, BLK_K, HCOLS,
                                   1, 1, 0, 3, 2, 0)

    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(48, 4), block=128))

    pool = txl.smem_pool()
    a_s = pool.alloc((S, ROWS, BLK_K), DTYPE, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    w_s = pool.alloc((S, HCOLS, BLK_K), DTYPE, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
    tmem_slot = pool.alloc((1,), "uint32")
    full = [pool.alloc((1,), "uint64", align=8) for _ in range(S)]
    empty = [pool.alloc((1,), "uint64", align=8) for _ in range(S)]
    done = pool.alloc((1,), "uint64", align=8)

    t = txl.thread_id()
    t0 = t == 0
    lane = txl.lane_id()
    grid = txl.cta_id()
    cbl = grid[0]
    tb = grid[1] * ROWS
    kind = cbl // 16
    head_in = cbl % 16

    with txl.if_(t0), txl.then_():
        for s in range(S):
            txl.ptx.mbarrier.init.shared.b64(full[s].ptr_to([0]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(empty[s].ptr_to([0]), txl.uint32(1))
        txl.ptx.mbarrier.init.shared.b64(done.ptr_to([0]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
    with txl.if_(txl.warp_id() == 0), txl.then_():
        txl.ptx[TMALLOC](txl.address_of(tmem_slot[0]), txl.uint32(128))
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, tmem_slot.ptr_to([0]))

    desc_a = txl.SmemDescriptor()
    desc_b = txl.SmemDescriptor()
    idesc = txl.alloc_local((1,), "uint32")
    with txl.if_(t0), txl.then_():
        desc_a.init(a_s[0].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
        desc_b.init(w_s[0].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
        txl.cuda.tcgen05.encode_instr_descriptor(
            txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
            b_dtype="bfloat16", M=128, N=128, K=16, trans_a=False, trans_b=False,
            n_cta_groups=1)

    with txl.if_(t0), txl.then_():
        for i in range(S):
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full[i].ptr_to([0]),
                                                         txl.uint32(STAGE_BYTES))
            txl.ptx[TMA2D](a_s[i].ptr_to(0, 0), txl.address_of(a_map),
                           txl.cast(i * BLK_K, "int32"), txl.cast(tb, "int32"),
                           full[i].ptr_to([0]))
            txl.ptx[TMA2D](w_s[i].ptr_to(0, 0), txl.address_of(w_map),
                           txl.cast(i * BLK_K, "int32"), txl.cast(cbl * 128, "int32"),
                           full[i].ptr_to([0]))
        for i in range(NIT):
            si = i % S
            ph = (i // S) % 2
            txl.cuda.mbarrier_wait(full[si].ptr_to([0]), ph)
            for ki in range(4):
                da = desc_a.desc + txl.cast(si * ROWS * BLK_K // 8 + 2 * (ki % 4), "uint64")
                db = desc_b.desc + txl.cast(si * HCOLS * BLK_K // 8 + 2 * (ki % 4), "uint64")
                txl.ptx[MMA](tmem, da, db, idesc[0], 0, 0, 0, 0, bool(i > 0 or ki > 0))
            if i + S < NIT:
                txl.ptx[COMMIT](empty[si].ptr_to([0]))
                txl.cuda.mbarrier_wait(empty[si].ptr_to([0]), ph)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(full[si].ptr_to([0]),
                                                             txl.uint32(STAGE_BYTES))
                txl.ptx[TMA2D](a_s[si].ptr_to(0, 0), txl.address_of(a_map),
                               txl.cast((i + S) * BLK_K, "int32"), txl.cast(tb, "int32"),
                               full[si].ptr_to([0]))
                txl.ptx[TMA2D](w_s[si].ptr_to(0, 0), txl.address_of(w_map),
                               txl.cast((i + S) * BLK_K, "int32"), txl.cast(cbl * 128, "int32"),
                               full[si].ptr_to([0]))
        txl.ptx[COMMIT](done.ptr_to([0]))
    txl.cuda.mbarrier_wait(done.ptr_to([0]), 0)
    txl.ptx.tcgen05.fence__after_thread_sync()

    quad = (txl.warp_id() % 4) * 32
    tok = tb + quad + lane
    xf = txl.alloc_local((128,), "float32")
    x32 = txl.alloc_local((32,), "uint32")
    for c in range(4):
        txl.ptx[TMEM_LDS](*[x32[j] for j in range(32)],
                          tmem + txl.shift_left(txl.cast(quad, "uint32"), txl.uint32(16)) + 32 * c)
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        for j in range(32):
            txl.assign(xf[32 * c + j], txl.reinterpret(x32[j], ty=txl.float32))

    with txl.if_(kind == 0), txl.then_():
        _qk_epilogue(xf, Q_NORM_W, COS_SIN, POSITIONS, OUT, tok, head_in, 0)
    with txl.if_(kind == 1), txl.then_():
        _qk_epilogue(xf, K_NORM_W, COS_SIN, POSITIONS, OUT, tok, head_in, 1)
    with txl.if_(kind == 2), txl.then_():
        _v_epilogue(xf, OUT, tok, head_in)

    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(txl.warp_id() == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx[TMEOFREE](tmem, txl.uint32(128))
