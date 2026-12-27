import tirx_kernels.tirx_lite as txl

_MMA = "tcgen05.mma.cta_group::1.kind::f16"
_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
_TMEM_ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
_TMEM_DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
_TMEM_LD = "tcgen05.ld.sync.aligned.32x32b.x32.b32"

_BLK_K = 64
_PIPE = 4
_NITER = 4096 // _BLK_K


@txl.kernel()
def gemm_bf16_nvfp4(
    A: txl.Tensor((512, 4096), "bfloat16"),
    B: txl.Tensor((4096, 2048), "uint8"),
    SFB: txl.Tensor((4096, 256), "uint8"),
    GB: txl.Tensor((1,), "float32"),
    D: txl.Tensor((512, 4096), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(block=256, grid=128))
    t = txl.thread_id()
    warp = txl.warp_id()
    bx = txl.cta_id()
    n0 = (bx % 32) * 128
    m0 = (bx // 32) * 128

    pool = txl.smem_pool()
    tmem_slot = pool.alloc([1], "uint32", align=8)
    full_bar = pool.alloc([_PIPE], "uint64", align=8)
    empty_bar = pool.alloc([_PIPE], "uint64", align=8)
    done_bar = pool.alloc([1], "uint64", align=8)
    a_sm = pool.alloc([_PIPE * 16384], "uint8", align=128)
    w_sm = pool.alloc([_PIPE * 16384], "uint8", align=128)

    idescv = txl.alloc_local((1,), "uint32")
    ad = txl.SmemDescriptor()
    bd = txl.SmemDescriptor()

    with txl.if_(t == 0), txl.then_():
        for i in range(_PIPE):
            txl.ptx["mbarrier.init.shared.b64"](full_bar.ptr_to([i]), txl.uint32(256))
            txl.ptx["mbarrier.init.shared.b64"](empty_bar.ptr_to([i]), txl.uint32(1))
        txl.ptx["mbarrier.init.shared.b64"](done_bar.ptr_to([0]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.tcgen05.encode_instr_descriptor(
            txl.address_of(idescv[0]),
            d_dtype="float32", a_dtype="bfloat16", b_dtype="bfloat16",
            M=128, N=128, K=16, trans_a=False, trans_b=False, n_cta_groups=1,
        )
    with txl.if_(warp == 0), txl.then_():
        txl.ptx[_TMEM_ALLOC](tmem_slot.ptr_to([0]), txl.uint32(128))
    txl.ptx.bar.sync(txl.uint32(0))
    tmem = txl.local_scalar("uint32")
    txl.ptx["ld.shared.u32"](tmem, tmem_slot.ptr_to([0]))
    with txl.if_(t < _PIPE), txl.then_():
        txl.ptx["mbarrier.arrive.shared.b64"](empty_bar.ptr_to([txl.cast(t, "int32")]), txl.uint32(1))

    px = txl.PipelineState(_PIPE, 0)
    cx = txl.PipelineState(_PIPE, 0)
    wrd = txl.alloc_local((8,), "uint32")
    dec = txl.alloc_local((8,), "uint32")
    a4 = txl.alloc_local((4,), "uint32")
    sf = txl.alloc_local((1,), "uint32")

    with txl.serial(_NITER) as it:
        s_ = px.stage
        sg = txl.cast(s_, "int32") * 16384
        w_base = it * _BLK_K // 2
        with txl.if_(t < 128), txl.then_():
            txl.cuda.mbarrier_wait(empty_bar.ptr_to([txl.cast(s_, "int32")]), px.phase)
            txl.ptx["fence.proxy.async.shared::cta"]()
            txl.ptx["ld.global.v4.b32"](
                wrd[0], wrd[1], wrd[2], wrd[3], B.ptr_to([n0 + t, w_base])
            )
            txl.ptx["ld.global.v4.b32"](
                wrd[4], wrd[5], wrd[6], wrd[7], B.ptr_to([n0 + t, w_base + 16])
            )
            txl.ptx["ld.global.b32"](sf[0], SFB.ptr_to([n0 + t, 4 * it]))
            srow = (t // 8) * 1024 + (t % 8) * 16
            with txl.serial(4) as g:
                sg8 = txl.shift_right(sf[0], txl.uint32(8 * g)) & txl.uint32(0xFF)
                spy = txl.cast(sg8, "uint32")
                sfp = (txl.shift_left(spy, txl.uint32(8)) | spy) & txl.uint32(0xFFFF)
                spv = txl.local_scalar("uint32")
                txl.ptx["cvt.rn.bf16x2.e4m3x2"](spv, txl.cast(sfp, "uint16"))
                for h in range(2):
                    wv = wrd[2 * g + h]
                    for j in range(4):
                        b8 = txl.cast(
                            txl.shift_right(wv, txl.uint32(8 * j)) & txl.uint32(0xFF), "uint8"
                        )
                        e = txl.local_scalar("uint32")
                        txl.ptx["cvt.rn.bf16x2.e2m1x2"](e, b8)
                        txl.ptx["mul.bf16x2"](e, e, spv)
                        txl.assign(dec[4 * h + j], e)
                txl.ptx["st.shared.v4.b32"](
                    w_sm.ptr_to([sg + srow + g * 256]),
                    dec[0], dec[1], dec[2], dec[3],
                )
                txl.ptx["st.shared.v4.b32"](
                    w_sm.ptr_to([sg + srow + g * 256 + 128]),
                    dec[4], dec[5], dec[6], dec[7],
                )
            txl.ptx["fence.proxy.async.shared::cta"]()
            txl.ptx["mbarrier.arrive.shared.b64"](full_bar.ptr_to([txl.cast(s_, "int32")]), txl.uint32(1))
        with txl.if_(t >= 128), txl.then_():
            txl.cuda.mbarrier_wait(empty_bar.ptr_to([txl.cast(s_, "int32")]), px.phase)
            txl.ptx["fence.proxy.async.shared::cta"]()
            r = t - 128
            arow = (r // 8) * 1024 + (r % 8) * 16 + sg
            for u in range(8):
                txl.ptx["ld.global.v4.b32"](
                    a4[0], a4[1], a4[2], a4[3], A.ptr_to([m0 + r, it * _BLK_K + 8 * u])
                )
                txl.ptx["st.shared.v4.b32"](
                    a_sm.ptr_to([arow + u * 128]),
                    a4[0], a4[1], a4[2], a4[3],
                )
            txl.ptx["fence.proxy.async.shared::cta"]()
            txl.ptx["mbarrier.arrive.shared.b64"](full_bar.ptr_to([txl.cast(s_, "int32")]), txl.uint32(1))
        px.advance()
        with txl.if_(t == 0), txl.then_():
            txl.cuda.mbarrier_wait(full_bar.ptr_to([txl.cast(cx.stage, "int32")]), cx.phase)
            txl.ptx.tcgen05.fence__after_thread_sync()
            ad.init(a_sm.ptr_to([cx.stage * 16384]), 8, 64, 0)
            bd.init(w_sm.ptr_to([cx.stage * 16384]), 8, 64, 0)
            for kp in range(4):
                aop = ad.desc if kp == 0 else ad.add_16B_offset(16 * kp)
                bop = bd.desc if kp == 0 else bd.add_16B_offset(16 * kp)
                txl.ptx[_MMA](
                    tmem, aop, bop, idescv[0], 0, 0, 0, 0, (it != 0) | (kp != 0)
                )
            txl.ptx[_COMMIT](empty_bar.ptr_to([txl.cast(cx.stage, "int32")]))
            cx.advance()

    with txl.if_(t == 0), txl.then_():
        txl.ptx[_COMMIT](done_bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(done_bar.ptr_to([0]), txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    gb = txl.local_scalar("float32")
    rcb = txl.local_scalar("float32")
    txl.ptx["ld.global.f32"](gb, GB.ptr_to([0]))
    txl.ptx["div.rn.f32"](rcb, txl.float32(1.0), gb)
    with txl.if_(warp < 4), txl.then_():
        acc = txl.alloc_local((32,), "uint32")
        ady = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
        with txl.serial(4) as c:
            txl.ptx[_TMEM_LD](*[acc[j] for j in range(32)], tmem + ady + 32 * c)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            with txl.serial(4) as j:
                gv = [txl.local_scalar("uint32") for _ in range(4)]
                o = []
                for q in range(8):
                    vq = txl.reinterpret(txl.cast(acc[8 * j + q], "int32"), ty=txl.float32) * rcb
                    o.append(vq)
                txl.ptx["cvt.rn.bf16x2.f32"](gv[0], o[1], o[0])
                txl.ptx["cvt.rn.bf16x2.f32"](gv[1], o[3], o[2])
                txl.ptx["cvt.rn.bf16x2.f32"](gv[2], o[5], o[4])
                txl.ptx["cvt.rn.bf16x2.f32"](gv[3], o[7], o[6])
                txl.ptx["st.global.v4.b32"](
                    D.ptr_to([m0 + t, n0 + 32 * c + 8 * j]), gv[0], gv[1], gv[2], gv[3]
                )

    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx[_TMEM_DEALLOC](tmem, txl.uint32(128))
