"""One block-scaled tcgen05.mma tile: D [128, 64] FP32 = (A * SFA) @ (B * SFB).T, kind::mxf8f6f4, scale_vec::1X.

A [128, 32] and B [64, 32] hold E4M3 bytes, K contiguous; SFA [128] and SFB [64] hold one UE8M0 scale per
row (2^(byte - 127)) for the whole K = 32 block. A and B go to shared memory K-major without swizzle, as in
tcgen05_mma_tile.py (32-byte rows: core matrices of 8 rows x 16 bytes, LBO 128 B, SBO 256 B). Each scale
vector is staged as 32 rows x 16 bytes, scale of row m at byte 16 (m % 32) + 4 (m // 32), and copied into
TMEM by tcgen05.cp.32x128b.warpx4: source row r goes to lanes r, 32 + r, 64 + r and 96 + r (every lane
quadrant holds a copy), its four words to four columns, so the scale of row m lands in lane m % 32
(+ 32 q), column + m // 32, byte 0, the layout of SFA_ID = SFB_ID = 0. tcgen05.cp and tcgen05.mma read
shared memory through the async proxy, hence fence.proxy.async after the st.shared writes.
"""
import tirx_kernels.tirx_lite as txl

CP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
MMA = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"

@txl.kernel()
def example_block_scaled_mma_tile(A: txl.Tensor((128, 32), "uint8"), B: txl.Tensor((64, 32), "uint8"),
                                  SFA: txl.Tensor((128,), "uint8"), SFB: txl.Tensor((64,), "uint8"),
                                  D: txl.Tensor((128, 64), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128))
    t, warp = txl.thread_id(), txl.warp_id()
    pool = txl.smem_pool()
    a_s, b_s = pool.alloc([4096], "uint8", align=128), pool.alloc([2048], "uint8", align=128)
    sfa_s, sfb_s = pool.alloc([128], "uint32", align=128), pool.alloc([128], "uint32", align=128)
    bar, slot = pool.alloc([1], "uint64", align=8), pool.alloc([1], "uint32", align=4)
    v, s = txl.alloc_local((4,), "uint32"), txl.local_scalar("uint8", init=0)
    for src, dst, rows in ((A, a_s, 128), (B, b_s, 64)):
        for h in range(2):  # thread t copies row t, bytes 16 h .. 16 h + 15: one core-matrix row
            txl.ptx.ld.global_.v4.b32(v[0], v[1], v[2], v[3], src.ptr_to([t, 16 * h]), pred=t < rows)
            txl.ptx.st.shared.v4.b32(dst.ptr_to([(t // 8) * 256 + h * 128 + (t % 8) * 16]), v[0], v[1], v[2], v[3],
                                     pred=t < rows)
    for src, dst, rows in ((SFA, sfa_s, 128), (SFB, sfb_s, 64)):  # word t = row t // 4, word t % 4
        txl.assign(s, txl.uint8(0))
        txl.ptx.ld.global_.u8(s, src.ptr_to([32 * (t % 4) + t // 4]), pred=32 * (t % 4) + t // 4 < rows)
        txl.ptx.st.shared.u32(dst.ptr_to([t]), txl.cast(s, "uint32"))
    with txl.if_(warp == 0), txl.then_():
        with txl.if_(t == 0), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](txl.address_of(slot[0]), txl.uint32(128))
    txl.ptx["fence.proxy.async.shared::cta"]()  # the st.shared data becomes visible to tcgen05.cp/mma
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))
    with txl.if_(t == 0), txl.then_():  # columns 0..63 D, 64..67 SFA, 96..99 SFB
        idesc = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
            txl.address_of(idesc[0]), d_dtype="float32", a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn",
            sfa_dtype="float8_e8m0fnu", sfb_dtype="float8_e8m0fnu", M=128, N=64, K=32, trans_a=False, trans_b=False)
        a_desc, b_desc, sfa_desc, sfb_desc = (txl.SmemDescriptor(), txl.SmemDescriptor(), txl.SmemDescriptor(),
                                              txl.SmemDescriptor())
        a_desc.init(a_s.ptr_to([0]), ldo=8, sdo=16, swizzle=0)  # 16-byte units: LBO 128 B, SBO 256 B
        b_desc.init(b_s.ptr_to([0]), ldo=8, sdo=16, swizzle=0)
        sfa_desc.init(sfa_s.ptr_to([0]), ldo=8, sdo=8, swizzle=0)  # 16-byte rows, 8-row groups 128 B apart
        sfb_desc.init(sfb_s.ptr_to([0]), ldo=8, sdo=8, swizzle=0)
        txl.ptx[CP](tmem + 64, sfa_desc.desc)
        txl.ptx[CP](tmem + 96, sfb_desc.desc)
        txl.ptx[MMA](tmem, a_desc.desc, b_desc.desc, idesc[0], tmem + 64, tmem + 96, False)
        txl.ptx[COMMIT](bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
    txl.ptx.tcgen05.fence__after_thread_sync()
    acc = txl.alloc_local((64,), "uint32")  # warp w reads lanes 32 w .. 32 w + 31 (lane in the upper 16 bits)
    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x64.b32"](
        *[acc[j] for j in range(64)], tmem + txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16)))
    txl.ptx.tcgen05.wait__ld.sync.aligned()
    for j in range(16):
        txl.ptx.st.global_.v4.b32(D.ptr_to([t, 4 * j]), *[acc[4 * j + i] for i in range(4)])
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.ptx.bar.sync(txl.uint32(0))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(128))
