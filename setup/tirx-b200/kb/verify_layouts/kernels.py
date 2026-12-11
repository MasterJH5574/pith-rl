"""Probe kernels for the text layouts in ../ptx_layouts.py (txl, sm_100a, one CTA each).

Each kernel only moves bits: it loads registers or shared memory from its inputs, executes the
instruction under test and stores what the instruction produced, so the host (cases.py) decides,
from the values, which element went where. All inputs and outputs are uint32 words.
"""
import tirx_kernels.tirx_lite as txl


def _u32(value):
    return txl.uint32(value)


# ------------------------------------------------------------------ mma.sync from registers
def mma_regs(ptx, na, nb, nc, acc):
    """One warp: a_i/b_i/c_i registers from AR/BR/CR (lane-major), d registers to DR."""
    acc_dtype = {'f32': 'float32', 's32': 'uint32', 'f16': 'uint32'}[acc]

    @txl.kernel()
    def kernel(AR: txl.Tensor((32 * na,), "uint32"), BR: txl.Tensor((32 * nb,), "uint32"),
               CR: txl.Tensor((32 * nc,), "uint32"), DR: txl.Tensor((32 * nc,), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        lane = txl.lane_id()
        a = [txl.local_scalar("uint32") for _ in range(na)]
        b = [txl.local_scalar("uint32") for _ in range(nb)]
        c = [txl.local_scalar(acc_dtype) for _ in range(nc)]
        d = [txl.local_scalar(acc_dtype) for _ in range(nc)]
        for i in range(na):
            txl.ptx.ld.global_.b32(a[i], AR.ptr_to([lane * na + i]))
        for i in range(nb):
            txl.ptx.ld.global_.b32(b[i], BR.ptr_to([lane * nb + i]))
        for i in range(nc):
            txl.ptx.ld.global_.b32(c[i], CR.ptr_to([lane * nc + i]))
        txl.ptx[ptx](*d, *a, *b, *c)
        for i in range(nc):
            txl.ptx.st.global_.b32(DR.ptr_to([lane * nc + i]), d[i])
    return kernel


# ------------------------------------------------------------------ mma.sync fed by ldmatrix
def mma_ldmatrix(ptx, nc, acc):
    """One warp: A (16 rows x 32 bytes) and B^T (8 rows x 32 bytes) in shared memory, row-major;
    A by ldmatrix .x4 (lane L supplies row L%8 + 8*((L//8)%2), byte 16*(L//16)), B by .x2 (lane L
    supplies row L%8, byte 16*((L//8)%2)); then the mma; d registers to DR."""
    acc_dtype = {'f32': 'float32', 's32': 'uint32'}[acc]

    @txl.kernel()
    def kernel(SA: txl.Tensor((128,), "uint32"), SB: txl.Tensor((64,), "uint32"),
               CR: txl.Tensor((32 * nc,), "uint32"), DR: txl.Tensor((32 * nc,), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        lane = txl.lane_id()
        pool = txl.smem_pool()
        sa = pool.alloc([128], "uint32", align=128)
        sb = pool.alloc([64], "uint32", align=128)
        x = txl.local_scalar("uint32")
        for j in range(4):
            txl.ptx.ld.global_.b32(x, SA.ptr_to([32 * j + lane]))
            txl.ptx.st.shared.b32(sa.ptr_to([32 * j + lane]), x)
        for j in range(2):
            txl.ptx.ld.global_.b32(x, SB.ptr_to([32 * j + lane]))
            txl.ptx.st.shared.b32(sb.ptr_to([32 * j + lane]), x)
        txl.cuda.cta_sync()
        a = [txl.local_scalar("uint32") for _ in range(4)]
        b = [txl.local_scalar("uint32") for _ in range(2)]
        c = [txl.local_scalar(acc_dtype) for _ in range(nc)]
        d = [txl.local_scalar(acc_dtype) for _ in range(nc)]
        arow = lane % 8 + 8 * ((lane // 8) % 2)
        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(*a, sa.ptr_to([arow * 8 + 4 * (lane // 16)]))
        brow = lane % 8
        txl.ptx.ldmatrix.sync.aligned.m8n8.x2.shared.b16(*b, sb.ptr_to([brow * 8 + 4 * ((lane // 8) % 2)]))
        for i in range(nc):
            txl.ptx.ld.global_.b32(c[i], CR.ptr_to([lane * nc + i]))
        txl.ptx[ptx](*d, *a, *b, *c)
        for i in range(nc):
            txl.ptx.st.global_.b32(DR.ptr_to([lane * nc + i]), d[i])
    return kernel


# ------------------------------------------------------------------ ldmatrix / stmatrix dumps
def ldmatrix_dump(ptx, nregs):
    """32 rows of 16 bytes in shared memory (SM, 128 words); lane L supplies the address of row L
    (byte 16*L); the nregs destination registers go to OUT (lane-major)."""
    @txl.kernel()
    def kernel(SM: txl.Tensor((128,), "uint32"), OUT: txl.Tensor((32 * nregs,), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        lane = txl.lane_id()
        pool = txl.smem_pool()
        s = pool.alloc([128], "uint32", align=128)
        x = txl.local_scalar("uint32")
        for j in range(4):
            txl.ptx.ld.global_.b32(x, SM.ptr_to([32 * j + lane]))
            txl.ptx.st.shared.b32(s.ptr_to([32 * j + lane]), x)
        txl.cuda.cta_sync()
        r = [txl.local_scalar("uint32") for _ in range(nregs)]
        txl.ptx[ptx](*r, s.ptr_to([4 * lane]))
        for i in range(nregs):
            txl.ptx.st.global_.b32(OUT.ptr_to([lane * nregs + i]), r[i])
    return kernel


def stmatrix_dump(ptx, nregs):
    """Registers from IN (lane-major); stmatrix with lane L supplying the address of row L (byte
    16*L) of a zeroed 512-byte buffer, which then goes to OUT (128 words)."""
    @txl.kernel()
    def kernel(IN: txl.Tensor((32 * nregs,), "uint32"), OUT: txl.Tensor((128,), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        lane = txl.lane_id()
        pool = txl.smem_pool()
        s = pool.alloc([128], "uint32", align=128)
        for j in range(4):
            txl.ptx.st.shared.b32(s.ptr_to([32 * j + lane]), _u32(0))
        txl.cuda.cta_sync()
        r = [txl.local_scalar("uint32") for _ in range(nregs)]
        for i in range(nregs):
            txl.ptx.ld.global_.b32(r[i], IN.ptr_to([lane * nregs + i]))
        txl.ptx[ptx](s.ptr_to([4 * lane]), *r)
        txl.cuda.cta_sync()
        x = txl.local_scalar("uint32")
        for j in range(4):
            txl.ptx.ld.shared.b32(x, s.ptr_to([32 * j + lane]))
            txl.ptx.st.global_.b32(OUT.ptr_to([32 * j + lane]), x)
    return kernel


# ------------------------------------------------------------------ tcgen05 helpers
TMEM_COLS = 512


def _tmem_setup(pool, warp):
    slot = pool.alloc([1], "uint32", align=4)
    bar = pool.alloc([1], "uint64", align=8)
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(txl.address_of(slot[0]), _u32(TMEM_COLS))
        txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
    with txl.if_(txl.thread_id() == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), _u32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.cuda.cta_sync()
    txl.ptx.tcgen05.fence__after_thread_sync()
    base = txl.local_scalar("uint32")
    txl.ptx.ld.shared.b32(base, slot.ptr_to([0]))
    return base, bar


def _tmem_teardown(base, warp):
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.cuda.cta_sync()
    txl.ptx.tcgen05.fence__after_thread_sync()
    with txl.if_(warp == 0), txl.then_():
        txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(base, _u32(TMEM_COLS))


def _sync_tcgen05():
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.cuda.cta_sync()
    txl.ptx.tcgen05.fence__after_thread_sync()


def _quadrant(warp):
    return txl.shift_left(txl.cast(warp % 4 * 32, "uint32"), _u32(16))


# ------------------------------------------------------------------ tcgen05.ld / tcgen05.st shapes
def tmem_shape_probe(shape, num, nregs, half_offset=None):
    """4 warps. Phase 1: every thread writes, with tcgen05.st.32x32b.x32 at columns 0..31 of its
    warp's quadrant, the words IN32[thread*32 + j]; then each warp reads tcgen05.ld.<shape>.x<num>
    at (its quadrant, column 0) into OUTLD[thread*nregs + r]. Phase 2: each thread writes REGS
    with tcgen05.st.<shape>.x<num> at (quadrant, column 64) and the 32x32b.x32 words of columns
    64..95 go to OUTST[thread*32 + j]."""
    extra = () if half_offset is None else (half_offset,)
    ld = f"tcgen05.ld.sync.aligned.{shape}.x{num}.b32"
    st = f"tcgen05.st.sync.aligned.{shape}.x{num}.b32"

    @txl.kernel()
    def kernel(IN32: txl.Tensor((128 * 32,), "uint32"), REGS: txl.Tensor((128 * nregs,), "uint32"),
               OUTLD: txl.Tensor((128 * nregs,), "uint32"), OUTST: txl.Tensor((128 * 32,), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128))
        tid = txl.thread_id()
        warp = txl.warp_id()
        pool = txl.smem_pool()
        base, _ = _tmem_setup(pool, warp)
        quad = base + _quadrant(warp)
        w = [txl.local_scalar("uint32") for _ in range(32)]
        for j in range(32):
            txl.ptx.ld.global_.b32(w[j], IN32.ptr_to([tid * 32 + j]))
        txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](quad, *w)
        txl.ptx.tcgen05.wait__st.sync.aligned()
        _sync_tcgen05()
        r = [txl.local_scalar("uint32") for _ in range(nregs)]
        txl.ptx[ld](*r, quad, *extra)
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        for j in range(nregs):
            txl.ptx.st.global_.b32(OUTLD.ptr_to([tid * nregs + j]), r[j])
        for j in range(nregs):
            txl.ptx.ld.global_.b32(r[j], REGS.ptr_to([tid * nregs + j]))
        txl.ptx[st](quad + _u32(64), *extra, *r)
        txl.ptx.tcgen05.wait__st.sync.aligned()
        _sync_tcgen05()
        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*w, quad + _u32(64))
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        for j in range(32):
            txl.ptx.st.global_.b32(OUTST.ptr_to([tid * 32 + j]), w[j])
        _tmem_teardown(base, warp)
    return kernel


# ------------------------------------------------------------------ tcgen05.mma
def _smem_desc(buffer, lbo, sbo):
    """K-major, no-swizzle shared-memory descriptor (Table 49): start, LBO, SBO >> 4, bits 46-48 =
    0b001."""
    addr = txl.cuda.cvta_generic_to_shared(buffer.ptr_to([0]))
    low = txl.cast(txl.bitwise_and(txl.shift_right(addr, _u32(4)), _u32(0x3FFF)), "uint64")
    return txl.bitwise_or(low, txl.uint64(((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46)))


def tcgen05_mma_probe(mma_ptx, m_rows, n_cols, scaled):
    """4 warps. SA (A image: m_rows x 32 bytes) and SB (B image: n_cols x 32 bytes), already in the
    K-major no-swizzle core-matrix order (LBO 128, SBO 256), go to shared memory; with `scaled`,
    SF (128 threads x 8 words) is written by tcgen05.st.32x32b.x8 at columns 256..263 of each
    warp's quadrant (A scales at 256.., B scales at 260..). Thread 0 issues one MMA with descriptor
    IDESC[0] into D at (lane DLANE[0], column 0); then every thread reads its lane's columns
    0..255 (tcgen05.ld.32x32b.x64 four times) into OUT[thread*256 + j]. TMEM columns 0..255 are
    zeroed first."""
    a_words, b_words = m_rows * 8, n_cols * 8

    @txl.kernel()
    def kernel(SA: txl.Tensor((a_words,), "uint32"), SB: txl.Tensor((b_words,), "uint32"),
               SF: txl.Tensor((128 * 8,), "uint32"), IDESC: txl.Tensor((1,), "uint32"),
               DLANE: txl.Tensor((1,), "uint32"), OUT: txl.Tensor((128 * 256,), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128))
        tid = txl.thread_id()
        warp = txl.warp_id()
        pool = txl.smem_pool()
        sa = pool.alloc([a_words], "uint32", align=1024)
        sb = pool.alloc([b_words], "uint32", align=1024)
        base, bar = _tmem_setup(pool, warp)
        quad = base + _quadrant(warp)
        x = txl.local_scalar("uint32")
        for j in range(a_words // 128):
            txl.ptx.ld.global_.b32(x, SA.ptr_to([128 * j + tid]))
            txl.ptx.st.shared.b32(sa.ptr_to([128 * j + tid]), x)
        for j in range(b_words // 128):
            txl.ptx.ld.global_.b32(x, SB.ptr_to([128 * j + tid]))
            txl.ptx.st.shared.b32(sb.ptr_to([128 * j + tid]), x)
        txl.ptx.fence.proxy.async_.shared__cta()
        w = [txl.local_scalar("uint32") for _ in range(64)]
        for j in range(64):
            txl.assign(w[j], _u32(0))
        for c in range(4):
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x64.b32"](quad + _u32(64 * c), *w)
        if scaled:
            for j in range(8):
                txl.ptx.ld.global_.b32(w[j], SF.ptr_to([tid * 8 + j]))
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](quad + _u32(256), *w[:8])
        txl.ptx.tcgen05.wait__st.sync.aligned()
        _sync_tcgen05()
        with txl.if_(tid == 0), txl.then_():
            idesc = txl.local_scalar("uint32")
            dlane = txl.local_scalar("uint32")
            txl.ptx.ld.global_.b32(idesc, IDESC.ptr_to([0]))
            txl.ptx.ld.global_.b32(dlane, DLANE.ptr_to([0]))
            adesc = _smem_desc(sa, 128, 256)
            bdesc = _smem_desc(sb, 128, 256)
            daddr = base + txl.shift_left(dlane, _u32(16))
            if scaled:
                txl.ptx[mma_ptx](daddr, adesc, bdesc, idesc, base + _u32(256), base + _u32(260),
                                 txl.ptx.pred(0))
            else:
                txl.ptx[mma_ptx](daddr, adesc, bdesc, idesc, _u32(0), _u32(0), _u32(0), _u32(0),
                                 txl.ptx.pred(0))
            txl.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](bar.ptr_to([0]))
        txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        for c in range(4):
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x64.b32"](*w, quad + _u32(64 * c))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            for j in range(64):
                txl.ptx.st.global_.b32(OUT.ptr_to([tid * 256 + 64 * c + j]), w[j])
        _tmem_teardown(base, warp)
    return kernel
