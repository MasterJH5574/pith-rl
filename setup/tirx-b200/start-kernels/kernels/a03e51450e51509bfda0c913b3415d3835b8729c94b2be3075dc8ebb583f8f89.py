import tirx_kernels.tirx_lite as txl

NROW = 64
NSLOT = 65536
KMAX = 2048
NT = 1024
VNT = 16


def _to_ordered(bits):
    signed = txl.reinterpret(bits, ty="int32")
    mask = txl.Select(signed > txl.int32(-1), txl.uint32(0x80000000), txl.uint32(0xFFFFFFFF))
    return txl.bitwise_xor(mask, bits)


def _ldg4(buf, idx):
    w = txl.alloc_local((4,), "uint32", align=16)
    txl.ptx["ld.global.v4.b32"](w[0], w[1], w[2], w[3], buf.ptr_to([idx]))
    return _to_ordered(w[0]), _to_ordered(w[1]), _to_ordered(w[2]), _to_ordered(w[3])


def _ldg1(buf, idx):
    out = txl.local_scalar("uint32")
    txl.ptx.ld.global_.b32(out, buf.ptr_to([idx]))
    return _to_ordered(out)


def _stg32(buf, idx, val):
    txl.ptx.st.global_.b32(buf.ptr_to([idx]), txl.reinterpret(val, ty="uint32"))


def _lds(buf, idx):
    out = txl.local_scalar("uint32")
    txl.ptx.ld.shared.b32(out, buf.ptr_to([idx]))
    return out


def _sts(buf, idx, val):
    txl.ptx.st.shared.b32(buf.ptr_to([idx]), txl.reinterpret(val, ty="uint32"))


def _bar():
    txl.ptx.barrier.sync(txl.uint32(0))


def _shfl_down(val, delta):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.down.b32(out, val, txl.uint32(delta), txl.uint32(31), txl.uint32(0xFFFFFFFF))
    return out


def _cvt(key, thr, ge):
    cmp = (key >= thr) if ge else (key > thr)
    return txl.Select(cmp, txl.uint32(1), txl.uint32(0))


def _cvt2(key, thr):
    return txl.Select(key == thr, txl.uint32(1), txl.uint32(0))


def _t64(tid):
    return txl.cast(tid, "uint32") * txl.uint32(64)


def _count_scan(buf, off, n, thr, ge, s_cnt, slot, lane, tid):
    acc = txl.local_scalar("uint32", init=txl.uint32(0))
    tlo = _t64(tid)
    with txl.serial(0, VNT) as j:
        base = tlo + txl.shift_left(txl.cast(j, "uint32"), 2)
        with txl.if_(base + txl.uint32(4) <= n), txl.then_():
            qa, qb, qc, qd = _ldg4(buf, off + base)
            txl.assign(acc, acc + _cvt(qa, thr, ge) + _cvt(qb, thr, ge) + _cvt(qc, thr, ge) + _cvt(qd, thr, ge))
        with txl.if_(txl.and_(base < n, base + txl.uint32(4) > n)), txl.then_():
            for q in range(4):
                with txl.if_(base + txl.uint32(q) < n), txl.then_():
                    kq = _ldg1(buf, off + base + txl.uint32(q))
                    txl.assign(acc, acc + _cvt(kq, thr, ge))
    with txl.if_(tid == 0), txl.then_():
        _sts(s_cnt, slot, txl.uint32(0))
    _bar()
    for delta in (16, 8, 4, 2, 1):
        txl.assign(acc, acc + _shfl_down(acc, delta))
    with txl.if_(lane == 0), txl.then_():
        tmp = txl.local_scalar("uint32")
        txl.ptx.atom.shared.add.u32(tmp, s_cnt.ptr_to([slot]), acc)
    _bar()
    total = _lds(s_cnt, slot)
    _bar()
    return total


def _m_scan(buf, off, n, thr, x, s_cnt, slot, lane, tid):
    acc = txl.local_scalar("uint32", init=txl.uint32(0))
    end = txl.Select(x < n, x, n)
    tlo = _t64(tid)
    with txl.serial(0, VNT) as j:
        base = tlo + txl.shift_left(txl.cast(j, "uint32"), 2)
        with txl.if_(base + txl.uint32(4) <= end), txl.then_():
            qa, qb, qc, qd = _ldg4(buf, off + base)
            txl.assign(acc, acc + _cvt2(qa, thr) + _cvt2(qb, thr) + _cvt2(qc, thr) + _cvt2(qd, thr))
        with txl.if_(txl.and_(base < end, base + txl.uint32(4) > end)), txl.then_():
            for q in range(4):
                with txl.if_(base + txl.uint32(q) < end), txl.then_():
                    kq = _ldg1(buf, off + base + txl.uint32(q))
                    txl.assign(acc, acc + _cvt2(kq, thr))
    with txl.if_(tid == 0), txl.then_():
        _sts(s_cnt, slot, txl.uint32(0))
    _bar()
    for delta in (16, 8, 4, 2, 1):
        txl.assign(acc, acc + _shfl_down(acc, delta))
    with txl.if_(lane == 0), txl.then_():
        tmp = txl.local_scalar("uint32")
        txl.ptx.atom.shared.add.u32(tmp, s_cnt.ptr_to([slot]), acc)
    _bar()
    total = _lds(s_cnt, slot)
    _bar()
    return total


def _wsum_excl(warp, s_wsum):
    acc = txl.local_scalar("uint32", init=txl.uint32(0))
    for w in range(32):
        with txl.if_(txl.cast(txl.int32(w), "uint32") < warp), txl.then_():
            txl.assign(acc, acc + _lds(s_wsum, txl.int32(w)))
    return acc


def _walk_take(buf, off, n, thr, cutoff, out, row_out, s_wsum, lane, tid):
    cntu = txl.local_scalar("uint32", init=txl.uint32(0))
    tlo = _t64(tid)
    with txl.serial(0, VNT) as j:
        base = tlo + txl.shift_left(txl.cast(j, "uint32"), 2)
        with txl.if_(base < n), txl.then_():
            with txl.if_(base + txl.uint32(4) <= n), txl.then_():
                k0, k1, k2, k3 = _ldg4(buf, off + base)
                for q in range(4):
                    kq = (k0, k1, k2, k3)[q]
                    take = txl.or_(kq > thr, txl.and_(kq == thr, base + txl.uint32(q) < cutoff))
                    with txl.if_(take), txl.then_():
                        txl.assign(cntu, cntu + txl.uint32(1))
            with txl.if_(base + txl.uint32(4) > n), txl.then_():
                for q in range(4):
                    with txl.if_(base + txl.uint32(q) < n), txl.then_():
                        kq = _ldg1(buf, off + base + txl.uint32(q))
                        take = txl.or_(kq > thr, txl.and_(kq == thr, base + txl.uint32(q) < cutoff))
                        with txl.if_(take), txl.then_():
                            txl.assign(cntu, cntu + txl.uint32(1))
    warp = txl.shift_right(txl.cast(tid, "uint32"), 5)
    for delta in (1, 2, 4, 8, 16):
        peer = _shfl_down(cntu, delta)
        txl.assign(cntu, txl.Select(lane + txl.int32(delta) < txl.int32(32), cntu + peer, cntu))
    with txl.if_(lane == 0), txl.then_():
        _sts(s_wsum, warp, cntu)
    _bar()
    total = _lds(s_wsum, warp)
    bo = txl.local_scalar("uint32", init=txl.uint32(0))
    txl.assign(bo, _wsum_excl(warp, s_wsum) + total - cntu)
    with txl.serial(0, VNT) as j:
        base = tlo + txl.shift_left(txl.cast(j, "uint32"), 2)
        with txl.if_(base < n), txl.then_():
            with txl.if_(base + txl.uint32(4) <= n), txl.then_():
                k0, k1, k2, k3 = _ldg4(buf, off + base)
                for q in range(4):
                    kq = (k0, k1, k2, k3)[q]
                    take = txl.or_(kq > thr, txl.and_(kq == thr, base + txl.uint32(q) < cutoff))
                    with txl.if_(take), txl.then_():
                        _stg32(out, row_out + txl.cast(bo, "int32"), txl.cast(base + txl.uint32(q), "int32"))
                        txl.assign(bo, bo + txl.uint32(1))
            with txl.if_(base + txl.uint32(4) > n), txl.then_():
                for q in range(4):
                    with txl.if_(base + txl.uint32(q) < n), txl.then_():
                        kq = _ldg1(buf, off + base + txl.uint32(q))
                        take = txl.or_(kq > thr, txl.and_(kq == thr, base + txl.uint32(q) < cutoff))
                        with txl.if_(take), txl.then_():
                            _stg32(out, row_out + txl.cast(bo, "int32"), txl.cast(base + txl.uint32(q), "int32"))
                            txl.assign(bo, bo + txl.uint32(1))


@txl.kernel()
def top_k_varlen(
    SCORES: txl.Tensor((NROW * NSLOT,), "float32"),
    SEQ_LEN: txl.Tensor((NROW,), "int32"),
    OUT: txl.Tensor((NROW * KMAX,), "int32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=NROW, block=NT))
    b = txl.cta_id()
    tid = txl.thread_id()
    lane = txl.lane_id()
    row_off = txl.cast(b, "uint32") * txl.uint32(NSLOT)
    row_out = txl.cast(b, "int32") * txl.int32(KMAX)
    pool = txl.smem_pool()
    s_cnt = pool.alloc((4,), "uint32")
    s_wsum = pool.alloc((32,), "uint32")
    n = txl.local_scalar("uint32")
    txl.ptx.ld.global_.b32(n, SEQ_LEN.ptr_to([b]))
    ni = txl.cast(n, "int32")
    with txl.if_(ni <= txl.int32(KMAX)), txl.then_():
        with txl.serial(tid, KMAX, step=NT) as i:
            v = txl.Select(i < ni, i, txl.int32(-1))
            _stg32(OUT, row_out + i, v)
    with txl.if_(ni > txl.int32(KMAX)), txl.then_():
        thr = txl.local_scalar("uint32", init=txl.uint32(0))
        for shift in range(31, -1, -1):
            cand = txl.bitwise_or(thr, txl.shift_left(txl.uint32(1), txl.int32(shift)))
            cntv = _count_scan(SCORES, row_off, n, cand, True, s_cnt, txl.int32((31 - shift) % 4), lane, tid)
            with txl.if_(cntv >= txl.uint32(KMAX)), txl.then_():
                txl.assign(thr, cand)
        cgt = _count_scan(SCORES, row_off, n, thr, False, s_cnt, txl.int32(0), lane, tid)
        neeq = txl.local_scalar("uint32", init=txl.uint32(0))
        txl.assign(neeq, txl.uint32(KMAX) - cgt)
        cut = txl.local_scalar("uint32", init=txl.uint32(0))
        for shift in range(16, -1, -1):
            candbit = txl.bitwise_or(cut, txl.shift_left(txl.uint32(1), txl.int32(shift)))
            mv = _m_scan(SCORES, row_off, n, thr, candbit, s_cnt, txl.int32((1 + shift) % 4), lane, tid)
            with txl.if_(mv < neeq), txl.then_():
                txl.assign(cut, candbit)
        cutoff = txl.local_scalar("uint32", init=txl.uint32(0))
        txl.assign(cutoff, cut + txl.uint32(1))
        _walk_take(SCORES, row_off, n, thr, cutoff, OUT, row_out, s_wsum, lane, tid)
