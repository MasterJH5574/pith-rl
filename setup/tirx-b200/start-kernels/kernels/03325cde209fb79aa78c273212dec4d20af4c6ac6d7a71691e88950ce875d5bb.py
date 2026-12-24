import tirx_kernels.tirx_lite as txl

SCALE_LOG2 = 0.12751743074101903
NEG = -3.0e38


def first_key(offsets, row):
    first = txl.local_scalar("int32", 0)
    offset = txl.local_scalar("int32")
    for n in range(7):
        txl.ptx.ld.global_.s32(offset, offsets.ptr_to([n]))
        txl.assign(first, txl.Select(offset <= row, offset, first))
    return first


def mma(c, a, b0, b1):
    txl.ptx["mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"](
        c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3])


def quad(x, op):
    other = txl.local_scalar("float32")
    for delta in (1, 2):
        txl.ptx.shfl_sync.bfly.b32(other, x, txl.uint32(delta), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(x, op(x, other))


def load_q(Q, row0, head):
    q = [[txl.local_scalar("uint32") for _ in range(4)] for _ in range(8)]
    r, c = txl.lane_id() // 4, txl.lane_id() % 4 * 2
    for k in range(8):
        for i in range(4):
            txl.ptx.ld.global_.b32(q[k][i], Q.ptr_to([row0 + r + i % 2 * 8, head, k * 16 + i // 2 * 8 + c]))
    return q


def softmax(s, key0, rows, starts, m, total, o):
    column = txl.lane_id() % 4 * 2
    alpha = [txl.local_scalar("float32") for _ in range(2)]
    p = [txl.local_scalar("uint32") for _ in range(4)]
    for r in range(2):
        x = [s[n][2 * r + e] for n in range(2) for e in range(2)]
        top = txl.local_scalar("float32", txl.float32(NEG))
        for i in range(4):
            key = key0 + i // 2 * 8 + column + i % 2
            txl.assign(x[i], txl.Select(txl.And(starts[r] <= key, key <= rows[r]),
                                        x[i] * txl.float32(SCALE_LOG2), txl.float32(NEG)))
            txl.assign(top, txl.max(top, x[i]))
        quad(top, txl.max)
        txl.assign(top, txl.max(top, m[r]))
        shift = txl.local_scalar("float32", txl.Select(top > txl.float32(-1.0e38), top, txl.float32(0)))
        txl.ptx.ex2.approx.ftz.f32(alpha[r], m[r] - shift)
        txl.assign(m[r], top)
        txl.assign(total[r], total[r] * alpha[r])
        for i in range(4):
            txl.ptx.ex2.approx.ftz.f32(x[i], x[i] - shift)
            txl.assign(total[r], total[r] + x[i])
        for n in range(2):
            txl.ptx.cvt.rn.bf16x2.f32(p[2 * n + r], x[2 * n + 1], x[2 * n])
    for n in range(16):
        for i in range(4):
            txl.assign(o[n][i], o[n][i] * alpha[i // 2])
    return p


def store_o(O, o, total, row0, head):
    r, c = txl.lane_id() // 4, txl.lane_id() % 4 * 2
    word = txl.local_scalar("uint32")
    for i in range(2):
        quad(total[i], lambda a, b: a + b)
        inverse = txl.local_scalar("float32", txl.float32(1) / total[i])
        for n in range(16):
            txl.ptx.cvt.rn.bf16x2.f32(word, o[n][2 * i + 1] * inverse, o[n][2 * i] * inverse)
            txl.ptx.st.global_.b32(O.ptr_to([row0 + r + i * 8, head, n * 8 + c]), word)


def zeros(*shape):
    if len(shape) == 1:
        return [txl.local_scalar("float32", txl.float32(0)) for _ in range(shape[0])]
    return [zeros(*shape[1:]) for _ in range(shape[0])]


@txl.kernel()
def gqa_varlen_prefill(Q: txl.Tensor((2048, 32, 128), "bfloat16"), K: txl.Tensor((2048, 8, 128), "bfloat16"),
                       V: txl.Tensor((2048, 8, 128), "bfloat16"), CU_SEQLENS: txl.Tensor((8,), "int32"),
                       O: txl.Tensor((2048, 32, 128), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=128, block=128))
    row0 = txl.cta_id() * 16
    r, c = txl.lane_id() // 4, txl.lane_id() % 4 * 2
    rows = [row0 + txl.lane_id() // 4 + r * 8 for r in range(2)]
    starts = [first_key(CU_SEQLENS, row) for row in rows]
    tile0 = first_key(CU_SEQLENS, row0) // 16
    with txl.serial(8) as group:
        head = group * 4 + txl.warp_id()
        q = load_q(Q, row0, head)
        m = [txl.local_scalar("float32", txl.float32(NEG)) for _ in range(2)]
        total = zeros(2)
        o = zeros(16, 4)
        b = [txl.local_scalar("uint32") for _ in range(2)]
        low, high = txl.local_scalar("uint16"), txl.local_scalar("uint16")
        with txl.serial(tile0, txl.cta_id() + 1) as tile:
            key0 = tile * 16
            s = zeros(2, 4)
            for n in range(2):
                for k in range(8):
                    for i in range(2):
                        txl.ptx.ld.global_.b32(b[i], K.ptr_to([key0 + n * 8 + r, group, k * 16 + i * 8 + c]))
                    mma(s[n], q[k], b[0], b[1])
            p = softmax(s, key0, rows, starts, m, total, o)
            for n in range(16):
                for i in range(2):
                    txl.ptx.ld.global_.b16(low, V.ptr_to([key0 + i * 8 + c, group, n * 8 + r]))
                    txl.ptx.ld.global_.b16(high, V.ptr_to([key0 + i * 8 + c + 1, group, n * 8 + r]))
                    txl.assign(b[i], txl.bitwise_or(txl.cast(low, "uint32"), txl.shift_left(txl.cast(high, "uint32"), txl.uint32(16))))
                mma(o[n], p, b[0], b[1])
        store_o(O, o, total, row0, head)
