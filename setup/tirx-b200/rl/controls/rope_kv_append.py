"""Operator-only reference kernel for rope_kv_append; never exposed to rollout workspaces.

Written for the task in TIRx-lite. One warp appends one new token: it counts the sequences that start at or
before the token to find its own, derives the cache position from that, and writes the 8 heads one after the
other. Lane l rotates the pairs 2 l and 2 l + 1 of a key in FP32 and copies 4 channels of the value. Tokens
from OFFSETS[B] on are padding, whose warps write nothing.
"""
import tirx_kernels.tirx_lite as txl

B = 32
T = 8192
HKV = 8
D = 128
PAGE = 64
P = 512
MAXP = 64
MAXL = MAXP * PAGE
WARPS = 8


def widen(word):
    """The two BF16 halves of a word as FP32."""
    halves = txl.alloc_local((2,), "uint16")
    values = txl.alloc_local((2,), "float32")
    txl.ptx.mov.b32(halves[0], halves[1], word)
    txl.ptx.cvt.f32.bf16(values[0], halves[0])
    txl.ptx.cvt.f32.bf16(values[1], halves[1])
    return values


@txl.kernel()
def rope_kv_append(K_NEW: txl.Tensor((T, HKV, D), "bfloat16"), V_NEW: txl.Tensor((T, HKV, D), "bfloat16"),
                   ROPE: txl.Tensor((MAXL, D // 2, 2), "float32"), OFFSETS: txl.Tensor((B + 1,), "int32"),
                   POS: txl.Tensor((B,), "int32"), PAGE_TABLE: txl.Tensor((B, MAXP), "int32"),
                   KV_CACHE: txl.Tensor((2, P, PAGE, HKV, D), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=T // WARPS, block=WARPS * 32))
    token = txl.cta_id() * WARPS + txl.warp_id()
    lane = txl.lane_id()
    # The sequence whose tokens hold this one: the last that starts at or before it (empty ones come before).
    sequence = txl.local_scalar("int32", init=txl.int32(-1))
    start = txl.local_scalar("int32", init=txl.int32(0))
    end = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(end, OFFSETS.ptr_to([B]))
    with txl.if_(token < end), txl.then_():
        with txl.serial(B) as b:
            offset = txl.local_scalar("int32")
            txl.ptx.ld.global_.s32(offset, OFFSETS.ptr_to([b]))
            with txl.if_(offset <= token), txl.then_():
                txl.assign(sequence, b)
                txl.assign(start, offset)
        cached = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(cached, POS.ptr_to([sequence]))
        position = txl.local_scalar("int32", init=cached + token - start)
        page = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(page, PAGE_TABLE.ptr_to([sequence, position // PAGE]))
        row = position % PAGE
        angle = txl.alloc_local((4,), "float32")
        txl.ptx.ld.global_.v4.f32(angle[0], angle[1], angle[2], angle[3], ROPE.ptr_to([position, lane * 2, 0]))
        with txl.serial(HKV) as head:
            low = txl.local_scalar("uint32")
            high = txl.local_scalar("uint32")
            txl.ptx.ld.global_.b32(low, K_NEW.ptr_to([token, head, lane * 2]))
            txl.ptx.ld.global_.b32(high, K_NEW.ptr_to([token, head, D // 2 + lane * 2]))
            x, y = widen(low), widen(high)
            first = [x[i] * angle[2 * i] - y[i] * angle[2 * i + 1] for i in range(2)]
            second = [y[i] * angle[2 * i] + x[i] * angle[2 * i + 1] for i in range(2)]
            for values, channel in ((first, 0), (second, D // 2)):
                packed = txl.local_scalar("uint32")
                txl.ptx.cvt.rn.bf16x2.f32(packed, values[1], values[0])
                txl.ptx.st.global_.b32(KV_CACHE.ptr_to([0, page, row, head, channel + lane * 2]), packed)
            value = txl.alloc_local((2,), "uint32")
            txl.ptx.ld.global_.v2.b32(value[0], value[1], V_NEW.ptr_to([token, head, lane * 4]))
            txl.ptx.st.global_.v2.b32(KV_CACHE.ptr_to([1, page, row, head, lane * 4]), value[0], value[1])
