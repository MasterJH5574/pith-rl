"""Launch-deadline GPU test kernel (operator-only, never a submission): silu_hang.

The silu_and_mul control (rl/controls/silu_and_mul.py), unchanged, plus a busy wait in thread 0 of
CTA 0 of DELAY_CYCLES SM clock cycles (forever (2^62 cycles, decades) at the B200's ~1.9-2.0 GHz; longer at a lower clock)
whenever Y[0, 0] holds a BF16 NaN when the launch begins: every test case of an evaluation (the
output prefill) and a run_kernel run with --fill nan, never a timing launch. Its outputs are the
control's, so a launch that finishes is correct.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 768
D = 8192
VEC = 8
NEG_LOG2E = -1.4426950408889634
DELAY_CYCLES = 4611686018427387904


def low_half(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def high_half(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def silu_times(a, b):
    scaled = txl.local_scalar("float32")
    txl.ptx.mul.f32(scaled, a, txl.float32(NEG_LOG2E))
    e = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(e, scaled)
    denominator = txl.local_scalar("float32")
    txl.ptx.add.f32(denominator, e, txl.float32(1.0))
    silu = txl.local_scalar("float32")
    txl.ptx.div.rn.f32(silu, a, denominator)
    out = txl.local_scalar("float32")
    txl.ptx.mul.f32(out, silu, b)
    return out


@txl.kernel()
def silu_and_mul(X: txl.Tensor((ROWS, 2 * D), "bfloat16"), Y: txl.Tensor((ROWS, D), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=ROWS, block=D // VEC))
    token = txl.cta_id()
    col = txl.thread_id() * VEC
    gate = txl.alloc_local([4], "uint32")
    up = txl.alloc_local([4], "uint32")
    out = txl.alloc_local([4], "uint32")
    # The test's busy wait: thread 0 of CTA 0, while Y's first element still holds a BF16 NaN (the
    # evaluation's prefill of every test case; run_kernel's --fill nan), and never in the timing launches,
    # which find the previous launch's output there.
    with txl.if_(token == 0), txl.then_():
        with txl.if_(txl.thread_id() == 0), txl.then_():
            first = txl.alloc_local([4], "uint32")
            txl.ptx.ld.global_.nc.v4.b32(first[0], first[1], first[2], first[3], Y.ptr_to([0, 0]))
            with txl.if_(txl.bitwise_and(first[0], txl.uint32(0x7FFF)) > txl.uint32(0x7F80)), txl.then_():
                start = txl.local_scalar("uint64")
                txl.assign(start, txl.cuda.clock64())
                spins = txl.local_scalar("uint32")
                txl.assign(spins, txl.uint32(0))
                with txl.while_(txl.cuda.clock64() - start < txl.uint64(DELAY_CYCLES)):
                    txl.assign(spins, spins + txl.uint32(1))
    txl.ptx.ld.global_.nc.v4.b32(gate[0], gate[1], gate[2], gate[3], X.ptr_to([token, col]))
    txl.ptx.ld.global_.nc.v4.b32(up[0], up[1], up[2], up[3], X.ptr_to([token, col + D]))
    for p in range(4):
        lo = silu_times(low_half(gate[p]), low_half(up[p]))
        hi = silu_times(high_half(gate[p]), high_half(up[p]))
        txl.ptx.cvt.rn.bf16x2.f32(out[p], hi, lo)
    txl.ptx.st.global_.v4.b32(Y.ptr_to([token, col]), out[0], out[1], out[2], out[3])
