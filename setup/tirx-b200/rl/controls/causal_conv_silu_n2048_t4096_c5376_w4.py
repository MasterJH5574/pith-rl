"""Operator-only reference kernel for shape n2048_t4096_c5376_w4 of causal_conv_silu (2048 sequences with 4096 tokens
of 5376 channels, most of them 0 to 4 tokens long); never exposed to rollout workspaces.

rl/controls/causal_conv_silu.py with this shape's constants; its docstring follows.

Written for the task in TIRx-lite (tirx_kernels 0.1.3 has no convolution). A thread owns 8 channels. The first T / 16
thread blocks compute 16 token rows each, one after the other, and keep the three rows before the current one in
registers: they load them once, from X or from the state of the sequence, and again from the state where a sequence
starts. The last N blocks write one sequence's new state each. Rows from OFFSETS[N] on are padding and are not written.
"""
import tirx_kernels.tirx_lite as txl

N = 2048
T = 4096
C = 5376
VEC = 8
CHUNK = 16
BLOCKS = T // CHUNK
NEG_LOG2E = -1.4426950408889634


def widen(word, index):
    if index % 2 == 0:
        return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def load(words, pointer):
    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], pointer)


def silu(z):
    e = txl.local_scalar("float32")
    txl.ptx.mul.f32(e, z, txl.float32(NEG_LOG2E))
    txl.ptx.ex2.approx.ftz.f32(e, e)
    txl.ptx.add.f32(e, e, txl.float32(1.0))
    y = txl.local_scalar("float32")
    txl.ptx.div.rn.f32(y, z, e)
    return y


@txl.kernel()
def causal_conv_silu(X: txl.Tensor((T, C), "bfloat16"), W: txl.Tensor((C, 4), "float32"),
                     BIAS: txl.Tensor((C,), "float32"), OFFSETS: txl.Tensor((N + 1,), "int32"),
                     STATE: txl.Tensor((N, 3, C), "bfloat16"), OUT: txl.Tensor((T + 3 * N, C), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=BLOCKS + N, block=C // VEC))
    cta = txl.cta_id()
    col = txl.thread_id() * VEC
    sequence = txl.local_scalar("int32", init=txl.int32(0))
    start = txl.local_scalar("int32", init=txl.int32(0))
    end = txl.local_scalar("int32", init=txl.int32(0))
    live = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(live, OFFSETS.ptr_to([N]))

    def bounds():
        txl.ptx.ld.global_.s32(start, OFFSETS.ptr_to([sequence]))
        txl.ptx.ld.global_.s32(end, OFFSETS.ptr_to([sequence + 1]))

    def find(row):
        """The sequence of this row: the last that starts at or before it (empty ones come before). N is a power of two."""
        txl.assign(sequence, txl.int32(0))
        for bit in reversed(range(N.bit_length() - 1)):
            offset = txl.local_scalar("int32")
            txl.ptx.ld.global_.s32(offset, OFFSETS.ptr_to([sequence + (1 << bit)]))
            with txl.if_(offset <= row), txl.then_():
                txl.assign(sequence, sequence + (1 << bit))
        bounds()

    def load_row(words, row):
        """Row `row` of X, or the state row in its place before the sequence's first token."""
        with txl.if_(row >= start):
            with txl.then_():
                load(words, X.ptr_to([row, col]))
            with txl.else_():
                load(words, STATE.ptr_to([sequence, row - start + 3, col]))

    with txl.if_(cta < BLOCKS):
        with txl.then_():
            first = cta * CHUNK
            with txl.if_(first < live), txl.then_():
                w = txl.alloc_local([VEC * 4], "float32")
                bias = txl.alloc_local([VEC], "float32")
                for i in range(VEC):
                    txl.ptx.ld.global_.v4.f32(*[w[4 * i + j] for j in range(4)], W.ptr_to([col + i, 0]))
                for i in (0, 4):
                    txl.ptx.ld.global_.v4.f32(*[bias[i + j] for j in range(4)], BIAS.ptr_to([col + i]))
                e = [txl.alloc_local([4], "uint32") for _ in range(4)]
                find(first)
                for j in range(3):
                    load_row(e[j], first - 3 + j)
                with txl.serial(CHUNK) as i:
                    row = first + i
                    with txl.if_(row < live), txl.then_():
                        with txl.if_(row >= end), txl.then_():
                            find(row)
                            for j in range(3):
                                load(e[j], STATE.ptr_to([sequence, j, col]))
                        load(e[3], X.ptr_to([row, col]))
                        y = []
                        for c in range(VEC):
                            z = txl.local_scalar("float32", init=bias[c])
                            for j in range(4):
                                txl.ptx.fma.rn.f32(z, w[4 * c + j], widen(e[j][c // 2], c), z)
                            y.append(silu(z))
                        out = txl.alloc_local([4], "uint32")
                        for p in range(4):
                            txl.ptx.cvt.rn.bf16x2.f32(out[p], y[2 * p + 1], y[2 * p])
                        txl.ptx.st.global_.v4.b32(OUT.ptr_to([row, col]), out[0], out[1], out[2], out[3])
                        for j in range(3):
                            for p in range(4):
                                txl.assign(e[j][p], e[j + 1][p])
        with txl.else_():
            txl.assign(sequence, cta - BLOCKS)
            bounds()
            for j in range(3):
                words = txl.alloc_local([4], "uint32")
                load_row(words, end - 3 + j)
                txl.ptx.st.global_.v4.b32(OUT.ptr_to([T + 3 * sequence + j, col]), words[0], words[1], words[2], words[3])
