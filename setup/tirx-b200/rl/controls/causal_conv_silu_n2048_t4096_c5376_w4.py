"""Operator-only reference kernel for shape n2048_t4096_c5376_w4 of causal_conv_silu (2048 sequences with 4096 tokens
of 5376 channels, most of them 0 to 4 tokens long); never exposed to rollout workspaces.

rl/controls/causal_conv_silu.py with this shape's constants; its docstring follows.

Written for the task in TIRx-lite (tirx_kernels 0.1.3 has no convolution). A thread owns 8 channels, and one of the
first T / 16 thread blocks computes 16 token rows in groups of 4. It loads the rows of the next group before it computes
a group, and keeps the three rows before the group in registers. A group inside one sequence is computed at once; any
other group row by row, with the history loaded from the state where a sequence starts. Every block copies OFFSETS to
shared memory to find its sequences. The last blocks write the new states of 4 sequences each. Rows from OFFSETS[N] on
are padding and are not written.
"""
import tirx_kernels.tirx_lite as txl

N = 2048
T = 4096
C = 5376
VEC = 8
CHUNK = 16
GROUP = 4
BLOCKS = T // CHUNK
STATES = 4
NEG_LOG2E = -1.4426950408889634


def widen(word, index):
    if index % 2 == 0:
        return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def load(words, pointer):
    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], pointer)


def store(pointer, words):
    txl.ptx.st.global_.v4.b32(pointer, words[0], words[1], words[2], words[3])


def silu(z):
    e = txl.local_scalar("float32")
    txl.ptx.mul.f32(e, z, txl.float32(NEG_LOG2E))
    txl.ptx.ex2.approx.ftz.f32(e, e)
    txl.ptx.add.f32(e, e, txl.float32(1.0))
    txl.ptx.rcp.approx.ftz.f32(e, e)
    y = txl.local_scalar("float32")
    txl.ptx.mul.f32(y, z, e)
    return y


@txl.kernel()
def causal_conv_silu(X: txl.Tensor((T, C), "bfloat16"), W: txl.Tensor((C, 4), "float32"),
                     BIAS: txl.Tensor((C,), "float32"), OFFSETS: txl.Tensor((N + 1,), "int32"),
                     STATE: txl.Tensor((N, 3, C), "bfloat16"), OUT: txl.Tensor((T + 3 * N, C), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=BLOCKS + N // STATES, block=C // VEC))
    cta = txl.cta_id()
    tid = txl.thread_id()
    col = tid * VEC
    offsets = txl.smem_pool().alloc((N + 4,), "int32", align=16)
    sequence = txl.local_scalar("int32", init=txl.int32(0))
    start = txl.local_scalar("int32", init=txl.int32(0))
    end = txl.local_scalar("int32", init=txl.int32(0))
    live = txl.local_scalar("int32")

    def copy_offsets():
        with txl.if_(tid < N // 4), txl.then_():
            part = txl.alloc_local([4], "int32")
            txl.ptx.ld.global_.v4.s32(part[0], part[1], part[2], part[3], OFFSETS.ptr_to([4 * tid]))
            txl.ptx.st.shared.v4.b32(offsets.ptr_to([4 * tid]), part[0], part[1], part[2], part[3])
        with txl.if_(tid == N // 4), txl.then_():
            last = txl.local_scalar("int32")
            txl.ptx.ld.global_.s32(last, OFFSETS.ptr_to([N]))
            txl.ptx.st.shared.b32(offsets.ptr_to([N]), last)
        txl.ptx.bar.sync(txl.uint32(0))
        txl.ptx.ld.shared.s32(live, offsets.ptr_to([N]))

    def bounds():
        txl.ptx.ld.shared.s32(start, offsets.ptr_to([sequence]))
        txl.ptx.ld.shared.s32(end, offsets.ptr_to([sequence + 1]))

    def find(row):
        """The sequence of this row: the last that starts at or before it (empty ones come before). N is a power of two."""
        txl.assign(sequence, txl.int32(0))
        for bit in reversed(range(N.bit_length() - 1)):
            offset = txl.local_scalar("int32")
            txl.ptx.ld.shared.s32(offset, offsets.ptr_to([sequence + (1 << bit)]))
            with txl.if_(offset <= row), txl.then_():
                txl.assign(sequence, sequence + (1 << bit))
        bounds()

    with txl.if_(cta < BLOCKS):
        with txl.then_():
            first = cta * CHUNK
            w = txl.alloc_local([VEC * 4], "float32")
            bias = txl.alloc_local([VEC], "float32")
            old = [txl.alloc_local([4], "uint32") for _ in range(3)]
            new = [txl.alloc_local([4], "uint32") for _ in range(GROUP)]
            ahead = [txl.alloc_local([4], "uint32") for _ in range(GROUP)]
            for i in range(VEC):
                txl.ptx.ld.global_.v4.f32(*[w[4 * i + j] for j in range(4)], W.ptr_to([col + i, 0]))
            for i in (0, 4):
                txl.ptx.ld.global_.v4.f32(*[bias[i + j] for j in range(4)], BIAS.ptr_to([col + i]))
            for j in range(3):
                load(old[j], X.ptr_to([txl.max(first - 3 + j, 0), col]))
            for i in range(GROUP):
                load(ahead[i], X.ptr_to([first + i, col]))
            copy_offsets()

            def output(rows, row):
                """The output row whose token row is the last of these four."""
                out = txl.alloc_local([4], "uint32")
                for p in range(4):
                    y = []
                    for c in (2 * p, 2 * p + 1):
                        z = txl.local_scalar("float32", init=bias[c])
                        for j in range(4):
                            txl.ptx.fma.rn.f32(z, w[4 * c + j], widen(rows[j][p], c), z)
                        y.append(silu(z))
                    txl.ptx.cvt.rn.bf16x2.f32(out[p], y[1], y[0])
                store(OUT.ptr_to([row, col]), out)

            with txl.if_(first < live), txl.then_():
                find(first)
                for j in range(3):
                    with txl.if_(first - 3 + j < start), txl.then_():
                        load(old[j], STATE.ptr_to([sequence, first - start + j, col]))
                with txl.serial(CHUNK // GROUP) as g:
                    row = first + g * GROUP
                    for i in range(GROUP):
                        for p in range(4):
                            txl.assign(new[i][p], ahead[i][p])
                    with txl.if_(g < CHUNK // GROUP - 1), txl.then_():
                        for i in range(GROUP):
                            load(ahead[i], X.ptr_to([row + GROUP + i, col]))
                    with txl.if_(row + GROUP <= end):
                        with txl.then_():
                            rows = old + new
                            for i in range(GROUP):
                                output(rows[i:i + 4], row + i)
                            for j in range(3):
                                for p in range(4):
                                    txl.assign(old[j][p], new[GROUP - 3 + j][p])
                        with txl.else_():
                            for i in range(GROUP):
                                with txl.if_(row + i < live), txl.then_():
                                    with txl.if_(row + i >= end), txl.then_():
                                        find(row + i)
                                        for j in range(3):
                                            load(old[j], STATE.ptr_to([sequence, j, col]))
                                    output(old + [new[i]], row + i)
                                    for j in range(3):
                                        for p in range(4):
                                            txl.assign(old[j][p], (old + [new[i]])[j + 1][p])
        with txl.else_():
            copy_offsets()
            states = []
            for n in range(STATES):
                txl.assign(sequence, (cta - BLOCKS) * STATES + n)
                bounds()
                for j in range(3):
                    words = txl.alloc_local([4], "uint32")
                    row = txl.local_scalar("int32", init=end - 3 + j)
                    with txl.if_(row >= start):
                        with txl.then_():
                            load(words, X.ptr_to([row, col]))
                        with txl.else_():
                            load(words, STATE.ptr_to([sequence, row - start + 3, col]))
                    states.append(words)
            for n in range(STATES):
                for j in range(3):
                    store(OUT.ptr_to([T + 3 * ((cta - BLOCKS) * STATES + n) + j, col]), states[3 * n + j])
