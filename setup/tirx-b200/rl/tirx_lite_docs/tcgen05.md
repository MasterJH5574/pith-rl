# Tensor memory and `tcgen05`

This page describes the fifth-generation tensor-core instructions (`tcgen05.*`) as they are written
through `txl.ptx`, together with the PTX rules that govern them. The PTX ISA manual is the reference;
the section titles cited below are those of its chapter *TensorCore 5th Generation Family
Instructions*. Related pages: [memory proxies](memory_proxies.md), [mbarrier](mbarrier.md),
[block-scaled MMA](block_scaled_mma.md) and [TMA tensor maps](tma.md).

Instruction examples that show these rules in complete one-tile kernels, when the knowledge base
provides them: `tcgen05_mma_tile.py` (shared-memory A and B), `tcgen05_tmem_round_trip.py`
(`tcgen05.st`, an MMA reading A from tensor memory, `tcgen05.ld`) and `tcgen05_block_scale_tile.py`
(`tcgen05.cp` and a block-scaled MMA).

## Tensor memory

Tensor memory (TMEM) is a per-CTA on-chip memory used by the `tcgen05` instructions. On `sm_100a` it
has 128 rows, called *lanes*, and 512 *columns*; each cell is 32 bits (*Tensor Memory*).

A TMEM address is a 32-bit value with two fields: the lane index in bits 31..16 and the column index
in bits 15..0 (figure *Tensor Memory Layout and Addressing*). The address returned by an allocation
names lane 0 and the first allocated column; add `column` for a column offset and `lane << 16` for a
lane offset:

```python
taddr = tmem + txl.shift_left(txl.cast(lane, "uint32"), txl.uint32(16)) + column
```

## Allocation and deallocation

Columns are allocated with `tcgen05.alloc` and released with `tcgen05.dealloc`
(*Tensor Memory Allocation and Management Instructions*):

```python
slot = pool.alloc([1], "uint32", align=4)                       # receives the TMEM address
txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](txl.address_of(slot[0]), txl.uint32(128))
...
txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(128))
txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()   # optional, see below
```

- **Who executes them.** `alloc`, `dealloc` and `relinquish_alloc_permit` are issued by one whole warp
  (*Issue Granularity*). They are `.sync.aligned`: every thread of the warp must execute the same
  instruction, with the same `nCols` (and, for `dealloc`, the same `taddr`), and no thread of the warp
  may have exited. Inside a branch the condition must be uniform across the warp, for example
  `txl.if_(txl.warp_id() == 0)`; an allocation under a condition such as `thread_id() == 0` runs it on
  one lane only, which is undefined behaviour.
- **Size.** `nCols` is a power of two in [32, 512]; allocating a column allocates all 128 lanes of it.
  The number of columns must not increase between two allocations in a CTA's execution order.
- **Result.** `alloc` writes the TMEM address of the allocation to the shared-memory word `dst`. That
  store is an ordinary weak store, so other threads read the address (`txl.ptx.ld.shared.u32`) only after
  synchronizing with the allocating warp. The examples use the `tcgen05` fence pair around a CTA barrier
  for this (see [Ordering](#ordering-across-threads)).
- **Deallocation.** All TMEM allocated in a kernel must be deallocated before the kernel exits. `taddr`
  must be the address of a previous allocation. Every access to the allocation, by any warp, must be
  ordered before the `dealloc`; the examples make each warp execute
  `tcgen05.fence::before_thread_sync`, a CTA barrier, and then the deallocating warp executes
  `tcgen05.fence::after_thread_sync` before `dealloc`.
- **Relinquish.** After any thread of a CTA executes `relinquish_alloc_permit`, the CTA must not execute
  `tcgen05.alloc` again.
- **One `cta_group`.** All `tcgen05` instructions in a kernel must use the same `.cta_group` qualifier.

## Who issues each instruction

From *Issue Granularity*, for `.cta_group::1`:

| Instruction | Issued by | Effect of one issue |
| --- | --- | --- |
| `tcgen05.mma`, `tcgen05.cp`, `tcgen05.shift`, `tcgen05.commit` | a single thread | one operation; every thread that executes the instruction issues its own operation |
| `tcgen05.alloc`, `tcgen05.dealloc`, `tcgen05.relinquish_alloc_permit` | one whole warp | one allocation operation |
| `tcgen05.ld`, `tcgen05.st`, `tcgen05.wait::ld`, `tcgen05.wait::st` | a whole warp (`.sync.aligned`) | the warp accesses its own lane quadrant |
| `tcgen05.fence::*` | each thread | orders that thread's `tcgen05` accesses |

`tcgen05.mma` has single-thread semantics (*tcgen05.mma*): place it, and `tcgen05.cp` and
`tcgen05.commit`, under a condition that is true for exactly one thread, such as
`txl.if_(txl.thread_id() == 0)`. Executed by a full warp, the same call issues 32 operations.

## Lane quadrants

`tcgen05.ld` and `tcgen05.st` access only part of tensor memory (*Access restrictions*). Tensor
memory is divided into four 32-lane quadrants, and the warp with index `w` within its warpgroup
(four consecutive warps; `w = warp_id % 4`) may access only lanes `32 w .. 32 w + 31`. All columns are
accessible to every warp.

| `warp_id % 4` | Accessible lanes |
| --- | --- |
| 0 | 0-31 |
| 1 | 32-63 |
| 2 | 64-95 |
| 3 | 96-127 |

A warpgroup is therefore needed to read or write all 128 lanes. The MMA, `tcgen05.cp` and the
allocation instructions are not subject to this restriction.

## `tcgen05.ld` and `tcgen05.st`

```python
regs = txl.alloc_local((32,), "uint32")
taddr = tmem + txl.shift_left(txl.cast((txl.warp_id() % 4) * 32, "uint32"), txl.uint32(16)) + col
txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*[regs[j] for j in range(32)], taddr)   # destinations first
txl.ptx.tcgen05.wait__ld.sync.aligned()                                               # before using regs
txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](taddr, *[regs[j] for j in range(32)])   # address first
txl.ptx.tcgen05.wait__st.sync.aligned()                                               # stores complete
```

- **Collective.** Both are `.sync.aligned` warp collectives: all 32 threads execute the same
  instruction, so they must not be placed under a per-thread condition.
- **Warp-uniform address.** Every thread of the warp must pass the same `taddr`, the base address of
  the collective access (*tcgen05.ld*, *tcgen05.st*). Build it from warp-uniform values (`warp_id()`,
  constants, the allocation address), not from `thread_id()` or `lane_id()`.
- **Shapes.** `.32x32b` accesses 32 lanes; thread `t` of the warp (its lane id) reads or writes lane
  `lane field + t`, and register `r` is column `column field + r`, for `.num` = `.x1` … `.x128`. The
  `.16x64b`, `.16x128b`, `.16x256b` and `.16x32bx2` shapes access 16 lanes with other register
  layouts; the manual gives each one in *Matrix fragments for shape …* (this copy has text forms,
  tagged `[text-layout: tcgen05-ldst-…]`).
- **Register count.** `.32x32b`, `.16x64b`, `.16x32bx2`: `num` registers; `.16x128b`: `2 num`;
  `.16x256b`: `4 num` (*tcgen05.ld*, table of vector sizes). `.pack::16b` (ld) packs two 16-bit
  elements of adjacent columns into one register; `.unpack::16b` (st) does the reverse.
- **Asynchronous.** Both are asynchronous (*Asynchronous Operations*). The tensor memory that a
  `tcgen05.ld` reads may be overwritten, by any thread, only after `tcgen05.wait::ld`. Data written
  by `tcgen05.st` is in tensor memory only after `tcgen05.wait::st`. Each `wait` covers all prior `ld` (or `st`) of the executing
  thread and is itself a warp collective.

## Matrix multiply: `tcgen05.mma`

`tcgen05.mma` computes `D = A * B + D` (or `D = A * B` when `enable_input_d` is false) on an
`M x N x K` tile. D is in tensor memory. A is in shared memory (a 64-bit matrix descriptor) or in
tensor memory (a 32-bit TMEM address). B is in shared memory (descriptor). The instruction is
asynchronous; its completion is observed through `tcgen05.commit` and an mbarrier.

Operand lists in `txl.ptx` (destination-passing order, as in the API index):

| Form | Operands |
| --- | --- |
| `tcgen05.mma.cta_group::1.kind::{f16,tf32,f8f6f4,i8}` | `d_tmem, a_desc, b_desc, idesc, l0, l1, l2, l3, enable_input_d` |
| same, A in TMEM | `d_tmem, a_tmem, b_desc, idesc, l0, l1, l2, l3, enable_input_d` |
| `tcgen05.mma.cta_group::1.kind::{mxf8f6f4,mxf4,mxf4nvf4}.block_scale.<vec>` | `d_tmem, a_desc, b_desc, idesc, sfa_tmem, sfb_tmem, enable_input_d` |
| same, A in TMEM | `d_tmem, a_tmem, b_desc, idesc, sfa_tmem, sfb_tmem, enable_input_d` |

`txl` picks the A-in-TMEM form when the second operand is a 32-bit TMEM address (`uint32`) and the
shared-memory form when it is a 64-bit descriptor (`uint64`, e.g. `SmemDescriptor.desc`).

**`disable_output_lane`** (`l0 … l3` above). The dense and integer forms take a vector of 32-bit
masks: 4 elements for `.cta_group::1`, 8 for `.cta_group::2` (*tcgen05.mma*). Bit `i` of the mask
(least significant bit of the first element = lane 0) set to 1 means TMEM lane `i` of D is not
updated. Pass `0, 0, 0, 0` to update every lane. In `txl` these elements are required operands of
the dense forms, and a call without them is rejected. The block-scaled forms have no
`disable_output_lane` operand.

**Instruction descriptor.** `idesc` is a 32-bit value that encodes the element types, the transpose
bits, M and N (*Instruction descriptor*). Encode it with the helper rather than by hand:

```python
idesc = txl.alloc_local((1,), "uint32")
txl.cuda.tcgen05.encode_instr_descriptor(
    txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16", b_dtype="bfloat16",
    M=128, N=64, K=16, trans_a=False, trans_b=False)        # optional: n_cta_groups, neg_a, neg_b, sat_d
```

It validates the type combination and the shape for the kind and raises at trace time on an invalid
one. `trans_a=False` / `trans_b=False` mean K-major operands. For block-scaled kinds use
`encode_instr_descriptor_block_scaled` ([block-scaled MMA](block_scaled_mma.md)).
`txl.idioms.decode_instr_descriptor(value, block_scaled=False)` unpacks a trace-time integer value
into its named fields.

**A in tensor memory.** With the A-in-TMEM form, row `m` of A is in the lane of row `m` of the data
path layout (for M = 128 with `.cta_group::1`, lane `m`; *Layout D*), and the K elements of the row
run along the columns, packed into 32-bit columns: for 16-bit types two elements per column, the
lower-indexed element in bits 15..0 (as in `tcgen05_tmem_round_trip.py`). The data is usually written
there with `tcgen05.st` by the warps that own those lanes.

**Shapes.** For `.cta_group::1`: `.kind::f16`/`tf32`/`f8f6f4` take M = 64 (N a multiple of 8 in
[8, 256]) or M = 128 (N a multiple of 16 in [16, 256]); `.kind::i8` takes M = 64 or 128 with N a
multiple of 16 in [16, 256] or N = 8, 24; the block-scaled kinds take M = 128 with N a multiple of 8
in [8, 256]. On `sm_100a`, K per dense instruction is fixed by the kind: 16 for `f16`, 8 for `tf32`,
32 for `f8f6f4`, `i8` and `mxf8f6f4`, 64 for `mxf4` and `mxf4nvf4` (*Matrix Shape*, which also lists
the `.cta_group::2`, sparse and `.ws` shapes; the descriptor helpers check these).

## Completion: `tcgen05.commit`

```python
txl.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](bar.ptr_to([0]))
```

`tcgen05.commit` makes an mbarrier track all prior asynchronous `tcgen05.mma`, `tcgen05.cp` and
`tcgen05.shift` operations initiated by the **executing thread**; when they complete, one arrive-on
(count 1) is signalled on the barrier (*tcgen05.commit*). It is issued by the same single thread that
issued those operations, and it implies `tcgen05.fence::before_thread_sync`. A barrier that receives
one commit per phase is initialized with count 1 ([mbarrier](mbarrier.md)). Consumers wait on the
barrier's phase and then execute `tcgen05.fence::after_thread_sync` before touching the results:

```python
txl.cuda.mbarrier_wait(bar.ptr_to([0]), phase)      # waits for parity `phase`
txl.ptx.tcgen05.fence__after_thread_sync()
txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](...)
```

## Ordering

**Same thread, pipelined pairs.** Some pairs of asynchronous `tcgen05` instructions issued by the same
thread (or the same warp) execute in issue order without any wait (*Pipelined tcgen05 Instructions*),
among them:

- `tcgen05.mma` → `tcgen05.mma` with the same accumulator address and shape (successive MMAs
  accumulating into one D);
- `tcgen05.cp` (writes) → `tcgen05.mma` (reads), same `cta_group`;
- `tcgen05.st` → `tcgen05.ld`, `tcgen05.st` → `tcgen05.st`, `tcgen05.ld` → `tcgen05.st`.

Instructions issued by different warps are never pipelined.

**Same thread, not pipelined.** Use the instruction's own completion mechanism (*Canonical
synchronization patterns*):

- `tcgen05.st` then an MMA that reads that TMEM data: `tcgen05.wait::st` between them;
- `tcgen05.ld` then an MMA that overwrites the loaded TMEM: `tcgen05.wait::ld` between them;
- an MMA then `tcgen05.ld` of its D: `tcgen05.commit`, wait on the mbarrier, then
  `tcgen05.fence::after_thread_sync`.

<a id="ordering-across-threads"></a>
**Across threads.** `tcgen05.fence::before_thread_sync` orders the executing thread's prior
asynchronous `tcgen05` operations before a following synchronization (a barrier, an mbarrier arrive, a
flag store); `tcgen05.fence::after_thread_sync` orders the following `tcgen05` operations after a
preceding synchronization (*Specialized Inter-thread Synchronization*, *tcgen05.fence*). A producer
whose operations are not pipelined with the consumer's must first wait for their completion
(*Non-pipelined instructions, different thread*). For example, four warps write A with `tcgen05.st` and
one thread then issues an MMA that reads it:

```python
txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](quadrant_addr, *a_regs)  # every warp, its own quadrant
txl.ptx.tcgen05.wait__st.sync.aligned()                                    # producer: stores complete
txl.ptx.tcgen05.fence__before_thread_sync()
txl.ptx.bar.sync(txl.uint32(0))                                            # the synchronization
txl.ptx.tcgen05.fence__after_thread_sync()
with txl.if_(txl.thread_id() == 0), txl.then_():
    txl.ptx[MMA](d_tmem, a_tmem, b_desc, idesc, 0, 0, 0, 0, False)         # consumer
```

**Shared memory.** `tcgen05.mma` and `tcgen05.cp` read shared memory through the *async proxy*
(*Shared Memory Accesses*). Data written to shared memory by ordinary stores needs
`fence.proxy.async.shared::cta` before it is synchronized to the issuing thread, and shared memory an
MMA or `tcgen05.cp` reads must not be overwritten until the operation has completed (observed through
its commit). See [memory proxies](memory_proxies.md).

**Tensor memory used by an MMA.** The A operand (when in TMEM) and the scale factors of a block-scaled
MMA are read asynchronously, and D is written asynchronously. Apart from the pipelined pairs above, a
TMEM region that an MMA reads must not be overwritten (by `tcgen05.st` or `tcgen05.cp`), and its D
region must not be read or written by other instructions, until the MMA's commit has been observed.
