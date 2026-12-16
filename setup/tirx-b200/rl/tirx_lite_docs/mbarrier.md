# mbarrier objects and phases

An *mbarrier* is a 64-bit object in shared memory (8-byte aligned) that threads and asynchronous
operations signal and wait on (PTX ISA, *mbarrier*). This page summarizes its counting rules as used
through `txl.ptx` and `txl.cuda.mbarrier_wait`. The section titles cited are the manual's.

```python
bar = pool.alloc([1], "uint64", align=8)
with txl.if_(txl.thread_id() == 0), txl.then_():
    txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(count))
    txl.ptx.fence.mbarrier_init.release.cluster()     # make the initialization visible
txl.cuda.cta_sync()                                    # before any other thread uses the barrier
```

## State

An mbarrier keeps (*Contents of the mbarrier object*):

- the **current phase** (0, 1, 2, …), whose parity (`phase % 2`) is what waits name;
- the **pending arrival count** of the current phase, reset to the **expected arrival count** (the
  `count` given to `mbarrier.init`) when a phase completes;
- the **tx-count**, the number of outstanding asynchronous transaction units (bytes, for the bulk
  copies) that the current phase still waits for.

A phase completes when the pending arrival count **and** the tx-count are both zero (*Phase Completion
of the mbarrier object*); the barrier then moves to the next phase at once. `mbarrier.init` sets the
phase to 0 and the pending count to `count`, which must be in [1, 2^20 - 1]. An initialized barrier
must not be initialized again or used for other data until `mbarrier.inval` has been executed on it
(*Lifecycle of the mbarrier object*, *mbarrier.init*).

## Who arrives, and the init count

`count` is the number of **arrive-on operations** that complete one phase. Each of the following
performs arrive-on operations:

| Operation | Arrivals per execution |
| --- | --- |
| `mbarrier.arrive…(addr)` | 1 **per executing thread** (a full warp executing it gives 32) |
| `mbarrier.arrive…(addr, n)` | `n` per executing thread |
| `mbarrier.arrive.expect_tx…(addr, bytes)` | 1 per executing thread, after adding `bytes` to the tx-count |
| `cp.async.mbarrier.arrive.noinc(addr)` | 1 per executing thread, performed when that thread's prior `cp.async` copies complete |
| `cp.async.mbarrier.arrive(addr)` (no `.noinc`) | net 0: the pending count is first incremented by 1, then the asynchronous arrive decrements it |
| `tcgen05.commit…mbarrier::arrive::one(addr)` | 1 per executing thread, when that thread's prior `tcgen05.mma`/`cp`/`shift` complete |
| bulk / TMA copy with `.mbarrier::complete_tx::bytes` | none: it decrements the tx-count by the bytes it wrote (complete-tx) |

So the init count is the number of executions of arriving instructions per phase, counted per thread.
For example: a barrier signalled by one elected thread's `arrive.expect_tx` gets count 1; a barrier
on which 128 threads each execute `mbarrier.arrive` gets count 128; a barrier that one thread's
`tcgen05.commit` signals gets count 1; a barrier on which each of 64 threads executes
`cp.async.mbarrier.arrive.noinc` gets count 64 (*cp.async.mbarrier.arrive*, as in the instruction
example `cp_async_mbarrier.py`). An arrive that is executed by every lane of a warp where one arrival
was intended over-counts the phase.

## Transaction counts: `expect_tx` and `complete_tx`

A bulk or TMA copy given the barrier with `.mbarrier::complete_tx::bytes` decrements the tx-count by the
number of bytes it wrote when it completes (*complete-tx operation*). Some thread must add the same
number of bytes to the tx-count for that phase with *expect-tx*:

- `mbarrier.arrive.expect_tx(addr, bytes)`: expect-tx, then one arrive-on;
- `mbarrier.expect_tx(addr, bytes)`: expect-tx only, no arrival.

Expect-tx and complete-tx act on the barrier's phase that is current when they are performed. The
expect-tx for a phase is therefore made while that phase is still incomplete, typically by the thread
that issues the copies, before or together with issuing them (an `arrive.expect_tx` by that thread
both arms the phase and supplies its arrival). The bytes expected for a phase must equal the bytes its
copies deliver: otherwise the tx-count does not return to zero and the phase does not complete, or the
transactions are counted against a different phase. An expect-tx performed after the intended phase
has completed applies to the next phase.

## Waiting on a phase by parity

```python
txl.cuda.mbarrier_wait(bar.ptr_to([0]), parity)     # loops on mbarrier.try_wait.parity.acquire.cta
```

`mbarrier.try_wait.parity` / `test_wait.parity` take the **parity** (0 or 1) of the phase to wait for,
and are valid only for the current phase or the immediately preceding one (*mbarrier.test_wait /
mbarrier.try_wait*):

- Waiting with the parity of the **current, incomplete** phase blocks until that phase completes.
- Waiting with the parity of the **immediately preceding** phase returns at once.

On a freshly initialized barrier the current phase is 0. A wait with parity 0 therefore waits for the
first completion; a wait with parity 1 refers to the phase before it and returns immediately. The
instruction uses only the parity of the operand; pass `phase % 2` (or `phase & 1`). The `.acquire` semantics
(the default, and what `mbarrier_wait` uses) make the writes released by the arrivals visible to the
waiting thread.

For every phase, at least one `test_wait`/`try_wait` that returns true must be performed before any
arrive-on operation of the next phase (*Primary phase*). A thread that waits must not fall more than one
phase behind: a parity can only name the current or the previous phase.

## A ring of stages

A buffer reused by a producer and a consumer is commonly protected by two barriers per stage: a
**full** barrier (the data in the stage is ready) and an **empty** barrier (the consumer has finished
with it). With `S` stages, iteration `i` uses stage `s = i % S` and phase `(i // S) % 2` of that stage's
barriers. A generic two-role form, with counts that depend on who arrives:

```python
# init (one thread): full[s] with the number of producer arrivals per fill,
#                    empty[s] with the number of consumer arrivals per release.
with txl.serial(n_iter) as i:                      # producer
    s, ph = i % S, (i // S) % 2
    txl.cuda.mbarrier_wait(empty[s], ph ^ 1)       # first pass (ph = 0) returns at once on a fresh barrier
    ...fill stage s, then arrive on full[s] (or arm it with expect_tx and let the copies complete it)...
with txl.serial(n_iter) as i:                      # consumer
    s, ph = i % S, (i // S) % 2
    txl.cuda.mbarrier_wait(full[s], ph)
    ...use stage s, then arrive on empty[s] (or tcgen05.commit to it)...
```

The producer's first wait on each `empty[s]` uses parity 1, the preceding phase of a fresh barrier, so
it does not block; from the second pass on it waits for the consumer's release. Each side flips the
parity it waits for every `S` iterations.

`txl` also provides wrappers over these barriers: `txl.MBarrier`, `txl.TMABar` (signalled by
`arrive.expect_tx`), `txl.TCGen05Bar` (signalled by `tcgen05.commit`) and `txl.Pipeline` (a full/empty
pair); see the API index for their signatures.
