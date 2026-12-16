# Memory proxies: generic and async

A *memory proxy* is the method an instruction uses to access memory. Two accesses to the same location
through different proxies are not ordered by ordinary synchronization alone: a *proxy fence* is needed
between them (PTX ISA, *Proxies*). On `sm_90` and later the two proxies that matter for shared-memory
data are the **generic proxy** and the **async proxy**. Unless the manual says otherwise, a memory
operation uses the generic proxy.

## Which instruction uses which proxy

| Instruction (`txl.ptx` family) | Shared-memory access | Proxy | Manual section |
| --- | --- | --- | --- |
| `ld`, `st`, `atom`, `red` (`.shared`, `.global`) | read / write | generic | *Proxies* (the default) |
| `ldmatrix`, `stmatrix` | read / write | generic | (the default) |
| `cp.async` (non-bulk: `cp.async.ca` / `cp.async.cg`, 4-16 bytes per thread) | write | **generic** (a weak memory operation) | *cp.async* |
| `tcgen05.alloc` (writes the TMEM address) | write | generic (a weak memory operation) | *tcgen05.alloc* |
| mbarrier operations, `tcgen05.commit` on its mbarrier | read-modify-write | generic | *tcgen05.commit* |
| `cp.async.bulk`, `cp.async.bulk.tensor` (TMA), `cp.reduce.async.bulk` | write (load to shared) or read (store from shared) | **async** | *Async Proxy* (data movement) |
| `tcgen05.mma` (A and B descriptors), `tcgen05.cp` (source) | read | **async** | *Shared Memory Accesses* (tcgen05) |
| `wgmma.mma_async` | read | **async** | *Async Proxy* (wgmma) |

Two points that are easy to get wrong:

- The non-bulk `cp.async` is asynchronous to the issuing thread but is **not** an async-proxy
  operation. The manual: "`cp.async` is treated as a weak memory operation performed in the generic
  proxy". Only the *bulk* copies (`cp.async.bulk…`, `cp.reduce.async.bulk…`) use the async proxy.
- "Asynchronous" (the thread continues before the operation completes) and "async proxy" (how memory is
  accessed) are separate properties. `tcgen05.ld`/`tcgen05.st` are asynchronous but access tensor
  memory, not shared memory.

## The proxy fence

```python
txl.ptx.fence.proxy.async_.shared__cta()        # fence.proxy.async.shared::cta
txl.ptx["fence.proxy.async.shared::cta"]()      # the same, subscript spelling
```

`fence.proxy.async` is a bi-directional fence between the generic proxy and the async proxy; the
`.shared::cta` form limits it to shared memory of the CTA, `.global` to global memory, and the form
without a state space covers all of them (*membar / fence*). It takes effect in the executing thread and
has no scope: it orders that thread's accesses through one proxy with its later accesses through the
other. To pass data to another thread, combine it with ordinary synchronization (a barrier or an
mbarrier) in the order shown below.

## Producer → consumer pairs

| Producer (writes shared memory) | Consumer (reads it) | What is required |
| --- | --- | --- |
| `st.shared` (generic) | `tcgen05.mma`, `tcgen05.cp`, a bulk/TMA store from shared memory (async) | each writing thread: its stores, then `fence.proxy.async.shared::cta`, then the synchronization with the issuing thread (e.g. `bar.sync`); the issuing thread issues the async operation after that synchronization |
| `cp.async` non-bulk (generic) | async-proxy reader | wait for the copies to complete (`cp.async.wait_group` / `wait_all`, or `cp.async.mbarrier.arrive` and an mbarrier wait), then `fence.proxy.async.shared::cta`, then the synchronization, as for `st.shared` |
| `st.shared` or `cp.async` (generic) | `ld.shared` (generic) | ordinary synchronization only (`bar.sync`, or an mbarrier phase); for `cp.async`, its completion first |
| TMA / `cp.async.bulk` load to shared (async) | `ld.shared` (generic) | wait for the mbarrier phase the copy completes (complete-tx). Completion of a bulk copy is followed by an implicit generic-async proxy fence, so no explicit fence is needed (*Async Proxy*) |
| TMA / `cp.async.bulk` load to shared (async) | `tcgen05.mma`, `tcgen05.cp` (async) | wait for the mbarrier phase the copy completes; both sides use the async proxy, so no proxy fence |
| `tcgen05.mma` / `tcgen05.cp` reading a buffer (async) | `st.shared` or `cp.async` overwriting that buffer (generic) | observe the reader's completion first (its `tcgen05.commit` mbarrier phase). The source of an MMA must not be modified before the MMA completes (*TensorCore 5th Generation Matrix Multiply and accumulate Operations*). Accesses to one location through two proxies need a proxy fence between them, so the writer executes `fence.proxy.async.shared::cta` after observing completion and before writing |
| `tcgen05.mma` / `tcgen05.cp` reading a buffer (async) | TMA load into that buffer (async) | observe the reader's completion (commit → mbarrier phase), then issue the load |
| bulk/TMA store reading shared memory (async) | `st.shared` overwriting the source | wait until the store has finished reading its source (`cp.async.bulk.wait_group.read`) before overwriting |

## A typical sequence: threads fill a tile, one thread issues an MMA

```python
txl.ptx.st.shared.v4.b32(tile.ptr_to([offset]), v0, v1, v2, v3)   # every thread, generic proxy
txl.ptx["fence.proxy.async.shared::cta"]()                        # every writing thread
txl.ptx.tcgen05.fence__before_thread_sync()
txl.ptx.bar.sync(txl.uint32(0))                                    # synchronize with the issuer
txl.ptx.tcgen05.fence__after_thread_sync()
with txl.if_(txl.thread_id() == 0), txl.then_():
    txl.ptx[MMA](d_tmem, a_desc, b_desc, idesc, 0, 0, 0, 0, False)  # async proxy reads the tile
```

The instruction examples `tcgen05_mma_tile.py`, `tcgen05_tmem_round_trip.py` and
`tcgen05_block_scale_tile.py` use this sequence.
