# tirx-lite authoring guide

tirx-lite (txl) is the canonical source language for kernels in this package. It is a
traced DSL over TIRx. Instructions are spelled through `txl.ptx`, one call per PTX
instruction (see [Instruction calls](#instruction-calls-txlptx)); scalar arithmetic and
math intrinsics such as `txl.exp` are ordinary TIRx expressions (see
[Scalar expressions and math](#scalar-expressions-and-math)). The
[API index](#api-index) at the end lists the common names and their signatures, and the
`examples/` folder next to this file holds tiny kernels that each show one feature.

```python
# Do not enable `from __future__ import annotations` in a tirx-lite module. tirx-lite
# reads live annotations while tracing the function at decoration time.
import tirx_kernels.tirx_lite as txl


@txl.kernel()
def zero(out: txl.Tensor((txl.int64(),), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))
```

`@txl.kernel` returns a `txl.Kernel`. Its principal views are:

- `zero.func`: the pre-lowering TIRx `Function` used by analysis tools and
  package runners;
- `zero.mod`: an `IRModule` containing that function;
- `zero.compile()`: a runnable module compiled through the TIRx pipeline.

## Authoring contract

- Kernel entries use `@txl.kernel`; parser entry points and raw TIRx builder
  forwarding are not part of the author-facing API.
- Native `txl.Tensor`, `txl.Ptr`, and scalar type annotations define the entry ABI.
  TensorMap descriptors use `txl.Ptr(txl.TensorMap)`.
- Ordinary tensors use `txl.alloc_tensor(...)` and `txl.decl_tensor(...)` with
  the default layout. `txl.alloc_local(...)` is the shorthand for
  `txl.alloc_tensor(..., scope="local")`; writable scalars use `txl.local_scalar`.
  Tensor memory uses raw columns and PTX operations rather than `scope="tmem"`.
- `txl.cta_id`, `txl.warp_id`, `txl.lane_id`, and `txl.thread_id` are the entry-owned
  coordinates. `txl.specialize()` defines named warp roles when the schedule is
  warp-specialized.
- Shared memory is owned by the pool that `pool = txl.smem_pool()` returns. An
  allocation's `.data` pointer already includes its pool offset, so `data=t.data`
  aliases `t` itself; address an allocation through `t.ptr_to(...)` or `t.data`.
  `pool.offset_of(t)` returns the allocation's byte offset from the pool base as a
  trace-time Python `int`; it is needed only to re-base the pool onto storage it
  aliases or to compute the delta between two descriptor start addresses. PTX and
  CUDA instructions are spelled through `txl.ptx` and `txl.cuda`; higher-level
  reusable instruction sequences live under `txl.idioms`.
- Every kernel is checked against the low-level IR contract when it is traced.
  Keep the default `check_ir=True`. The contract rejects element reads and writes
  (`t[i]`) of `global`- and `shared`-scope tensors, tile operations, and
  `txl.cuda.func_call` outside `allowed_func_calls`. Move data between memory and
  registers with `txl.ptx` loads and stores at `ptr_to` addresses; subscripts are
  for `local` tensors. `allowed_func_calls` is only for a task that
  explicitly owns a named runtime-call exception.
- Statements and instruction calls traced from file-backed Python code carry
  TIRx source spans pointing to the kernel or helper line that emitted them;
  the resulting `Function` points to the `@txl.kernel` declaration.

You can learn tirx-lite APIs and complete implementation patterns from the canonical
modules under `tirx_kernels/`. Do not copy API spellings from historical TIRx
parser kernels.

## Native types and tracing

`txl.Tensor` and `txl.Ptr` are the native TIRx types. Tensor arguments accept
PyTorch tensors directly. Their dtype, rank, and shape constraints are checked
by the compiled host function, including when using the standalone CUDA host
backend. No Python shape-checking or data-pointer extraction wrapper is added.
Use `.data` for a tensor's base pointer and `.ptr_to(indices)` for an indexed
pointer; `indices` holds exactly one index per dimension (see
[Addressing tensors](#addressing-tensors)). `Ptr` parameters retain the native
raw-pointer calling convention. `txl.Tensor(shape, dtype)` takes the shape first;
scalar parameters are annotated with a dtype, such as `n: txl.int32` or `n: "int32"`.

Use standard dtype strings such as `"float16"`, `"bfloat16"`, and `"uint32"`,
and native enum members such as `txl.SwizzleMode.SWIZZLE_128B_ATOM` for swizzles.
Warp intrinsics retain their native `gpu_warp_*` names, and storage synchronization
uses `gpu_storage_sync`. `local_scalar` is forwarded directly to the native builder.

Use distinct symbolic dimensions for independent extents. Reuse the same Var
when tensors must agree or a dimension must equal a scalar argument:

```python
rows = txl.Var("rows", txl.int32)
cols = txl.Var("cols", txl.int32)

@txl.kernel()
def zero_matrix(
    out: txl.Tensor((rows, cols), txl.float32),
    rows: rows,
    cols: cols,
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=rows, block=32))
    with txl.serial((cols + 31) // 32) as iteration:
        col = iteration * 32 + txl.thread_id()
        with txl.if_(col < cols), txl.then_():
            txl.ptx.st.global_.f32(out.ptr_to([txl.cta_id(), col]), txl.float32(0))
```

Primitive expressions follow the native signatures: `txl.reinterpret(value,
ty=txl.uint32)`, `txl.cast(value, "int32")`, and
`txl.tensor_store(tensor, indices, value)`. Byte offsets specify their result
pointer type: `txl.ptr_byte_offset(ptr, offset, ty=txl.Ptr(txl.uint32, ptr.ty.scope))`.

The kernel decorator uses `IRBuilder.line_trace_scope` for source locations.
Native script APIs automatically insert void calls whenever an IRBuilder is
active, independently of line tracing; non-void expressions remain values.
Emission and source locations also work for helpers using the native `T` namespace. Instruction policies specific to lite remain in lite.
Ordinary Python control flow still executes while constructing the kernel;
`with txl.serial(...)` and `with txl.if_(...)` construct runtime control flow.
Control flow uses the native TIRx names directly: `if_`, `then_`, `else_`,
`while_`, `break_`, `continue_`, and `return_`. Enter `then_()` and optional
`else_()` frames inside `if_(condition)`:

```python
with txl.if_(condition):
    with txl.then_():
        ...
    with txl.else_():
        ...
```

Every statement inside `if_` must be inside its `then_()` or `else_()` frame. The
one-branch form `with txl.if_(condition), txl.then_():` is equivalent.

A traced value is an IR expression, not a Python number, so Python `if`, `while`,
`and`, `or`, and `not` cannot test it: `if i < n:` and `if i == 0:` both raise.
Use `txl.if_` for runtime branches, `&`, `|` and `txl.Not(...)` to combine
conditions, and `txl.Select` for a conditional value. Python `if` and `for` remain
right for trace-time values: plain ints, shapes and constants.

Loops are frames too, used with `with`; they are not Python iterables:

```python
with txl.serial(n) as i:              # i = 0 .. n-1 at run time
    ...
with txl.serial(start, stop) as i:    # i = start .. stop-1
    ...
with txl.unroll(4) as i:              # a loop the compiler fully unrolls
    ...
for j in range(4):                    # unrolled while tracing; j is a Python int
    ...
```

## Instruction calls (`txl.ptx`)

`txl.ptx` exposes the PTX ISA's instructions as attribute chains. The first
attribute names the instruction family; every further attribute is one
dot-separated modifier of the PTX spelling, and modifiers may appear in any order:

| PTX | txl |
| --- | --- |
| `ld.global.nc.v4.b32` | `txl.ptx.ld.global_.nc.v4.b32` |
| `and.b32` | `txl.ptx.and_.b32` |
| `fence.proxy.async.shared::cta` | `txl.ptx.fence.proxy.async_.shared__cta` |
| `shfl.sync.bfly.b32` | `txl.ptx.shfl_sync.bfly.b32` |

- A part that is a Python keyword takes a trailing underscore: `global_`, `and_`,
  `or_`, `not_`, `async_`. Without it (`txl.ptx.ld.global.b32`) the file is a
  Python syntax error.
- `::` is written `__` (`shared__cta`, `L2__cache_hint`).
- Some families join a multi-word mnemonic with underscores: `shfl_sync`,
  `redux_sync`, `vote_sync`, `elect_sync`, `st_bulk`, `st_async`, `red_async`,
  `cvt_pack`, `multimem_*` and `tensormap_*`. An unknown family name raises an
  error that lists the known families. In this image `dir(txl.ptx)` lists them too,
  as PTX spells them (`and`, `or`, `not` still take the underscore when written as
  attributes), and `dir()` of a partial chain lists the modifiers that may follow.
- The subscript form takes the PTX text after the family name, so `::` and keywords
  are written as in PTX: `txl.ptx["ld.global.nc.v4.b32"]`,
  `txl.ptx["fence.proxy.async.shared::cta"]`, `txl.ptx["shfl_sync.bfly.b32"]`. Its
  first word is still the family name, so `txl.ptx["shfl.sync.bfly.b32"]` fails.

Every instruction call is a statement in destination-passing style. Destinations
come first, then the sources, in the order of the PTX operand list; the call
returns nothing usable. There is one destination per vector lane:

```python
x = txl.local_scalar("float32")
txl.ptx.ld.global_.f32(x, src.ptr_to([i]))                    # x = src[i]
txl.ptx.fma.rn.f32(x, x, txl.float32(2), txl.float32(1))      # x = x * 2 + 1
txl.ptx.st.global_.f32(dst.ptr_to([i]), x)                    # dst[i] = x
r = txl.alloc_local([4], "float32")
txl.ptx.ld.global_.v4.f32(r[0], r[1], r[2], r[3], src.ptr_to([4 * j]))
s = txl.local_scalar("uint32")
txl.ptx.shfl_sync.bfly.b32(s, v, txl.uint32(16), txl.uint32(31), txl.uint32(0xFFFFFFFF))
```

- `shfl_sync.<mode>.b32(d, a, b, c, membermask)` gives each lane the `a` of a partner
  lane. `c` is not a width or a lane count: its bits 0-4 are the clamp, the last lane
  index that may be read (with `.up`, the first), and its bits 8-12 a segment mask (0: the
  warp is one segment).
  A lane whose partner is out of range receives its own `a`, without an error.
  The rules for one segment:

  | mode | partner lane | in range when | `c` for the whole warp |
  | --- | --- | --- | --- |
  | `.bfly` | lane xor `b` | partner <= clamp | 31 |
  | `.idx` | `b` | partner <= clamp | 31 |
  | `.down` | lane + `b` | partner <= clamp | 31 |
  | `.up` | lane - `b` | partner >= clamp | 0 |
- `ld.global_.f32(src.ptr_to([i]))` without a destination fails with "expects 2
  operand(s)". Binary operations take three operands: `and_.b32(d, a, b)`.
- A destination is writable storage: a `txl.local_scalar` or an element of a
  `txl.alloc_local` tensor.
- Required modifiers are those PTX requires: a rounding mode on `fma.f32`
  (`fma.rn.f32`), a rounding mode on a narrowing `cvt` (`cvt.rn.bf16.f32`).
  The error names the missing slot and its choices.
- Operand dtypes follow the type modifier. `.f32` operands must be `float32`; a
  bit-size modifier such as `.b32` accepts any 32-bit type. A scalar `.bf16`
  operand is its 16-bit pattern in a `uint16` value, and packed `.bf16x2`/`.f16x2`
  operands are `uint32`. To load a bfloat16 element and widen it:
  `txl.ptx.ld.global_.b16(h, src.ptr_to([i]))` with `h` a `uint16` scalar, then
  `txl.ptx.cvt.f32.bf16(x, h)`.
- `pred=condition` (keyword only) predicates the whole instruction: lanes where it is
  false do not execute it. Any comparison works there, such as `pred=i < 1` or
  `pred=i == 0`.
- `txl.ptx.addr(ptr, byte_offset)` forms an address operand at a byte offset from a
  pointer.

`txl.cuda` holds the CUDA-level operations, such as `txl.cuda.cta_sync()`,
`txl.cuda.warp_sync()`, `txl.cuda.block_idx("x")` and `txl.cuda.thread_idx("x")`.
Value-returning warp and memory intrinsics are retired there in favour of their
`txl.ptx` spellings; the error names the replacement.

## Addressing tensors

`t.ptr_to(indices)` returns the address of one element. `indices` is a list with
exactly one logical index per dimension, in the tensor's own row-major order:

```python
# a: txl.Tensor((rows, cols), "float32")
txl.ptx.ld.global_.f32(x, a.ptr_to([r, c]))     # one index per dimension
```

A single flat index into a multi-dimensional tensor fails with "The number of
indices ... does not match the shape of the tensor". To index a tensor as flat
storage, take a view first:

```python
flat = a.view(-1)                               # one dimension, same storage
txl.ptx.ld.global_.f32(x, flat.ptr_to([r * cols + c]))
```

- `t.view(*shape)` reshapes contiguous storage; the element count must stay the
  same, and one dimension may be `-1`.
- `t.view("uint32")` reinterprets the element type; the last dimension scales by the
  size ratio.
- `t.data` is the base pointer. `txl.ptr_byte_offset(ptr, offset, ty=...)` and
  `txl.ptx.addr(ptr, byte_offset)` offset a pointer by bytes.
- An unswizzled shared-memory allocation, `pool.alloc(shape, dtype)` on the pool
  from `txl.smem_pool()`, is a tensor and uses the same `ptr_to`, with the `.shared`
  instruction forms (`txl.ptx.st.shared.f32(s.ptr_to([i]), x)`). A swizzled one
  (`pool.alloc(shape, dtype, swizzle=...)`) is a `KTile` for a 3-D shape (index it
  by stage) or a `KTileView` for a 2-D shape, whose `ptr_to(row, col)` takes two
  indices.

## Local values

- `txl.local_scalar(dtype, init=None)` is one writable register. It is used
  directly, as an operand or a destination; it is a scalar and cannot be
  subscripted (`x[0]` fails with "PrimType does not support subscript").
- `txl.alloc_local([n], dtype)` is a register array. Its elements `r[k]` are
  operands and destinations; write one with `txl.assign(r[k], value)`.
  Python item assignment (`r[k] = value`) is not supported.
- `txl.assign(x, value)` also writes a `local_scalar`.
- A plain Python variable holds an expression that is re-emitted at every use.
  Bind a value that must be computed once (a load, a division, a warp collective,
  a snapshot of mutable state) to a `local_scalar`.

## Coordinates

`txl.cta_id()`, `txl.thread_id()`, `txl.warp_id()` and `txl.lane_id()` take no
arguments and are valid only after `txl.device_entry(...)`. `txl.cta_id()` is a
scalar for a one-dimensional grid and an array for a two- or three-dimensional grid
(`txl.cta_id()[0]` is x). `txl.thread_id()` is the flattened thread index in the CTA.

## Scalar expressions and math

Python operators on traced values build TIRx expressions: `+`, `-`, `*`, `/`, `//`,
`%`, comparisons, and the bitwise `&`, `|`, `^`, `~`, `<<`, `>>`. Python numbers
mix with them (`x * 2.0`). Constants of a given type are `txl.float32(1.5)`,
`txl.uint32(7)` and so on.

TIRx's math intrinsics are available on `txl` and lower to the CUDA math library:

| Expression | CUDA for `float32` |
| --- | --- |
| `txl.exp(x)`, `txl.exp2(x)`, `txl.exp10(x)` | `expf`, `exp2f`, `exp10f` |
| `txl.log(x)`, `txl.log2(x)`, `txl.log10(x)`, `txl.log1p(x)` | `logf`, `log2f`, `log10f`, `log1pf` |
| `txl.sqrt(x)`, `txl.rsqrt(x)` | `sqrtf`, `rsqrtf` |
| `txl.tanh(x)`, `txl.sigmoid(x)`, `txl.erf(x)` | `tanhf`, `1/(1+expf(-x))`, `erff` |
| `txl.pow(x, y)`, `txl.fabs(x)` | `powf`, `fabsf` |
| `txl.floor(x)`, `txl.ceil(x)`, `txl.round(x)`, `txl.trunc(x)` | `floorf`, `ceilf`, `nearbyintf`, `truncf` |
| `txl.max(a, b)`, `txl.min(a, b)` | comparison and select |
| `txl.Select(c, a, b)` | `c ? a : b` |

Store an intrinsic's result like any value: `txl.assign(y, txl.exp(x))`, or pass
it as an instruction operand. `txl.fma(a, b, c)` has no CUDA lowering; write a fused
multiply-add as `txl.ptx.fma.rn.f32(d, a, b, c)`.

Conversions: `txl.cast(value, "dtype")` converts the value;
`txl.reinterpret(value, ty=txl.uint32)` keeps the bits. A `float32` and its `uint32`
bit pattern are exchanged with `reinterpret`.

The PTX math instructions are also available through `txl.ptx`, with PTX's own
definitions and accuracy:

- `ex2.approx.f32` computes 2^x, not e^x, and `lg2.approx.f32` computes log2(x).
  Use e^x = 2^(x * log2(e)) and ln(x) = log2(x) * ln(2), with
  log2(e) = 1.4426950408889634 and ln(2) = 0.6931471805599453.
- `rcp.approx.f32` / `rcp.rn.f32` give 1/x, `sqrt.approx.f32` / `sqrt.rn.f32` the
  square root, `rsqrt.approx.f32` the reciprocal square root, `tanh.approx.f32`
  the hyperbolic tangent, and `div.rn.f32` / `div.approx.f32` the quotient.
- The `.approx` forms trade accuracy for speed; the PTX ISA manual gives each
  one's error bound. `.ftz` flushes subnormals to zero.

```python
y = txl.local_scalar("float32")
txl.ptx.mul.f32(y, x, txl.float32(1.4426950408889634))
txl.ptx.ex2.approx.ftz.f32(y, y)                              # y = e^x
```

A small helper is an ordinary Python function that emits instructions while the
kernel is traced:

```python
def exp_f32(dst, x):
    txl.ptx.mul.f32(dst, x, txl.float32(1.4426950408889634))
    txl.ptx.ex2.approx.ftz.f32(dst, dst)
```

## Launch configuration

Declare `txl.device_entry` inside the function with
`launch=txl.cuda.LaunchConfig(grid=..., block=..., cluster=...)` and optional
`kernel_attrs=txl.cuda.KernelAttributes(...)` for compile-time CUDA kernel attributes.
`grid` counts CTAs and `cluster` counts CTAs per cluster; `block` is a static
one-dimensional multiple of 32 in tirx-lite.
The raw TIRx API also supports three-dimensional blocks.

Launch expressions refer directly to the function's bound ABI parameters:

```python
@txl.kernel()
def zero(out: txl.Tensor((txl.int64(),), "float32"), n: "int32"):
    txl.device_entry(
        launch=txl.cuda.LaunchConfig(grid=(n + 127) // 128, block=128),
        kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
    )
    i = txl.cta_id() * 128 + txl.thread_id()
    with txl.if_(i < n), txl.then_():
        txl.ptx.st.global_.f32(out.ptr_to([i]), txl.float32(0))
```

A flat `txl.device_entry(...)` opens the device region for the remainder of the
traced function. Use `with txl.device_entry(...):` for an explicit boundary;
statements after the block run on the host. Each kernel requires exactly one
entry at function scope, outside TIR branches and loops. Device coordinate,
specialization, and shared-memory-pool helpers require an active device region.

Host preparation belongs before entry. For example, a normal helper can allocate
and encode TensorMap descriptors and return them to the function:

```python
@txl.kernel()
def kernel(a: txl.Tensor((txl.int64(),), "bfloat16"), num_ctas: "int32"):
    descriptors = prepare_descriptors(a)
    with txl.device_entry(launch=txl.cuda.LaunchConfig(grid=num_ctas, block=384)):
        kernel_body(a, descriptors)
```

The function is traced once at decoration time. Its emitted host code computes
launch values and prepares descriptors on each runtime invocation. Parameters
used only by launch configuration remain host arguments; only device-body
dependencies become GPU kernel parameters. The external call signature stays
the same when the grid changes between invocations.

The decorator accepts `allowed_func_calls` and `check_ir`. It no longer
accepts launch configuration or host preparation callbacks, and `host` is not a
special injected parameter. Move former launch factories into `device_entry`
and call preparation helpers directly from the function body.

The no-argument coordinate helpers remain entry-owned. `cta_id()` returns a
scalar for a one-dimensional authored grid and an array for a two- or
three-dimensional grid. Explicit hardware coordinates are also available as
`txl.cuda.block_idx("x")`, `txl.cuda.cluster_cta_id("x")`, and the other finite
CUDA index calls. Coordinates do not supply launch extents.

## Selecting shared-memory descriptors

`SmemDescriptor` and `KDesc` implement TVM's `__tvm_ffi_object__` conversion
protocol, so an FFI-backed expression constructor such as `txl.Select` accepts
either wrapper directly. Inside a kernel, given compatible tile views and a
runtime condition `choose_a`:

```python
a_desc = a_tile.mma_desc(major="k", mma_k=16)
b_desc = b_tile.mma_desc(major="k", mma_k=16)
selected = txl.Select(choose_a, a_desc, b_desc)
```

The conversion uses the existing scalar accessor for each type:

| Wrapper | Construction | Explicit scalar accessor |
| --- | --- | --- |
| `SmemDescriptor` | `txl.SmemDescriptor()`, then `.init(...)` | `.desc` |
| `KDesc` | `tile.mma_desc(...)` or the first result of `tile.encode(...)` | `.value` |

Both accessors remain available, and either `Select` arm may use an explicit
scalar expression. Initialize both descriptors before evaluating the selection;
conversion reads their local storage and does not initialize or snapshot it.

`selected` is a `uint64` IR expression usable as a raw MMA descriptor operand.
It does not carry `KDesc.k_step` or `KDesc.major`. Both candidates must match the
consuming instruction's operand layout and format. To select a nonzero k-tile,
apply each descriptor's offset before selection, for a trace-time integer `kp`:

```python
a_desc, a_off = a_tile.encode(major="k", mma_k=16)
b_desc, b_off = b_tile.encode(major="k", mma_k=16)
selected = txl.Select(choose_a, a_desc + a_off(kp), b_desc + b_off(kp))
```

## CUDA compiler settings

Pass the nested `backend_config` mapping to the factory and place it in the compile Target.
`txl.cuda.BackendConfig` is a `TypedDict` helper returning an ordinary dictionary:

```python
import tvm_tirx

config = {"cuda": txl.cuda.BackendConfig(
    arch="sm_100a", compiler="nvrtc",
    nvrtc=["--use_fast_math", "--ftz=false"],
)}
kernel = make_kernel(..., backend_config=config)
target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a", "backend_config": config})
executable = kernel.compile(target=target)
```

A factory that chooses Python code by architecture resolves its architecture
before tracing and records it on `txl.device_entry(..., backend_config=config)`.
Factories can use `runner.resolve_backend_config` to pin that architecture while
leaving unspecified compiler defaults inheritable. Entry keys override Target/tag
settings, which override backend defaults. Each toolchain
argument list replaces the inherited list, and `[]` clears it.

Registered `get_kernel`, `run_test`, and `prepare_bench` functions receive
`backend_config` as a keyword argument. `prepare_kernel_bench` requires an
explicit architecture for CPU preparation and defaults to NVCC. The prepared
benchmark carries that configuration into its GPU stage. Decorate cached
factories with `runner.cache_backend_config`; it keys the cache on stable JSON
snapshots, including the resolved architecture and target defaults. Compiler
settings do not belong in `prepare_data` unless it chooses architecture-dependent
data or descriptors.

The test, benchmark, and remote benchmark CLIs accept, for example,
`--backend-config '{"cuda":{"compiler":"nvcc","nvcc":["--ftz=false"]}}'`.
Remote requests serialize the same nested mapping; their architecture must agree
with the assigned server. Configuration boundaries copy mutable input lists.

## Asynchronous instructions: tcgen05, mbarrier, proxies, TMA

The `docs/` folder next to this file describes the asynchronous instruction families and the PTX
rules that govern them, as they are written through `txl.ptx`:

| Page | Contents |
| --- | --- |
| [docs/tcgen05.md](docs/tcgen05.md) | tensor memory: allocation, addresses, lane quadrants, `tcgen05.ld`/`st`/`wait`, `tcgen05.mma` operand forms (`disable_output_lane`, A in tensor memory), the instruction descriptor helper, `tcgen05.commit`, `tcgen05.fence` and ordering |
| [docs/memory_proxies.md](docs/memory_proxies.md) | which instructions access shared memory through the generic or the async proxy, and the fence or wait each producer/consumer pair needs |
| [docs/mbarrier.md](docs/mbarrier.md) | init counts and who arrives, `arrive` vs `arrive.expect_tx`, `cp.async.mbarrier.arrive.noinc`, tx-counts, phase parity, multi-stage rings |
| [docs/block_scaled_mma.md](docs/block_scaled_mma.md) | block-scaled `tcgen05.mma` kinds, the block-scaled instruction descriptor helper, the scale-factor layout in tensor memory, `tcgen05.cp` |
| [docs/tma.md](docs/tma.md) | tensor-map encoding operands and limits: box size, swizzle span, alignment |

## API index

Signatures of the common names. Other names of TIRx's script namespace resolve
through `txl` as well, except those tirx-lite rejects with an error that names the
replacement. In this image `dir(txl.ptx)` and `dir(txl.cuda)` list the instruction
namespaces.

Kernel and entry:

| Name | Signature |
| --- | --- |
| `txl.kernel` | `@txl.kernel()` (called, with parentheses); keywords `allowed_func_calls=()`, `check_ir=True` |
| `txl.device_entry` | `txl.device_entry(*, launch, kernel_attrs=None, backend_config=None)` |
| `txl.cuda.LaunchConfig` | `LaunchConfig(*, grid, block, cluster=None, ...)`; `block` is a static multiple of 32, at most 1024 |
| `txl.cuda.KernelAttributes` | `KernelAttributes(*, min_blocks_per_sm=None, ...)` |
| `txl.Tensor` | `txl.Tensor(shape, dtype)`, shape first |
| `txl.Ptr` | `txl.Ptr(element_type, scope="global")` |
| `txl.Var` | `txl.Var(name, ty)`: a symbolic dimension shared by annotations |

Coordinates (after `device_entry`, no arguments):

| Name | Value |
| --- | --- |
| `txl.cta_id()` | CTA index; an array for a 2-D or 3-D grid |
| `txl.thread_id()` | flattened thread index in the CTA |
| `txl.warp_id()` | warp index in the CTA (warp-uniform) |
| `txl.lane_id()` | lane index in the warp |
| `txl.cuda.block_idx(axis)`, `txl.cuda.thread_idx(axis)` | one hardware coordinate, `axis` in `"x"`, `"y"`, `"z"` |

Storage:

| Name | Signature |
| --- | --- |
| `txl.local_scalar` | `local_scalar(dtype="float32", init=None, *, name=None)` |
| `txl.alloc_local` | `alloc_local(shape, dtype="float32")` |
| `txl.alloc_tensor` | `alloc_tensor(shape, dtype="float32", data=None, ..., scope="global")`; pass `scope` by keyword |
| `txl.decl_tensor` | `decl_tensor(shape, dtype="float32", data=None, ..., scope="global")`: a tensor over existing storage; pass `scope` by keyword |
| `txl.assign` | `assign(dst, value)`: `dst` is a `local_scalar` or a local tensor element |
| `txl.smem_pool` | `smem_pool(base=None)`, once per kernel; returns the pool |
| pool `.alloc` | `pool.alloc(shape, dtype="float32", swizzle=None, align=0)`: a tensor when `swizzle` is `None`; with a swizzle, a 3-D shape gives a `KTile` (index it by stage) and a 2-D shape a `KTileView`, whose `ptr_to(row, col)` takes two indices |
| pool `.offset_of` | `pool.offset_of(t)`: trace-time byte offset (`int`) of an allocation from the pool base |
| `txl.uniform` | `uniform(x, *, width=32, lane=0)`: broadcast one lane's value to the warp |

Tensor methods and properties:

| Name | Meaning |
| --- | --- |
| `t.ptr_to(indices)` | address of one element; one index per dimension |
| `t.view(*shape)`, `t.view(dtype)` | reshape (same element count, one `-1` allowed) or reinterpret |
| `t.permute(*dims)`, `t.rearrange(pattern)` | reorder dimensions over the same storage |
| `t.data` | base pointer |
| `t.shape`, `t.dtype`, `t.scope()` | static properties |

Control flow (all used with `with`):

| Name | Signature |
| --- | --- |
| `txl.serial` | `serial(start, stop=None, *, step=None, unroll=None)`: `serial(n)` runs 0..n-1 |
| `txl.unroll` | `unroll(start, stop=None, *, step=None)` |
| `txl.if_`, `txl.then_`, `txl.else_` | `if_(condition)`, `then_()`, `else_()` |
| `txl.while_` | `while_(condition)` |
| `txl.break_`, `txl.continue_` | `break_()`, `continue_()` |

Expressions:

| Name | Signature |
| --- | --- |
| `txl.cast` | `cast(value, dtype)` |
| `txl.reinterpret` | `reinterpret(value, ty=dtype)` |
| `txl.Select` | `Select(cond, a, b)` |
| `txl.max`, `txl.min` | `max(a, b)`, `min(a, b)` |
| `txl.Not` | `Not(cond)` |
| math | `exp`, `exp2`, `exp10`, `log`, `log2`, `log10`, `log1p`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `erf`, `pow`, `fabs`, `floor`, `ceil`, `round`, `trunc` |
| `txl.ptr_byte_offset` | `ptr_byte_offset(ptr, byte_offset, *, ty)` |
| dtype constants | `txl.float32(v)`, `txl.bfloat16(v)`, `txl.float16(v)`, `txl.int32(v)`, `txl.uint32(v)`, `txl.int64(v)`, `txl.uint16(v)`, ... |

Instructions:

| Name | Form |
| --- | --- |
| `txl.ptx.<family>.<modifier>...` | `(destinations..., sources..., *, pred=None)` |
| `txl.ptx["<family>.<modifiers>"]` | the same call, with PTX's own spelling after the family |
| `txl.ptx.addr` | `addr(ptr, byte_offset)` |
| `txl.cuda.cta_sync()`, `txl.cuda.warp_sync()` | CTA and warp barriers |

Asynchronous-instruction helpers (see [the pages above](#asynchronous-instructions-tcgen05-mbarrier-proxies-tma)):

| Name | Signature |
| --- | --- |
| `txl.address_of` | `address_of(t[i])`: the address of one element, e.g. of a shared word or a local descriptor |
| `txl.cuda.mbarrier_wait` | `mbarrier_wait(bar_ptr, parity)`: loop on `mbarrier.try_wait.parity.acquire.cta` until the phase of that parity completes |
| `txl.SmemDescriptor` | `d = txl.SmemDescriptor()`, `d.init(smem_ptr, ldo, sdo, swizzle)` (offsets in 16-byte units), then `d.desc` (`uint64`) |
| `txl.cuda.tcgen05.encode_instr_descriptor` | `(ptr, *, d_dtype, a_dtype, b_dtype, M, N, K, trans_a, trans_b, n_cta_groups=1, neg_a=False, neg_b=False, sat_d=False, is_sparse=False)`: writes a dense `tcgen05.mma` instruction descriptor to `*ptr` |
| `txl.cuda.tcgen05.encode_instr_descriptor_block_scaled` | `(ptr, *, d_dtype, a_dtype, b_dtype, sfa_dtype, sfb_dtype, M, N, K, trans_a, trans_b, n_cta_groups=1, neg_a=False, neg_b=False, is_sparse=False)`: the block-scaled descriptor, scale-factor IDs 0 |
| `txl.idioms.decode_instr_descriptor` | `decode_instr_descriptor(value, *, block_scaled=False)`: the fields of a trace-time descriptor value |
| `txl.stack_alloca` | `stack_alloca("tensormap", 1)`: host storage for one tensor map, before `device_entry` |
| `txl.cu_tensor_map_encode_tiled` | `(descriptor, dtype, rank, data, *operands)`: `cuTensorMapEncodeTiled`'s operands, innermost first |
