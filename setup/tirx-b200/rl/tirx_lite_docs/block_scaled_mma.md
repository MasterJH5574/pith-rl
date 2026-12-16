# Block-scaled `tcgen05.mma`

The block-scaled kinds of `tcgen05.mma` multiply low-precision A and B whose elements are scaled by
per-block scale factors held in tensor memory: `D = (A * scale_A) * (B * scale_B) + D` (PTX ISA,
*Block Scaling for tcgen05.mma*). Everything on the [tcgen05 page](tcgen05.md) (single-thread issue,
`tcgen05.commit`, the async proxy for shared-memory operands, TMEM ordering) applies here too. The
instruction example `tcgen05_block_scale_tile.py`, when the knowledge base provides it, is a complete
one-tile kernel with these steps.

## Kinds, element types and scale vectors

| `.kind` | A / B element types | Scale type | Scale vector (`.scale_vec` / `.blockN`) | K per instruction (dense, `sm_100a`) |
| --- | --- | --- | --- | --- |
| `mxf8f6f4` | E4M3, E5M2, E2M3, E3M2, E2M1 | UE8M0 | `scale_vec::1X` = `block32`: one scale per row of A and per column of B for the K = 32 block | 32 |
| `mxf4` | E2M1 | UE8M0 | `scale_vec::2X` = `block32`: two scales per row/column, one per 32 K | 64 |
| `mxf4nvf4` | E2M1 | UE8M0 or UE4M3 | `scale_vec::2X` (`block32`) or `scale_vec::4X` (`block16`): one per 32 or 16 K; UE4M3 with `.block32` requires `sm_107f` | 64 |

(*Valid combinations of scale_vectorsize with types and MMA-Kind*, *Matrix Shape*.) `scale_A` is an
`M x SFA_N` matrix (SFA_N scales per row of A) and `scale_B` an `SFB_M x N` matrix (SFB_M scales per
column of B), with SFA_N = SFB_M = 1, 2 or 4 for `1X`, `2X`, `4X`. UE8M0 is an exponent-only format;
byte value `e` scales by 2^(e - 127), and `0xFF` is NaN (*Alternate Floating-Point Data Formats*;
the bias of 127 is the OCP MX convention, which the instruction example's exact results confirm).
`.scale_vec::NX` requires `sm_100a`; the `.block16`/`.block32` spellings require `sm_100f`
(*tcgen05.mma*, Target ISA Notes). `.kind::mxf4nvf4` must name its scale vector explicitly.

## The instruction

```python
MMA = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
txl.ptx[MMA](d_tmem, a_desc, b_desc, idesc, sfa_tmem, sfb_tmem, enable_input_d)
```

| Operand | Meaning |
| --- | --- |
| `d_tmem` | TMEM address of D (FP32) |
| `a_desc` or `a_tmem` | A in shared memory (64-bit matrix descriptor) or in TMEM (32-bit address) |
| `b_desc` | B in shared memory (64-bit matrix descriptor) |
| `idesc` | the 32-bit block-scaled instruction descriptor (below) |
| `sfa_tmem`, `sfb_tmem` | TMEM addresses of the scale-factor matrices of A and B |
| `enable_input_d` | false: `D = A*B` (scaled); true: accumulate into D |

There is no `disable_output_lane` operand in the block-scaled forms, unlike the dense kinds.
M is 128 for `.cta_group::1`, with N a multiple of 8 in [8, 256] (*Matrix Shape*).

## Instruction descriptor

The block-scaled descriptor has its own bit layout (*Instruction descriptor*, the `.kind::mxf8f6f4` and
`.kind::mxf4`/`mxf4nvf4` tables): A and B formats in bits 7-9 / 10-12, N >> 3 in bits 17-22, the scale
type in bit 23 (23-24 for the MXF4 kinds), **M >> 7** in bits 27-28, the scale-factor IDs in bits 4-5
(B) and 29-30 (A); several bits are reserved and must be 0. Encode it with the helper:

```python
idesc = txl.alloc_local((1,), "uint32")
txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
    txl.address_of(idesc[0]), d_dtype="float32",
    a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn",          # element types of A and B
    sfa_dtype="float8_e8m0fnu", sfb_dtype="float8_e8m0fnu",    # UE8M0 scales
    M=128, N=64, K=32, trans_a=False, trans_b=False)           # optional: n_cta_groups, neg_a, neg_b
```

- The kind follows from the dtypes: E4M3/E5M2/E2M3/E3M2 elements with `float8_e8m0fnu` scales give
  `mxf8f6f4`; `float4_e2m1fn` elements with `float8_e8m0fnu` scales give `mxf4`, and with
  `float8_e4m3fn` scales `mxf4nvf4`. Element dtype names: `float8_e4m3fn`, `float8_e5m2`,
  `float6_e2m3fn`, `float6_e3m2fn`, `float4_e2m1fn`. The helper raises at trace time on a combination
  or shape the kind does not support.
- `trans_a=False` / `trans_b=False` mean K-major A and B.
- The helper writes **SFA_ID = SFB_ID = 0**. To select another byte (or half-word) of the scale columns,
  set the fields afterwards: SFB_ID in bits 4-5 and SFA_ID in bits 29-30, for example
  `txl.assign(idesc[0], idesc[0] | txl.uint32((sfa_id << 29) | (sfb_id << 4)))` for trace-time integers.
- `txl.idioms.decode_instr_descriptor(value, block_scaled=True)` unpacks a trace-time integer
  descriptor into its fields, to check a hand-built one.

## Scale-factor layout in tensor memory

For `.cta_group::1` with M = 128 (*Scale Factor A ID*, *Scale Factor B ID*; this copy of the manual has
text forms of these figures, tagged `[text-layout: tcgen05-mma-scale-factor-…]`):

- **A:** scale factor `j` (K block `j`) of row `m` of A is the byte at TMEM lane `m % 32`, column
  `sfa_tmem + m // 32`, byte `SFA_ID + j` of the 32-bit cell (byte 0 = bits 0-7).
- **B:** scale factor `j` of column `n` of B is the byte at lane `n % 32`, column `sfb_tmem + n // 32`,
  byte `SFB_ID + j`.
- Each 32-lane quadrant (lanes 0-31, 32-63, 64-95, 96-127) holds the same copy; the manual states that
  the scale factors of B must be duplicated to all four 32-lane sub-partitions.
- Columns used: `M / 32` = 4 for A; `ceil(N / 32)` for B (up to 8 for N = 256).
- Valid IDs: `1X`: SF_ID 0-3 (one byte each, so one 32-bit column holds four independent scale
  sets); `2X`: SF_ID 0 or 2 (bytes `SF_ID`, `SF_ID + 1`); `4X`: SF_ID 0 (all four bytes).

## Putting scale factors into tensor memory

Two ways are available; both write the layout above.

**`tcgen05.cp` from shared memory** (*tcgen05.cp*): an asynchronous copy, issued by one thread, that
reads a shared-memory matrix described by a 64-bit matrix descriptor (the same format as the MMA
operands, built with `txl.SmemDescriptor().init(ptr, ldo=..., sdo=..., swizzle=...)`, offsets in
16-byte units) and writes TMEM starting at `taddr`:

```python
CP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
txl.ptx[CP](sfa_tmem, sf_desc.desc)          # (taddr, s_desc)
```

- A shape is lanes x bits per lane (*Data Movement Shape*): `.32x128b` copies 32 rows of 16 bytes
  (four 32-bit columns). With `.warpx4` (required for `.32x128b`) the 32 rows are multicast to all four
  lane quadrants: source row `r` lands in lanes `r`, `32 + r`, `64 + r` and `96 + r`, which is the
  duplication the scale layout needs. `.128x128b` and `.128x256b` cover 128 lanes of 128 or 256 bits,
  `.4x256b` 4 lanes of 256 bits; `.64x128b` needs `.warpx2::02_13` or `.warpx2::01_23`.
- With no swizzle, the canonical layout places row `r` at `start + (r % 8) * 16 + (r // 8) * SBO`;
  with SBO = 128 bytes the 32 rows are one contiguous 512-byte block, 16 bytes per row. Under that
  staging, the 1X scale of A row `m` with SFA_ID 0 is the shared-memory byte `16 (m % 32) + 4 (m // 32)`.
- `tcgen05.cp` reads shared memory through the async proxy: data written there by ordinary stores
  needs `fence.proxy.async.shared::cta` before the synchronization with the issuing thread
  ([memory proxies](memory_proxies.md)).
- `tcgen05.cp` followed by `tcgen05.mma` from the same thread (same `cta_group`) is a pipelined pair
  (*Pipelined tcgen05 Instructions*): the MMA can be issued right after the copy. A later
  `tcgen05.commit` by that thread also tracks the copy.

**`tcgen05.st` from registers**: each warp writes its own lane quadrant (*Access restrictions*), so to
duplicate the scales every warp of a warpgroup stores the same 32 x (columns) block into its quadrant.
`tcgen05.st` is not pipelined with an MMA issued by another thread: the storing warps execute
`tcgen05.wait::st`, `tcgen05.fence::before_thread_sync`, then synchronize with the issuing thread,
which executes `tcgen05.fence::after_thread_sync` before the MMA ([tcgen05, Ordering](tcgen05.md#ordering)).

## Lifetime of the scale columns

The MMA reads the scale columns asynchronously, like A in tensor memory. Scale columns that a
pending MMA may still read must not be overwritten, by `tcgen05.st` or by `tcgen05.cp`, until that
MMA's `tcgen05.commit` has been observed on its mbarrier, apart from the pipelined order of
`tcgen05.cp` → `tcgen05.mma` issued by one thread. Both `tcgen05.st` and `tcgen05.cp` write whole
32-bit cells, so storing scales for another SF_ID into the same columns also overwrites the bytes a
pending MMA reads; scales for a later MMA can go to other columns instead.
