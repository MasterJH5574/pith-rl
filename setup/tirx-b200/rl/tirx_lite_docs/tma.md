# TMA tensor maps: limits

A tensor map (a 128-byte `CUtensorMap`) describes a global tensor and the box that one
`cp.async.bulk.tensor` copy moves (PTX ISA, *Tensor-map*, *Swizzling Modes*). In tirx-lite it is
encoded on the host before `txl.device_entry` and passed to the copy as an address; the instruction
example `tma_load_box.py` shows a complete load.

```python
x_map = txl.stack_alloca("tensormap", 1)
txl.cu_tensor_map_encode_tiled(
    x_map, "float32", 2, X.data,     # descriptor, dtype, rank, global address
    64, 64,                          # global dimensions, innermost first
    64 * 4,                          # global strides in bytes of dimensions 1 .. rank-1
    32, 16,                          # box dimensions, innermost first
    1, 1,                            # element strides
    0, 0, 2, 0)                      # interleave, swizzle, L2 promotion, OOB fill
```

The operands follow `cuTensorMapEncodeTiled` (CUDA driver API): `rank` global dimensions, `rank - 1`
global strides, `rank` box dimensions, `rank` element strides, then the interleave, swizzle,
L2-promotion and out-of-bounds-fill enums (and optionally a forced CUDA dtype). All sizes are
innermost dimension first, and the coordinates given to `cp.async.bulk.tensor` are innermost first as
well.

## Enum values

| Operand | Values |
| --- | --- |
| interleave | 0 none, 1 16 B, 2 32 B |
| swizzle | 0 none, 1 32 B, 2 64 B, 3 128 B (further 128 B variants with 32 B / 64 B atoms follow) |

## Requirements of `cuTensorMapEncodeTiled`

- `rank` is 1 to 5 (3 to 5 with interleave).
- The global address is 16-byte aligned (32-byte with 32 B interleave).
- Each global dimension is non-zero; each global stride is a multiple of 16 bytes and below 2^40.
  The stride of the innermost dimension is implicitly the element size and is not passed.
- Each box dimension is in [1, 256].
- Without interleave, the inner box extent in bytes, `box[0] * element size`, is a multiple of 16.
- **Without interleave and with a swizzle, the inner box extent in bytes must not exceed the swizzle
  span**: at most 32 bytes for 32 B swizzle, 64 for 64 B and 128 for 128 B. For example, a box of 128
  BF16 elements (256 bytes) along the inner dimension cannot use 128 B swizzle; a box of 64 BF16
  elements (128 bytes) can. A wider inner extent is loaded as several boxes.
- Element strides are in [1, 8].

## Shared-memory side

- The copy writes `box[0] * … * box[rank-1] * element size` bytes to shared memory, and this is the
  byte count that completes on the mbarrier (`.mbarrier::complete_tx::bytes`; see
  [mbarrier](mbarrier.md)).
- With swizzle, the pattern repeats from an aligned boundary (*Swizzling Modes*): 1024 bytes for 128 B
  swizzle, 512 for 64 B, 256 for 32 B. A destination at that boundary has swizzle base offset 0;
  otherwise the base offset is `(address / 128) % 8` (128 B), `% 4` (64 B) or `% 2` (32 B), which an
  MMA descriptor reading the tile must account for.
- The TMA copy writes shared memory through the async proxy ([memory proxies](memory_proxies.md)).
