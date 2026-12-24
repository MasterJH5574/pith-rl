"""The quick GPU check after a run that crashed or hung (remote_runner._canary), on the CUDA driver alone.

It does what the full check does (run_kernel.canary_stage: Torch computes arange(2**20) * 2 and its sum), without importing
Torch, which is most of the full check's time: a new process and a new context on the GPU, memory allocated there, kernels
that write, read and multiply 2**20 int64 values and add them up, and their result back on the host. Beyond it, every value is
compared and not only the sum, 1 GiB must be free, and the launches must end quickly (a GPU that other work still holds).

Only exit 0 with `gpu check ok` passes. Anything else is a doubt, never a verdict: the full check then decides.
"""
import array
import ctypes
import sys
import time

COUNT, BLOCK = 1 << 20, 256
SPARE = 1 << 30
SLOW_SECONDS = 0.5   # both launches; they take a few milliseconds
OK = 'gpu check ok'
PTX = b'''
.version 7.0
.target sm_70
.address_size 64
.visible .entry fill(.param .u64 px) {
  .reg .u32 %r<4>; .reg .u64 %d<5>;
  ld.param.u64 %d0, [px];
  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;
  mad.lo.u32 %r3, %r0, %r1, %r2;
  cvt.u64.u32 %d1, %r3; shl.b64 %d2, %d1, 3; add.u64 %d3, %d0, %d2;
  st.global.u64 [%d3], %d1;
  ret;
}
.visible .entry twice(.param .u64 px, .param .u64 py, .param .u64 ptotal) {
  .reg .u32 %r<4>; .reg .u64 %d<11>;
  ld.param.u64 %d0, [px]; ld.param.u64 %d1, [py]; ld.param.u64 %d2, [ptotal];
  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;
  mad.lo.u32 %r3, %r0, %r1, %r2;
  cvt.u64.u32 %d3, %r3; shl.b64 %d4, %d3, 3;
  add.u64 %d5, %d0, %d4; add.u64 %d6, %d1, %d4;
  ld.global.u64 %d7, [%d5]; mov.u64 %d8, 2; mul.lo.u64 %d9, %d7, %d8;
  st.global.u64 [%d6], %d9;
  atom.global.add.u64 %d10, [%d2], %d9;
  ret;
}
\x00'''


class Doubt(Exception):
    pass


def check(cuda):
    """Raises Doubt at the first thing that is not as it should be."""
    def call(name, *args):
        code = getattr(cuda, name)(*args)
        if code != 0:
            text = ctypes.c_char_p()
            cuda.cuGetErrorName(code, ctypes.byref(text))
            raise Doubt(f'{name} returned {(text.value or b"").decode(errors="replace")} ({code})')

    def allocated(size):
        pointer = ctypes.c_uint64()
        call('cuMemAlloc_v2', ctypes.byref(pointer), ctypes.c_size_t(size))
        return pointer

    def launch(name, *pointers):
        function = ctypes.c_void_p()
        call('cuModuleGetFunction', ctypes.byref(function), module, name)
        params = (ctypes.c_void_p * len(pointers))(*(ctypes.addressof(p) for p in pointers))
        call('cuLaunchKernel', function, COUNT // BLOCK, 1, 1, BLOCK, 1, 1, 0, None, params, None)

    device, context, module = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
    call('cuInit', 0)
    call('cuDeviceGet', ctypes.byref(device), 0)
    call('cuDevicePrimaryCtxRetain', ctypes.byref(context), device)
    call('cuCtxSetCurrent', context)
    spare = allocated(SPARE)
    call('cuMemFree_v2', spare)
    x, y, total = allocated(8 * COUNT), allocated(8 * COUNT), allocated(8)
    call('cuMemsetD8_v2', total, 0, ctypes.c_size_t(8))
    call('cuModuleLoadData', ctypes.byref(module), PTX)
    call('cuCtxSynchronize')
    started = time.monotonic()
    launch(b'fill', x)
    launch(b'twice', x, y, total)
    call('cuCtxSynchronize')
    seconds = time.monotonic() - started
    values, added = array.array('Q', bytes(8 * COUNT)), ctypes.c_uint64()
    call('cuMemcpyDtoH_v2', ctypes.c_void_p(values.buffer_info()[0]), y, ctypes.c_size_t(8 * COUNT))
    call('cuMemcpyDtoH_v2', ctypes.byref(added), total, ctypes.c_size_t(8))
    if values != array.array('Q', range(0, 2 * COUNT, 2)):
        raise Doubt('wrong values')
    if added.value != COUNT * (COUNT - 1):
        raise Doubt(f'wrong sum {added.value}')
    if seconds > SLOW_SECONDS:
        raise Doubt(f'the launches took {seconds:.2f} s')
    call('cuModuleUnload', module)
    for pointer in (x, y, total):
        call('cuMemFree_v2', pointer)
    call('cuDevicePrimaryCtxRelease_v2', device)
    return seconds


def main():
    try:
        seconds = check(ctypes.CDLL('libcuda.so.1'))
    except (Doubt, OSError, AttributeError) as error:
        print(f'gpu check: {error}')
        return 1
    print(f'{OK}; launches {seconds * 1000:.1f} ms')
    return 0


if __name__ == '__main__':
    sys.exit(main())
