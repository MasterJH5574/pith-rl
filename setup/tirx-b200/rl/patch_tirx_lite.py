"""Patch the installed TIRx-lite (image build; tirx-kernels 4ce92291 only), one named entry per fix.

Each entry of PATCHES is a list of (file under tirx_kernels/tirx_lite, unique old text, new text),
applied in ENABLED order; the files must be the pinned commit's bytes before (SOURCE_SHA256) and the
recorded bytes after (PATCHED_SHA256), or the build stops. To drop an entry (e.g. once its fix is
upstream and the pin moves past it), remove it from ENABLED and record the new PATCHED_SHA256.

- dir: txl.ptx and txl.cuda are proxies over the compiler's namespaces, so dir(txl.ptx) listed only
  the proxy's own `addr` and dir(txl.cuda) only `func_call`. This adds a __dir__ listing the wrapped
  namespace's names (txl.cuda leaves out the members it retires). TIRx-kernels #32 (4ce92291) made
  introspection see through the proxies (__wrapped__, __doc__); dir() is still this patch's.
- host_scratch: the user's fork commit d42d660 (ruihang/txl-host-scratch), under review upstream:
  txl.local_scalar, txl.alloc_local and a non-global txl.alloc_tensor traced as host code (before
  txl.device_entry, or after a with-block entry closes) raise at trace time. On the host they lowered
  to a CUDA workspace the host then wrote through: the 2026-12-10 judge segfaults.
- reinterpret_constant: the user's fork commit 6547c50 (ruihang/txl-reinterpret-rvalue), under review
  upstream: txl.reinterpret of a constant folds to the target constant (or goes through a local
  temporary for a NaN), so CUDA codegen no longer prints *(T *)(&(-65536)), which nvcc rejected
  ("expression must be an lvalue").

The fork entries are the commits' insertions (both are insertions only), each anchored on the
unique base text before it.

usage: patch_tirx_lite.py <site-packages>/tirx_kernels/tirx_lite <record.json>
"""
import hashlib
import json
from pathlib import Path
import sys

SOURCE_SHA256 = {'__init__.py': '4342e3d098e227633c14c577d653aed15353bb745973871d29719534cfd46901',
                 'entry.py': '32f570dd876516b554486c67b0e8e99c608e01043f63e755ae7c8c3ca33c177d'}
PATCHED_SHA256 = {'__init__.py': 'd3a1be1acbb7a88d271c7c76a8989e3a478ef57f1b165eb8785c779a1f412e8a',
                  'entry.py': '12047ea8018d9dfa6996657ade8240479f0f16662880d07dbe690d5588c0bed6'}

DIR_PATCHES = [
    ('__init__.py', '''    def __getattr__(self, name):
        attr = getattr(object.__getattribute__(self, "_obj"), name)
        if name.startswith("__") and name.endswith("__"):
            return attr  # metadata such as __name__ / __signature__, not an instruction
        return _InstructionProxy(attr)
''', '''    def __getattr__(self, name):
        attr = getattr(object.__getattribute__(self, "_obj"), name)
        if name.startswith("__") and name.endswith("__"):
            return attr  # metadata such as __name__ / __signature__, not an instruction
        return _InstructionProxy(attr)

    def __dir__(self):
        # Image patch (pith-rl patch_tirx_lite.py): the wrapped namespace's names, e.g. txl.ptx's
        # instruction families or a chain's next modifiers, besides the proxy's own.
        return sorted(set(dir(object.__getattribute__(self, "_obj"))) | set(object.__dir__(self)))
'''),
    ('__init__.py', '''        return super().__getattr__(name)


cuda = _CUDAProxy(_T.cuda)
''', '''        return super().__getattr__(name)

    def __dir__(self):
        # Image patch (pith-rl patch_tirx_lite.py): retired members are not listed.
        return [name for name in super().__dir__() if name not in _RETIRED_CUDA_VALUE_MEMBERS]


cuda = _CUDAProxy(_T.cuda)
'''),]

FORK_PATCHES = {'host_scratch': [('__init__.py',
                   'from .entry import Kernel, cta_id, device_entry, kernel, lane_id, thread_id, warp_id\n',
                   'from .entry import Kernel, cta_id, device_entry, kernel, lane_id, thread_id, warp_id\n'
                   'from .entry import require_device_region as _require_device_region\n'),
                  ('__init__.py',
                   '    """\n'
                   '    if scope == "tmem":\n'
                   '        raise ValueError(\n'
                   '            \'tirx-lite does not support scope="tmem" buffers; use raw tcgen05 column '
                   "'\n"
                   '            "operands and txl.cuda.get_tmem_addr(...)"\n'
                   '        )\n'
                   '    if elem_offset not in (None, 0) or byte_offset not in (None, 0):\n'
                   '        raise ValueError("Use an explicitly offset pointer with ptr_byte_offset")\n',
                   '    """\n'
                   '    if scope == "tmem":\n'
                   '        raise ValueError(\n'
                   '            \'tirx-lite does not support scope="tmem" buffers; use raw tcgen05 column '
                   "'\n"
                   '            "operands and txl.cuda.get_tmem_addr(...)"\n'
                   '        )\n'
                   '    if elem_offset not in (None, 0) or byte_offset not in (None, 0):\n'
                   '        raise ValueError("Use an explicitly offset pointer with ptr_byte_offset")\n'
                   '    if scope != "global":\n'
                   '        _require_device_region(f\'a scope="{scope}" tensor\')\n'),
                  ('__init__.py',
                   '    """Consume the native emission receipt and return writable scalar storage."""\n',
                   '    """Consume the native emission receipt and return writable scalar storage."""\n'
                   '    _require_device_region("txl.local_scalar")\n'),
                  ('entry.py',
                   '    return session\n',
                   '    return session\n'
                   '\n'
                   '\n'
                   'def require_device_region(what: str) -> None:\n'
                   '    """Reject device-only storage traced as host code of a ``@txl.kernel`` body.\n'
                   '\n'
                   '    Statements before ``txl.device_entry`` (or after a ``with`` entry closes)\n'
                   '    are host code. Register or shared scratch there is not device storage: a\n'
                   '    local tensor lowers to a CUDA workspace allocation that the host then\n'
                   '    writes through, which crashes at run time instead of failing to compile.\n'
                   '    """\n'
                   '    if getattr(_TLS, "trace", None) is not None and getattr(_TLS, "session", None) is '
                   'None:\n'
                   '        raise RuntimeError(\n'
                   '            f"{what} outside txl.device_entry is host code: create register and shared '
                   '"\n'
                   '            "scratch after txl.device_entry(...), inside the device region"\n'
                   '        )\n')],
 'reinterpret_constant': [('__init__.py',
                           'from __future__ import annotations\n\n',
                           'from __future__ import annotations\n'
                           '\n'
                           'import math as _math\n'
                           'import struct as _struct\n'
                           '\n'),
                          ('__init__.py',
                           'from tvm_tirx.backend.cuda.layout import SwizzleMode\n',
                           'from tvm_tirx.backend.cuda.layout import SwizzleMode\n'
                           'from tvm_tirx.ir import FloatImm as _FloatImm\n'
                           'from tvm_tirx.ir import IntImm as _IntImm\n'),
                          ('__init__.py',
                           'from .entry import Kernel, cta_id, device_entry, kernel, lane_id, thread_id, '
                           'warp_id\n',
                           'from .entry import Kernel, cta_id, device_entry, kernel, lane_id, thread_id, '
                           'warp_id\n'
                           'from .entry import current as _current_session\n'),
                          ('__init__.py',
                           '    return _I.bind_(_T.stack_alloca(kind, size))\n\n\n',
                           '    return _I.bind_(_T.stack_alloca(kind, size))\n'
                           '\n'
                           '\n'
                           '_BITCAST_FORMATS = {\n'
                           '    "int8": "b",\n'
                           '    "uint8": "B",\n'
                           '    "int16": "h",\n'
                           '    "uint16": "H",\n'
                           '    "float16": "e",\n'
                           '    "int32": "i",\n'
                           '    "uint32": "I",\n'
                           '    "float32": "f",\n'
                           '    "int64": "q",\n'
                           '    "uint64": "Q",\n'
                           '    "float64": "d",\n'
                           '}\n'
                           '_BITS_FORMATS = {1: "B", 2: "H", 4: "I", 8: "Q"}\n'
                           '\n'
                           '\n'
                           'def _fold_bitcast(value, dtype):\n'
                           '    """The constant with ``value``\'s bits as ``dtype``, or None if not exactly '
                           'printable."""\n'
                           '    src, dst = _BITCAST_FORMATS.get(str(value.ty)), _BITCAST_FORMATS.get(dtype)\n'
                           '    if src is None or dst is None or _struct.calcsize(src) != '
                           '_struct.calcsize(dst):\n'
                           '        return None\n'
                           '    bits = _BITS_FORMATS[_struct.calcsize(src)]\n'
                           '    if isinstance(value, _IntImm):\n'
                           '        raw = _struct.pack(bits, value.value % (1 << (8 * '
                           '_struct.calcsize(src))))\n'
                           '    else:\n'
                           '        raw = _struct.pack(src, value.value)\n'
                           '    result = _struct.unpack(dst, raw)[0]\n'
                           '    if isinstance(result, float) and _math.isnan(result):\n'
                           '        return None  # codegen prints every NaN as the canonical one\n'
                           '    return getattr(_T, dtype)(result)\n'
                           '\n'
                           '\n'
                           'def reinterpret(value, *args, **kwargs):\n'
                           '    """Bit-cast ``value`` to ``ty``, also when ``value`` is a constant.\n'
                           '\n'
                           '    CUDA codegen prints the native op as ``*(T *)(&(value))``. Most operands\n'
                           '    are bound to a named temporary first, but a plain int or float constant is\n'
                           '    printed in place, and ``&(-65536)`` is not an lvalue, so nvcc rejects it.\n'
                           '    A constant of an 8- to 64-bit int or float dtype therefore folds to the\n'
                           '    target constant here, or goes through a local temporary when the result is\n'
                           '    a NaN, whose payload a printed constant would lose. Other operand and\n'
                           '    target dtypes (handles, bfloat16, ...) keep the native op.\n'
                           '    """\n'
                           '    call = _T.reinterpret(value, *args, **kwargs)\n'
                           '    operand = call.args[0]\n'
                           '    if not isinstance(operand, _IntImm | _FloatImm):\n'
                           '        return call\n'
                           '    if str(operand.ty) not in _BITCAST_FORMATS or str(call.ty) not in '
                           '_BITCAST_FORMATS:\n'
                           '        return call  # handles and narrow floats have their own codegen\n'
                           '    folded = _fold_bitcast(operand, str(call.ty))\n'
                           '    if folded is not None:\n'
                           '        return folded\n'
                           '    if _current_session(required=False) is None:\n'
                           '        return call  # host code: the LLVM host codegen takes constants as they '
                           'are\n'
                           '    temporary = local_scalar(str(operand.ty), init=operand)\n'
                           '    return _T.reinterpret(temporary, *args, **kwargs)\n'
                           '\n'
                           '\n')]}

PATCHES = {'dir': DIR_PATCHES, **FORK_PATCHES}
ENABLED = ('host_scratch', 'reinterpret_constant', 'dir')


def patch(texts, enabled=ENABLED):
    """{file: text} after the enabled entries, in order."""
    texts = dict(texts)
    for name in enabled:
        for file, old, new in PATCHES[name]:
            if texts[file].count(old) != 1:
                raise RuntimeError(f'{name}: tirx_lite/{file} does not have the expected text: '
                                   + old.splitlines()[0])
            texts[file] = texts[file].replace(old, new)
    return texts


def main(directory, record):
    directory = Path(directory)
    data = {file: (directory / file).read_bytes() for file in SOURCE_SHA256}
    before = {file: hashlib.sha256(raw).hexdigest() for file, raw in data.items()}
    if before == PATCHED_SHA256:  # a resumed build container
        print('already patched', directory)
        return
    if before != SOURCE_SHA256:
        raise RuntimeError(f'{directory} is not the pinned tirx-kernels tirx_lite (sha256 {before})')
    patched = patch({file: raw.decode() for file, raw in data.items()})
    after = {file: hashlib.sha256(text.encode()).hexdigest() for file, text in patched.items()}
    if after != PATCHED_SHA256:
        raise RuntimeError(f'patched {directory} has sha256 {after}, expected {PATCHED_SHA256}')
    for file, text in patched.items():
        (directory / file).write_text(text)
    Path(record).write_text(json.dumps({'directory': str(directory), 'source_sha256': before,
                                        'patched_sha256': after, 'patches': list(ENABLED)}, indent=2) + '\n')
    print('patched', directory, list(ENABLED))


if __name__ == '__main__':
    main(*sys.argv[1:])
