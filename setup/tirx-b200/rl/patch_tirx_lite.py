"""Make dir() list the TIRx-lite instruction namespaces (image build; tirx-kernels 0.1.3 only).

txl.ptx and txl.cuda are proxies over the compiler's namespaces, so dir(txl.ptx) listed only the
proxy's own `addr` and dir(txl.cuda) only `func_call`: the instruction families looked absent. This
adds a __dir__ that lists the wrapped namespace's names (for txl.ptx its instruction families, and for
an instruction chain its valid next modifiers, as the compiler's own __dir__ reports them); txl.cuda
leaves out the members it retires. Nothing else changes: attribute access, calls and errors are the
upstream code's. The file must be the pinned release's bytes, or the build stops.

usage: patch_tirx_lite.py <site-packages>/tirx_kernels/tirx_lite/__init__.py <record.json>
"""
import hashlib
import json
from pathlib import Path
import sys

RELEASE_SHA256 = '664550bb95fbe19abbd6c383c009c1df5382b1e6f609b77cce1bc839794676d0'  # tirx-kernels 0.1.3
PATCHED_SHA256 = 'cdc9d723f9b1bf5f2db4275b67d6ced12cc936f312c327b32ed7e41e02aeebca'

PATCHES = [
    ('''    def __getattr__(self, name):
        return _InstructionProxy(getattr(object.__getattribute__(self, "_obj"), name))
''', '''    def __getattr__(self, name):
        return _InstructionProxy(getattr(object.__getattribute__(self, "_obj"), name))

    def __dir__(self):
        # Image patch (pith-rl patch_tirx_lite.py): the wrapped namespace's names, e.g. txl.ptx's
        # instruction families or a chain's next modifiers, besides the proxy's own.
        return sorted(set(dir(object.__getattribute__(self, "_obj"))) | set(object.__dir__(self)))
'''),
    ('''        return super().__getattr__(name)


cuda = _CUDAProxy(_T.cuda)
''', '''        return super().__getattr__(name)

    def __dir__(self):
        # Image patch (pith-rl patch_tirx_lite.py): retired members are not listed.
        return [name for name in super().__dir__() if name not in _RETIRED_CUDA_VALUE_MEMBERS]


cuda = _CUDAProxy(_T.cuda)
'''),
]


def patch(text):
    for old, new in PATCHES:
        if text.count(old) != 1:
            raise RuntimeError('tirx_lite/__init__.py does not have the expected text: ' + old.splitlines()[0])
        text = text.replace(old, new)
    return text


def main(path, record):
    path = Path(path)
    data = path.read_bytes()
    before = hashlib.sha256(data).hexdigest()
    if before == PATCHED_SHA256:  # a resumed build container
        print('already patched', path)
        return
    if before != RELEASE_SHA256:
        raise RuntimeError(f'{path} is not the pinned tirx-kernels release file (sha256 {before})')
    patched = patch(data.decode()).encode()
    path.write_bytes(patched)
    after = hashlib.sha256(patched).hexdigest()
    if after != PATCHED_SHA256:
        raise RuntimeError(f'patched {path} has sha256 {after}, expected {PATCHED_SHA256}')
    Path(record).write_text(json.dumps({'file': str(path), 'release_sha256': before, 'patched_sha256': after,
                                        'patch': 'dir() lists txl.ptx / txl.cuda names'}, indent=2) + '\n')
    print('patched', path, before[:12], '->', after[:12])


if __name__ == '__main__':
    main(*sys.argv[1:])
