"""Patch the installed TIRx-lite (image build; tirx-kernels c4e9c3b; both files as in 14c672d), one named entry per fix.

Each entry of PATCHES is a list of (file under tirx_kernels/tirx_lite, unique old text, new text),
applied in ENABLED order; the files must be the pinned commit's bytes before (SOURCE_SHA256) and the
recorded bytes after (PATCHED_SHA256), or the build stops. To drop an entry (e.g. once its fix is
upstream and the pin moves past it), remove it from ENABLED and record the new PATCHED_SHA256.

- dir: txl.ptx and txl.cuda are proxies over the compiler's namespaces, so dir(txl.ptx) listed only
  the proxy's own `addr` and dir(txl.cuda) only `func_call`. This adds a __dir__ listing the wrapped
  namespace's names (txl.cuda leaves out the members it retires). TIRx-kernels #32 (4ce92291) made
  introspection see through the proxies (__wrapped__, __doc__), and #33/#34 carry the reinterpret and host-scratch
  fixes this file applied for image v13; dir() is still this patch's.

usage: patch_tirx_lite.py <site-packages>/tirx_kernels/tirx_lite <record.json>
"""
import hashlib
import json
from pathlib import Path
import sys

SOURCE_SHA256 = {'__init__.py': '73eb6349147de011c7a42e729095c4525abec39241913a3cec8696122496066b',
                 'entry.py': '12047ea8018d9dfa6996657ade8240479f0f16662880d07dbe690d5588c0bed6'}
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

PATCHES = {'dir': DIR_PATCHES}
ENABLED = ('dir',)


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
