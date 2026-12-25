"""A fix for the installed TIRx (tvm_tirx 3b42a814f): T.ptx.ld.local and T.ptx.st.local of a pointer.

A .local access takes an address inside the local window, while a pointer to an alloc_local array is a
generic address, like every C++ pointer. TIRx printed the pointer as it is, and the access faulted on the
GPU ("an illegal memory access"). With the fix the pointer goes through cvta.to.local.u64, as shared
memory's goes through __cvta_generic_to_shared. The operand's type decides: a typed pointer is converted,
while a uint64 or an opaque handle may hold an address that its author converted and stays as it is. A converted
address that its author gives a typed pointer type again is converted twice, which the checkers report.

The one copy of the fix, used in both places where a model's kernel is compiled:

- the sandbox image (rl/install_tirx_runtime.sh runs this file on the installed package);
- the GPU machine, whose TIRx is not ours to change: remote_runner.py mounts the patched files over the
  installed ones, read-only, in the sandboxes of the model's own runs.

The files must be the pinned commit's bytes before (SOURCE_SHA256) and the recorded bytes after
(PATCHED_SHA256), which are the bytes of the fix's commit in the TVM fork (ruihang/ptx-local-address). Any
other TIRx is left alone when it has the fix itself, and refused otherwise. To drop the patch once the pin
has the fix, remove this file, its line in install_tirx_runtime.sh and its uses in gpu_run.py and
remote_runner.py.

usage: tvm_tirx_patch.py <site-packages>/tvm_tirx <record.json>
"""
import hashlib
import json
import sys
from pathlib import Path

SOURCE_SHA256 = {'backend/cuda/ptx/engine.py': 'f54e8019252d6e62c4e685c231982f5c3e7a73919d4b465f380f427e30f83e0a',
                 'backend/cuda/ptx/__init__.py': '0db49a8e25e9c2c6243f4c1d8a3c9063115e027c369dd6952f269cf9a1f7da0d'}
PATCHED_SHA256 = {'backend/cuda/ptx/engine.py': '2377a779f790e6137f87d0bcb36f2efc80c83fb9b49f0ce72d9e7de3b152f28a',
                  'backend/cuda/ptx/__init__.py': '55030f720f22135a782346f7e2191be59347174f9ac6f6cf5486fdee823f409f'}
# What a TIRx that has the fix itself holds in engine.py, whatever else changed there: the rule by type. (An
# earlier form of the fix converted handles too, and does not have it.)
FIXED = 'if space == "local" and not _is_opaque_handle(ty):'

# (file under tvm_tirx, unique old text, new text), applied in order.
PATCHES = [
    ('backend/cuda/ptx/engine.py', '''from tvm_tirx.backend.cuda.codegen.utils import parse_str
''', '''from tvm_tirx.backend.cuda.codegen.schema import device_intrinsic
from tvm_tirx.backend.cuda.codegen.utils import parse_str
'''),
    ('backend/cuda/ptx/engine.py', '''_INT32_MIN = -(1 << 31)
''', '''_LOCAL_ADDRESS_OP_NAME = "tirx.cuda.cvta_generic_to_local"
_INT32_MIN = -(1 << 31)
'''),
    ('backend/cuda/ptx/engine.py', '''    op.expose()
''', r'''    op.expose()


def register_local_address() -> None:
    """Register the conversion of a C++ pointer to an address in the local window.

    The value form of ``T.ptx.cvta.to.local.u64``, which an address operand can
    hold as an expression, as ``cvta_generic_to_shared`` is for shared memory.
    """
    get_global_func("ir.RegisterOp")(
        _LOCAL_ADDRESS_OP_NAME, "Local-window address of a generic pointer"
    )
    register_op_attr(_LOCAL_ADDRESS_OP_NAME, "TCallEffectKind", _EFFECT_PURE)
    register_op_attr(_LOCAL_ADDRESS_OP_NAME, "TFixedReturnType", PrimType("uint64"))
    op = Op.get(_LOCAL_ADDRESS_OP_NAME)
    op.add_arg("ptr", "The generic pointer.")
    device_intrinsic(
        "cuda.cvta_generic_to_local",
        c_signature="(const void* p)",
        body=(
            "    uint64_t address;\n"
            '    asm("cvta.to.local.u64 %0, %1;" : "=l"(address) : "l"(p));\n'
            "    return address;"
        ),
        return_type="uint64_t",
        tvm_return_type="uint64",
    )
    op.expose()
'''),
    ('backend/cuda/ptx/engine.py', '''def _coerce_address(entry, slot, value, mod_map):
''', '''def _is_opaque_handle(ty) -> bool:
    """Whether a pointer type is ``void*``: bits whose address space its author knows."""
    element = ty.element_type
    return isinstance(element, PrimType) and element.dtype == PrimType("void").dtype


def _coerce_address(entry, slot, value, mod_map):
'''),
    ('backend/cuda/ptx/engine.py', '''        return value
    if isinstance(ty, PrimType) and ty.dtype == "uint64":
''', '''        if space == "local" and not _is_opaque_handle(ty):
            # `&local[i]` is a generic address, like every C++ pointer, while
            # ld.local/st.local take an address inside the local window (ISA
            # 6.4: any other state space is undefined behavior). A handle can
            # hold an address its author has converted and stays as it is.
            address = call_intrin(_LOCAL_ADDRESS_OP_NAME, value, ty="uint64")
            return reinterpret(address, ty="handle")
        return value
    if isinstance(ty, PrimType) and ty.dtype == "uint64":
'''),
    ('backend/cuda/ptx/__init__.py', '''from .engine import PTXNamespace, instruction_forms, instruction_name, register_addr, register_table
''', '''from .engine import (
    PTXNamespace,
    instruction_forms,
    instruction_name,
    register_addr,
    register_local_address,
    register_table,
)
'''),
    ('backend/cuda/ptx/__init__.py', '''register_table(TABLE)
''', '''register_local_address()
register_table(TABLE)
'''),
    ('backend/cuda/ptx/__init__.py', '''    "register_table",
''', '''    "register_local_address",
    "register_table",
'''),
]


class UnknownTirx(RuntimeError):
    """The installed TIRx is neither the pinned one nor one with the fix."""


def _sha256(texts):
    return {file: hashlib.sha256(raw).hexdigest() for file, raw in texts.items()}


def patched_files(package):
    """{file under ``package`` (the installed tvm_tirx): its patched bytes}; {} when it has the fix already."""
    package = Path(package)
    try:
        data = {file: (package / file).read_bytes() for file in SOURCE_SHA256}
    except OSError as error:
        raise UnknownTirx(f'{package} is not the pinned TIRx: {error}') from error
    before = _sha256(data)
    if before != SOURCE_SHA256:
        if before == PATCHED_SHA256 or FIXED.encode() in data['backend/cuda/ptx/engine.py']:
            return {}
        raise UnknownTirx(f'{package} is not the pinned TIRx and lacks the ld.local/st.local fix (sha256 {before})')
    texts = {file: raw.decode() for file, raw in data.items()}
    for file, old, new in PATCHES:
        if texts[file].count(old) != 1:
            raise UnknownTirx(f'{file} does not have the expected text: ' + old.splitlines()[0])
        texts[file] = texts[file].replace(old, new)
    patched = {file: text.encode() for file, text in texts.items()}
    if _sha256(patched) != PATCHED_SHA256:
        raise UnknownTirx(f'patched {package} has sha256 {_sha256(patched)}, expected {PATCHED_SHA256}')
    return patched


def main(package, record):
    package = Path(package)
    patched = patched_files(package)
    for file, data in patched.items():
        (package / file).write_bytes(data)
    now = _sha256({file: (package / file).read_bytes() for file in SOURCE_SHA256})
    Path(record).write_text(json.dumps({'directory': str(package), 'source_sha256': SOURCE_SHA256, 'sha256': now},
                                       indent=2) + '\n')
    print('patched' if patched else 'already fixed', package)


if __name__ == '__main__':
    main(*sys.argv[1:])
