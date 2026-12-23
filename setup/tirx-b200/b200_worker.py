"""Trusted fixed-shape BF16 GEMM evaluation in two sandboxed steps.

``prepare`` compiles and checks without a GPU; ``measure`` tests and times on it.
"""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shutil
import sys

from factory_contract import library_violations, load_kernel, module_violations, validate

REFERENCE = "/opt/trusted/native_reference.py"
# Written by the prepare step; mounted read-only for the measure step.
ARTIFACTS = Path("/work/artifacts")
PREPARED = Path("/opt/artifacts")
# Set to time the reference kernel too (remote_executor.TIME_BASELINE_ENV; calibration only).
TIME_BASELINE_ENV = 'TIRX_TIME_BASELINE'
MMA = "tcgen05.mma.cta_group::1.kind::f16"
# The sizes whose timing baseline is the public TK GEMM (zoo_reference.py) instead of native_reference.py.
ZOO_SIZES = (1024, 2048)


def load(path, entry="gemm"):
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, entry)


def prepare(*, size=128):
    """CPU sandbox without a GPU: compile both kernels for sm_100a, apply the
    CPU-side checks and export the libraries the measure step will time."""
    import os
    if os.getuid() != 65534:
        raise RuntimeError("Evaluator must run as sandbox UID 65534")
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from gpu_timing import TIMER_ID
    source = Path("/opt/trusted/kernel.py").read_text()
    reference_path = '/opt/trusted/zoo_reference.py' if size in ZOO_SIZES else REFERENCE
    reference_source = Path(reference_path).read_text()
    task_id = f'gemm_bf16_b200_open_nt_{size}_stable_harness_v12'
    # The measure step fills the GPU's identity fields (None here; no device is visible).
    identity = {"task_id": task_id, "sha256": hashlib.sha256(source.encode()).hexdigest(),
                "reference_sha256": hashlib.sha256(reference_source.encode()).hexdigest(),
                "sandbox_uid": os.getuid(), "device": None, "compute_capability": None, "arch": "sm_100a", "shape": [size,size,size],
                "input_dtype": "bfloat16", "accumulator_dtype": "float32", "output_dtype": "bfloat16",
                "operation": "A @ B.T", "input_layouts": {"A": "row-major M,K", "B": "row-major N,K"},
                "baseline": "trusted TIRx " + Path(reference_path).name, "number": 50, "repeat": 3,
                "compiled": False, "numerically_correct": None,
                "instruction_policy": "unrestricted", "timer_id": TIMER_ID, "compiler_version": tvm.__version__}
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    def compile_kernel(func):
        func = getattr(func, 'func', func)
        buffers = list(func.params)
        if len(buffers) != 3 or any(str(buf.dtype) != 'bfloat16' or
                ([int(x) for x in buf.shape] not in [[size*size], [size,size]])
                for buf in buffers):
            raise ValueError(f"All A/B/C must be row-major bfloat16[{size},{size}]")
        if any(buf.strides is not None and len(buf.strides) for buf in buffers if hasattr(buf, 'strides')):
            raise ValueError("Explicit strides are unsupported")
        return tvm.compile(tvm.IRModule({"main": func}), target=target)
    reference_func = load(reference_path, 'make_kernel')('bf16',size,size,size) if size in ZOO_SIZES else load(reference_path)
    reference = compile_kernel(reference_func)
    try:
        validate(source)
    except (ValueError, SyntaxError) as exc:
        return {**identity, "correct": False, "eligible": False, "failure_kind": "source_contract", "error": str(exc)}
    try:
        candidate_function = load_kernel('/opt/trusted/kernel.py')
        candidate_function = getattr(candidate_function, 'func', candidate_function)
        candidate = compile_kernel(candidate_function)
    except Exception as exc:
        return {**identity, "correct": False, "eligible": False, "failure_kind": "compile_error", "error": str(exc)[:2500]}
    refused = module_violations(candidate)
    if refused:
        return {**identity, "correct": False, "eligible": False, "failure_kind": "source_contract",
                "error": "\n".join(refused)[-2500:]}
    identity['compiled'] = True
    codes = {}
    for label, executable in [('reference', reference), ('candidate', candidate)]:
        cuda = '\n'.join(mod.inspect_source() for mod in executable.mod.imports if mod.kind == 'cuda')
        codes[label+'_cuda'] = cuda
    mma = 'tcgen05.mma.cta_group::2.kind::f16' if size in ZOO_SIZES else MMA
    # Pin the timing reference's implementation; candidates have no MMA requirement.
    if mma not in codes['reference_cuda']:
        raise RuntimeError("Reference lost expected BF16/FP32 tensor-core MMA instruction")
    candidate_mma = [f'tcgen05.mma.cta_group::{group}.kind::f16' for group in (1, 2)
                     if f'tcgen05.mma.cta_group::{group}.kind::f16' in codes['candidate_cuda']]
    ARTIFACTS.mkdir()
    reference.export_library(str(ARTIFACTS / 'reference.so'))
    candidate.export_library(str(ARTIFACTS / 'candidate.so'))
    refused = library_violations(ARTIFACTS / 'candidate.so')
    if refused:
        shutil.rmtree(ARTIFACTS)
        return {**identity, "compiled": False, "correct": False, "eligible": False,
                "failure_kind": "source_contract", "error": "\n".join(refused)[-2500:]}
    (ARTIFACTS / 'prepare.json').write_text(json.dumps({
        'size': size, 'identity': identity, 'generated_code': codes, 'candidate_mma': candidate_mma,
        'target': json.loads(json.dumps(target.export(), default=str)),
        'candidate_parameter_ranks': [len(param.shape) for param in candidate_function.params]}))
    return {'prepared': True}


def measure(*, size=128):
    """GPU sandbox: load the prepared libraries, test correctness and time them."""
    import os
    if os.getuid() != 65534:
        raise RuntimeError("Evaluator must run as sandbox UID 65534")
    import numpy as np
    import ml_dtypes
    import tvm_ffi
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from tvm_tirx.codegen import Executable
    from gpu_timing import samples_ms, TIMER_ID, BACKENDS
    dev = tvm.cuda(0)
    if not dev.exist:
        raise RuntimeError("Evaluation GPU unavailable")
    prepared = json.loads((PREPARED / 'prepare.json').read_text())
    identity = prepared['identity']
    if (prepared['size'] != size or identity['compiler_version'] != tvm.__version__
            or identity['timer_id'] != TIMER_ID
            or identity['sha256'] != hashlib.sha256(Path("/opt/trusted/kernel.py").read_bytes()).hexdigest()):
        raise RuntimeError("Prepared artifacts do not match this evaluation")
    # The compile target was resolved without a visible GPU; it must equal the one resolved here.
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    if json.loads(json.dumps(target.export(), default=str)) != prepared['target']:
        raise RuntimeError("Compile target differs between the prepare and measure sandboxes")
    identity.update(device=dev.device_name, compute_capability=dev.compute_version)
    # The objects tvm.compile returned in the prepare step, reloaded from its export.
    reference, candidate = (Executable(tvm_ffi.load_module(str(PREPARED / name)))
                            for name in ('reference.so', 'candidate.so'))
    codes = prepared['generated_code']
    candidate_mma = prepared['candidate_mma']
    seed = secrets.randbits(32)
    rng = np.random.default_rng(seed)
    bf16 = ml_dtypes.bfloat16
    shape = (size,size)
    A, B, C = [tvm.runtime.empty(shape, 'bfloat16', dev) for _ in range(3)]
    candidate_args = [array._create_view((size*size,)) if rank == 1 else array
                      for array, rank in zip((A, B, C), prepared['candidate_parameter_ranks'], strict=True)]
    def cases():
        for i, scale in enumerate([0.125, 1.0, 8.0]):
            yield f'random_{i}', rng.normal(size=shape).astype('float32')*scale, rng.normal(size=shape).astype('float32')*scale
        ramp = ((np.arange(size*size).reshape(shape) % 31)-15).astype('float32')/8
        yield 'identity_right', ramp, np.eye(size, dtype='float32')
        yield 'identity_left', np.eye(size, dtype='float32'), ramp.T.copy()
        yield 'zeros', np.zeros(shape, dtype='float32'), rng.normal(size=shape).astype('float32')
        yield 'ones', np.ones(shape, dtype='float32'), np.ones(shape, dtype='float32')
        # Non-symmetric permutation detects accidental transpose / tile-order errors.
        perm = np.eye(size, dtype='float32')[:, np.roll(np.arange(size), 7)]
        yield 'permutation', ramp, perm
        # Large partial sums with small residuals expose BF16 accumulation.
        a = np.ones(shape, dtype='float32')
        b = np.empty(shape, dtype='float32')
        b[:, 0] = 256; b[:, size-1] = -256
        b[:, 1:size-1] = np.linspace(-0.5,0.5,size,dtype='float32')[:, None]
        yield 'cancellation', a, b
    reports = []
    eps = np.finfo('float32').eps/2
    gamma_k = size*eps/(1-size*eps)
    for name, raw_a, raw_b in cases():
        a = raw_a.astype(bf16); b = raw_b.astype(bf16)
        af, bf = a.astype('float32'), b.astype('float32')
        expected = af @ bf.T  # B is physically (N,K); accumulate the K dimension in FP32.
        rounded = expected.astype(bf16).astype('float32')
        # BF16 spacing toward +infinity of the expected magnitude. Half a bin
        # covers final round-to-nearest; 2*gamma_K*sumabs covers both FP32 sums.
        bits = np.abs(rounded).astype(bf16).view('uint16')
        next_mag = (bits+np.uint16(1)).view(bf16).astype('float32')
        spacing = next_mag - np.abs(rounded)
        sumabs = np.abs(af) @ np.abs(bf).T
        allowed = spacing/2 + 2*gamma_k*sumabs + 1e-7
        for label, executable in [('reference', reference), ('candidate', candidate)]:
            A.copyfrom(a); B.copyfrom(b)
            C.copyfrom(np.full(shape, np.nan, dtype=bf16))
            try:
                executable(*(candidate_args if label == 'candidate' else (A,B,C))); dev.sync()
                actual = C.numpy().astype('float32')
                # Reinitialize every case, so missing writes cannot inherit valid output.
                delta = np.abs(actual-expected)
                valid = np.all(np.isfinite(actual)) and np.all(delta <= allowed)
                if name in {'identity_right', 'identity_left', 'zeros', 'ones', 'permutation'}:
                    valid = valid and np.array_equal(actual, rounded)
                inputs_unchanged = np.array_equal(A.numpy().view('uint16'), a.view('uint16')) and np.array_equal(B.numpy().view('uint16'), b.view('uint16'))
                if not valid or not inputs_unchanged:
                    raise ValueError(f'{name}: incorrect/nonfinite/incomplete output or mutated input; max abs FP32 error={float(np.nanmax(delta))}, failed elements={int(np.sum(~np.isfinite(actual) | (delta>allowed)))}')
            except Exception as exc:
                if label == 'reference':
                    raise RuntimeError(f'Trusted reference failed {name}') from exc
                return {**identity, "correct": False, "numerically_correct": False, "eligible": False, "failure_kind": "correctness",
                        "error": str(exc)[:1500], "case": name}
            if label == 'candidate':
                reports.append({"case": name, "max_abs_fp32_error": float(np.max(delta)),
                    "max_abs_rounded_bf16_error": float(np.max(np.abs(actual-rounded))),
                    "max_tolerance": float(np.max(allowed)), "finite_complete": True, "inputs_unchanged": True})
    reference(A,B,C); candidate(*candidate_args); dev.sync()
    cand = samples_ms(candidate, candidate_args, number=50)
    timed = {}
    if os.environ.get(TIME_BASELINE_ENV) == '1':
        # After the candidate, so that its timing does not depend on whether this ran.
        ref = samples_ms(reference, (A,B,C), number=50)
        timed = {"baseline_ms": float(np.median(ref)), "baseline_samples_ms": ref}
    return {**identity, "correct": True, "numerically_correct": True, "eligible": True,
            "failure_kind": None,
            "tensor_core_mma": candidate_mma[0] if candidate_mma else None, "input_seed": seed,
            "tolerance": f"abs(out - FP32(A_bf16 @ B_bf16.T)) <= 0.5 BF16 ULP + 2 gamma_{size} sum(abs(products)) + 1e-7",
            "correctness_cases": reports, "latency_ms": float(np.median(cand)), **timed,
            "timing_backends": list(BACKENDS), "candidate_samples_ms": cand,
            "generated_code": codes}


@contextlib.contextmanager
def kernel_output_to_stderr():
    """fd 1 pointed at stderr while entered: the prepare step loads, traces and compiles the candidate, whose
    own output (a print while tracing) would otherwise precede the step's report on stdout, which the caller
    parses whole."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def main(*, size=128, step=None):
    step = step or sys.argv[1]
    if step == 'prepare':
        with kernel_output_to_stderr():
            return prepare(size=size)
    if step == 'measure':
        return measure(size=size)
    raise ValueError('Unknown evaluation step')


if __name__ == '__main__':
    import traceback
    try:
        print(json.dumps(main()))
    except Exception:
        traceback.print_exc()
        sys.exit(70)
